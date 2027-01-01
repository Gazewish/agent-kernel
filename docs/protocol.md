# Protocol 层设计文档：消息协议、流式聚合、重试语义与 Provider 契约

`agent_kernel.protocol` 是整个 `agent-kernel` 架构的最底层（Phase 1），为上层的工具系统（`tools`）、上下文记忆（`memory`）、执行引擎（`runtime`）、MCP 适配与评测框架提供统一的数据契约与模型访问抽象。

---

## 1. 模块依赖 DAG

Protocol 内部遵循严格的无环单向依赖顺序（对应增量提交 `day72` ~ `day84`），并且 `src/agent_kernel/protocol/__init__.py` 仅包含模块文档字符串，不执行急切子模块导入：

```mermaid
flowchart BT
    ERR["errors.py\n统一异常层次"] --> MSG["messages.py\nPydantic 消息与 ToolCall"]
    MSG --> STR["streaming.py\nSSE 解析与 StreamAggregator"]
    MSG --> TOK["tokens.py\n中英 Token 估算与计费"]
    MSG --> PRV["provider.py\nLLMRequest / LLMResponse / LLMProvider"]
    STR --> PRV
    ERR --> RET["retry.py\n指数退避 + 抖动重试"]
    PRV --> MOCK["mock_provider.py\n确定性离线 MockLLMProvider"]
    TOK --> MOCK
    PRV --> OAI["openai_client.py\nOpenAI 兼容异步 HTTP 客户端"]
    RET --> OAI
    OAI --> OAIS["openai_stream.py\nOpenAI 真正 SSE 流式客户端"]
    STR --> OAIS
```

---

## 2. 结构化异常层次（`errors.py`）

所有内核异常统一继承自 `KernelError(message, code, retryable)`，显式携带错误码与可重试标记（`retryable`），便于上层重试器、ReAct 循环和可观测性模块做确定性分支处理：

```text
KernelError (retryable=False)
├── ProviderError (status_code: int | None)
│   ├── RateLimitError (status_code=429, retry_after: float | None, retryable=True)
│   └── AuthenticationError (status_code=401/403, retryable=False)
├── ToolError (tool_name: str | None)
│   └── ToolValidationError
├── PolicyViolationError
├── BudgetExceededError (limit_type: str | None)
├── CheckpointError
└── MCPError (rpc_code: int | None)
```

---

## 3. 消息与工具调用 Schema（`messages.py`）

基于 `pydantic v2` 定义强类型会话协议：

- **`Role(StrEnum)`**：`SYSTEM`、`USER`、`ASSISTANT`、`TOOL`。
- **`ToolCall`**：`id`、`name`、`arguments: dict[str, Any]`，提供 `to_openai_dict()` 自动将参数字典序列化为 OpenAI 协议要求的 JSON 字符串。
- **`ToolResult`**：记录工具执行结果（`tool_call_id`、`name`、`content`、`is_error`、`duration_ms`）。
- **`Usage`**：统计 `prompt_tokens`、`completion_tokens`、`total_tokens`（自动求和并支持 `u1 + u2` 累加）。
- **`Message`**：提供工厂方法 `Message.system(...)`、`Message.user(...)`、`Message.assistant(...)`、`Message.tool(tool_call_id, name, content)` 以及 `to_openai_dict()`：
  - `Role.TOOL` 强制校验非空 `tool_call_id`，防止向模型提交非法消息；
  - 仅 `Role.ASSISTANT` 允许携带 `tool_calls`。

---

## 4. SSE 解析与流式分片聚合（`streaming.py`）

- **`SSELineDecoder` 与 `parse_sse_lines(lines)`**：
  - 严格兼容 `\n` 与 Windows `\r\n` 换行；
  - 自动忽略 `: keep-alive` 等 SSE 注释行以及 `event:`/`id:`/`retry:` 元字段；
  - 支持单事件多行 `data:` 拼接；
  - 遇到 `data: [DONE]` 哨兵后立即停止迭代。
- **`StreamAggregator`**：
  - 按到达顺序拼接 `delta_text` 文本片段；
  - 按 `tool_call` 的 `index` 分别缓存并重组跨多个分片的 `id`、`function.name` 与不完整 JSON 参数片段（支持并发多工具交错分片）；
  - `finalize()` 返回完整的 `(Message, Usage)`；若聚合后的工具参数不是合法 JSON 对象，则抛出非可重试 `ProviderError`。

---

## 5. 启发式 Token 估算与成本计算（`tokens.py`）

无需引入重型二进制分词库即可在离线环境提供单调、稳定的上下文预算估算：

- **`estimate_text_tokens(text)`**：区分 CJK 字符（约 1.5 token/字）与 ASCII/其他字符（约 0.25 token/字），空字符串返回 `0`，任意非空字符串返回 `>= 1` 且随文本增长单调不减。
- **`estimate_messages_tokens(messages)`**：计入消息封装开销、内容文本、`name`、`tool_call_id` 以及 `tool_calls` 的函数名与 JSON 参数长度，供 Phase 3 上下文滑动窗口裁剪使用。
- **`CostCalculator`**：基于 `DEFAULT_PRICING`（包含 `gpt-4o-mini`、`gpt-4o`、`deepseek-chat`、`mock-model` 等）或自定义 `ModelPricing` 计算美元费用；遇到未知模型时安全回退为 `0.0`。

---

## 6. Provider 契约与指数退避重试（`provider.py`、`retry.py`）

### 6.1 `LLMProvider` 抽象接口

所有模型后端实现统一契约：

- `async def complete(self, request: LLMRequest) -> LLMResponse`
- `def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]`

### 6.2 `RetryPolicy` 与 `retry_async`

- 仅对 `isinstance(exc, KernelError) and exc.retryable` 的异常执行重试；
- 遇到 `RateLimitError` 且服务端返回有效 `retry_after` 时，优先严格遵守 `retry_after` 延时；
- 其他可重试错误按 `min(max_delay, base_delay * 2^(attempt - 1))` 计算退避并叠加 `±jitter_ratio` 随机抖动；
- 遇到 `AuthenticationError`（401/403）、400 参数错误或非 `KernelError` 异常时立即失败，不浪费重试配额；
- 支持注入自定义 `sleep_fn`，使单元测试在零真实等待下完整验证退避逻辑。

---

## 7. Provider 实现与使用示例

### 7.1 离线确定性测试：`MockLLMProvider`

```python
from agent_kernel.protocol.messages import Message, ToolCall
from agent_kernel.protocol.mock_provider import MockLLMProvider, MockTurn
from agent_kernel.protocol.provider import LLMRequest

provider = MockLLMProvider(
    turns=[
        MockTurn(tool_calls=[ToolCall(id="call_1", name="calc_math", arguments={"expr": "2+2"})]),
        MockTurn(content="The answer is 4."),
    ]
)

response = await provider.complete(LLMRequest(messages=[Message.user("Compute 2+2")]))
```

### 7.2 OpenAI 兼容端点与流式输出：`OpenAIStreamingProvider`

```python
from agent_kernel.protocol.messages import Message
from agent_kernel.protocol.openai_client import OpenAIClientConfig
from agent_kernel.protocol.openai_stream import OpenAIStreamingProvider
from agent_kernel.protocol.provider import LLMRequest
from agent_kernel.protocol.streaming import StreamAggregator

config = OpenAIClientConfig(
    api_key="example-api-key",
    base_url="https://api.openai.com/v1",
    default_model="gpt-4o-mini",
)
provider = OpenAIStreamingProvider(config=config)

aggregator = StreamAggregator()
async for chunk in provider.stream(LLMRequest(messages=[Message.user("Hello")])):
    aggregator.feed(chunk)
message, usage = aggregator.finalize()
```

### 7.3 HTTP 状态码映射规则

| HTTP 状态码 / 故障 | 映射异常类型 | `retryable` | 重试行为 |
| :--- | :--- | :--- | :--- |
| `401` / `403` | `AuthenticationError` | `False` | 立即抛出，不重试 |
| `429` | `RateLimitError` | `True` | 优先按 `Retry-After` 退避重试 |
| `5xx` / `408` / `409` | `ProviderError` | `True` | 按指数退避 + 抖动重试 |
| 其他 `4xx` | `ProviderError` | `False` | 立即抛出，不重试 |
| 网络超时 / 传输中断 | `ProviderError(code="network_error")` | `True` | 按指数退避 + 抖动重试 |
| 响应或 SSE JSON 非法 | `ProviderError(code="malformed_*")` | `False` | 立即抛出，不重试 |
