# agent-kernel

**一个从零构建、轻量级、支持零 API 费用全量离线测试的 Python AI Agent 运行时框架。**

`agent-kernel` 不封装 LangChain 或 LlamaIndex，而是基于现代 Python 工程栈（`Python >= 3.11`、`pydantic v2`、`httpx`、`rich`、`sqlite3`），自底向上构建完整的 AI Agent 基础设施：协议与流式模型适配、工具系统与安全沙箱、混合检索记忆、多策略执行引擎、轻量 MCP（stdio JSON-RPC 2.0）互操作、可观测性回放与自动化评测。

---

## 核心特性

- **零外部重依赖**：核心运行依赖仅 `pydantic`、`httpx`、`rich` 三个包；持久化仅使用 Python 标准库 `sqlite3`。
- **零 API 费用全量可测**：内置确定性 `MockLLMProvider`、脚本化故障注入与 `httpx.MockTransport` 测试策略，无需真实 API Key 与外网即可 100% 跑通所有单元测试、集成测试与 CI；同时配置任意 OpenAI 兼容端点（OpenAI / DeepSeek / 智谱 / Ollama 等）即可直接接入真实模型。
- **严格六层 DAG 架构**：所有模块遵循单向自底向上依赖，无循环导入，按增量切片逐步演进且每个提交节点均保持 `pytest` 全绿。
- **安全与工程健壮性优先**：
  - 上下文窗口裁剪严格保护 `assistant(tool_calls)` 与 `tool` 消息的原子成对性；
  - 文件系统路径穿越防护（兼容 Windows 盘符与大小写规范化）；
  - HTTP 抓取工具内置 SSRF 私网与重定向跳转校验；
  - AST 安全数学表达式求值器防 DoS 与沙箱逃逸；
  - 指数退避 + 抖动重试机制区分可重试（429/5xx/网络超时）与致命错误（401/403）。

---

## 六层架构总览

```mermaid
flowchart BT
    P1["Phase 1: protocol & providers\n异常体系 / 消息与ToolCall / SSE流式聚合 / Token计费 / Retry / Mock与OpenAI适配"]
    P2["Phase 2: tools & sandbox\nBaseTool与@tool装饰器 / 参数校验 / Registry / 策略沙箱 / 内置工具集"]
    P3["Phase 3: memory & context\n上下文裁剪 / 摘要压缩 / SQLite会话 / 中英分词 / BM25 + 向量 RRF 混合检索"]
    P4["Phase 4: runtime engine\n事件总线 / Hook / 预算熔断 / Checkpoint续跑 / ReAct / Plan-Execute / 子Agent"]
    P5["Phase 5: mcp, telemetry & cli\nJSON-RPC 2.0 / MCP stdio Client & Server / Tool桥接 / Trace / 回放 / Rich CLI"]
    P6["Phase 6: evals, facade & demos\nEval数据集与评分器 / 并发评测报告 / AgentBuilder门面 / 端到端离线示例"]

    P1 --> P2
    P1 --> P3
    P2 --> P4
    P3 --> P4
    P4 --> P5
    P5 --> P6
```

---

## 快速开始

### 1. 安装环境（Python >= 3.11）

```bash
git clone https://github.com/Gazewish/agent-kernel.git
cd agent-kernel
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

### 2. 运行离线测试套件

所有测试默认完全离线运行，不需要配置任何 API Key：

```bash
pytest -q
```

### 3. 配置真实模型端点（可选）

如需连接真实 OpenAI 兼容服务，请复制 `.env.example` 为 `.env` 并填入自己的密钥（`.env` 已在 `.gitignore` 中忽略）：

```bash
cp .env.example .env
```

```env
AGENT_KERNEL_API_KEY=your-api-key-here
AGENT_KERNEL_BASE_URL=https://api.openai.com/v1
AGENT_KERNEL_MODEL=gpt-4o-mini
```

### 4. Protocol 层最小示例（离线 Mock / OpenAI 兼容）

```python
import asyncio

from agent_kernel.protocol.messages import Message
from agent_kernel.protocol.mock_provider import MockLLMProvider
from agent_kernel.protocol.provider import LLMRequest


async def main() -> None:
    provider = MockLLMProvider(["Hello from agent-kernel!"])
    response = await provider.complete(
        LLMRequest(messages=[Message.user("Say hello")])
    )
    print(response.message.content)


asyncio.run(main())
```

---

## 模块路线图（Roadmap）

| 阶段 | 模块路径 | 核心交付内容 | 专题文档 |
| :--- | :--- | :--- | :--- |
| **Phase 1** | `src/agent_kernel/protocol/` | 异常体系、Pydantic 消息与 ToolCall 模型、SSE 解析与流式聚合、Token/成本估算、重试策略、Mock & OpenAI 异步/流式 Provider | [docs/protocol.md](docs/protocol.md) |
| **Phase 2** | `src/agent_kernel/tools/` | `BaseTool` / `@tool` 装饰器、参数校验、Registry、权限策略引擎、并发执行器与内置沙箱工具（文件/搜索/Shell/HTTP/AST 计算） | `docs/tools.md` |
| **Phase 3** | `src/agent_kernel/memory/` | 工具对感知的滑动窗口裁剪、对话压缩、SQLite 会话持久化、中英双语分词、BM25 + 向量 RRF 混合检索与长期记忆 | `docs/memory.md` |
| **Phase 4** | `src/agent_kernel/runtime/` | 运行时事件、Hook 总线、预算熔断器、SQLite Checkpoint 断点续跑、ReAct、流式 ReAct、Plan-and-Execute 与子 Agent 委派 | `docs/runtime.md` |
| **Phase 5** | `src/agent_kernel/mcp/` & `telemetry/` | JSON-RPC 2.0 帧编解码、内存与 stdio MCP Client/Server、ToolRegistry 桥接、Span Trace、JSONL 录制回放与 Rich CLI | `docs/mcp.md` |
| **Phase 6** | `src/agent_kernel/evals/` & `facade.py` | Eval 数据集与多维度评分器、并发评测报告、高层 `AgentBuilder` 门面与 3 个端到端离线实战示例 | `docs/evals.md`、`docs/architecture.md` |

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
