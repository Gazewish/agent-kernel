"""Tests for workspace, command, network, and approval PermissionPolicy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent_kernel.protocol.errors import PolicyViolationError
from agent_kernel.tools.policy import PermissionPolicy


def test_check_path_allows_inside_workspace_and_blocks_outside(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    policy = PermissionPolicy(workspace_root=workspace)

    resolved = policy.check_path("subdir/notes.txt", write=True)
    assert resolved == (workspace / "subdir" / "notes.txt").resolve()

    with pytest.raises(PolicyViolationError):
        policy.check_path("../escape.txt")

    with pytest.raises(PolicyViolationError):
        policy.check_path(tmp_path / "outside.txt")


def test_check_path_read_only_blocks_writes_but_allows_reads(tmp_path: Path) -> None:
    policy = PermissionPolicy(workspace_root=tmp_path, read_only=True)
    resolved = policy.check_path("readme.md", write=False)
    assert resolved == (tmp_path / "readme.md").resolve()

    with pytest.raises(PolicyViolationError):
        policy.check_path("readme.md", write=True)


def test_check_command_allows_safe_and_blocks_destructive_patterns(tmp_path: Path) -> None:
    policy = PermissionPolicy(workspace_root=tmp_path)
    policy.check_command('python -c "print(123)"')

    for bad_cmd in ("rm -rf /", "shutdown /s /t 0", "format C:", "   "):
        with pytest.raises(PolicyViolationError):
            policy.check_command(bad_cmd)

    custom_policy = PermissionPolicy(
        workspace_root=tmp_path,
        blocked_command_patterns=("git push --force",),
    )
    with pytest.raises(PolicyViolationError):
        custom_policy.check_command("git push --force origin main")


def test_check_url_ssrf_and_allowed_domains(tmp_path: Path) -> None:
    policy = PermissionPolicy(workspace_root=tmp_path)
    policy.check_url("https://example.com/v1/status")

    blocked_urls = [
        "file:///etc/passwd",
        "ftp://example.com/archive.tar",
        "http://localhost/admin",
        "http://127.0.0.1:8000/health",
        "http://[::1]/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "http://172.16.0.1/internal",
        "http://192.168.1.10/router",
        "http://[::ffff:127.0.0.1]/mapped",
    ]
    for bad_url in blocked_urls:
        with pytest.raises(PolicyViolationError, match="."):
            policy.check_url(bad_url)

    domain_policy = PermissionPolicy(
        workspace_root=tmp_path,
        allowed_domains={"example.com"},
    )
    domain_policy.check_url("https://example.com/docs")
    domain_policy.check_url("https://api.example.com/v1")

    with pytest.raises(PolicyViolationError):
        domain_policy.check_url("https://evil-example.com/phish")
    with pytest.raises(PolicyViolationError):
        domain_policy.check_url("https://other.org/index.html")


def test_check_tool_approval_hook(tmp_path: Path) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def hook(name: str, args: dict[str, Any]) -> bool:
        seen.append((name, args))
        return name != "drop_table"

    policy = PermissionPolicy(workspace_root=tmp_path, approval_hook=hook)
    policy.check_tool_approval("read_file", {"path": "a.txt"})
    assert seen == [("read_file", {"path": "a.txt"})]

    with pytest.raises(PolicyViolationError):
        policy.check_tool_approval("drop_table", {"table": "users"})
