"""Tests for the top-level agent_kernel package entry."""

from __future__ import annotations

import ast
from pathlib import Path

import agent_kernel


def test_package_version() -> None:
    assert isinstance(agent_kernel.__version__, str)
    assert agent_kernel.__version__ == "0.1.0"


def test_package_exports_only_version_without_eager_imports() -> None:
    assert agent_kernel.__all__ == ["__version__"]

    init_path = Path(agent_kernel.__file__)
    tree = ast.parse(init_path.read_text(encoding="utf-8"))
    import_nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    assert import_nodes == []
