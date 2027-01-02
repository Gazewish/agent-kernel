"""Workspace path, shell command, SSRF network, and tool approval policy engine."""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from agent_kernel.protocol.errors import PolicyViolationError

DEFAULT_BLOCKED_COMMAND_PATTERNS: tuple[str, ...] = (
    r"\brm\s+(?:-[a-zA-Z]*[rf][a-zA-Z]*\s+)*(?:-[a-zA-Z]*[rf][a-zA-Z]*\b|/)",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bformat\s+",
    r"\bmkfs(?:\.[a-z0-9]+)?\b",
    r"\bdd\s+if=",
    r"\b(?:del|erase)\s+/[fqs]",
    r"\b(?:rd|rmdir)\s+/s",
    r"\bremove-item\b.*-recurse",
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;?\s*:",
)

_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")

_LOCAL_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata",
        "metadata.google.internal",
    }
)


def _try_parse_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    candidate = host.split("%", 1)[0]
    try:
        return ipaddress.ip_address(candidate)
    except ValueError:
        pass

    if candidate.isdigit():
        int_val = int(candidate, 10)
        if 0 <= int_val <= 0xFFFFFFFF:
            return ipaddress.IPv4Address(int_val)
    elif candidate.lower().startswith("0x"):
        try:
            int_val = int(candidate, 16)
            if 0 <= int_val <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(int_val)
        except ValueError:
            pass
    return None


def _is_non_public_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None and _is_non_public_ip(addr.ipv4_mapped):
            return True
        if addr.sixtofour is not None and _is_non_public_ip(addr.sixtofour):
            return True
        if addr.teredo is not None:
            server_ip, client_ip = addr.teredo
            if _is_non_public_ip(server_ip) or _is_non_public_ip(client_ip):
                return True

    if isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_NETWORK:
        return True

    return bool(
        addr.is_loopback
        or addr.is_private
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


class PermissionPolicy:
    """Centralized sandbox policy governing filesystem, shell, HTTP, and tool approvals."""

    def __init__(
        self,
        workspace_root: Path,
        read_only: bool = False,
        blocked_command_patterns: tuple[str, ...] = DEFAULT_BLOCKED_COMMAND_PATTERNS,
        allowed_domains: set[str] | None = None,
        block_private_networks: bool = True,
        approval_hook: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> None:
        self.workspace_root: Path = Path(workspace_root).resolve()
        self.read_only: bool = bool(read_only)
        self.blocked_command_patterns: tuple[str, ...] = tuple(blocked_command_patterns)
        self.allowed_domains: set[str] | None = (
            {d.strip().lower().rstrip(".") for d in allowed_domains if d.strip()}
            if allowed_domains is not None
            else None
        )
        self.block_private_networks: bool = bool(block_private_networks)
        self.approval_hook: Callable[[str, dict[str, Any]], bool] | None = approval_hook

    def check_path(self, path: str | Path, write: bool = False) -> Path:
        """Resolve path against workspace_root and enforce containment and write rules."""
        if write and self.read_only:
            raise PolicyViolationError(
                "Write operation denied: workspace policy is read-only"
            )

        raw = str(path)
        if not raw.strip() or "\x00" in raw:
            raise PolicyViolationError("Invalid empty or null-byte path")

        candidate = Path(raw)

        if os.name == "nt":
            if candidate.drive and (
                candidate.drive.upper() != self.workspace_root.drive.upper()
            ):
                raise PolicyViolationError(
                    f"Path '{path}' uses drive '{candidate.drive}' outside "
                    f"workspace drive '{self.workspace_root.drive}'"
                )
            if not candidate.drive and raw.startswith(("/", "\\")):
                raise PolicyViolationError(
                    f"Rooted path '{path}' escapes workspace root '{self.workspace_root}'"
                )

        try:
            resolved = (self.workspace_root / candidate).resolve()
            resolved.relative_to(self.workspace_root)
        except (ValueError, OSError) as exc:
            raise PolicyViolationError(
                f"Path '{path}' resolves outside workspace root '{self.workspace_root}'"
            ) from exc

        return resolved

    def check_command(self, command: str) -> None:
        """Validate a shell command string against blocked destructive patterns."""
        if not command or not command.strip() or "\x00" in command:
            raise PolicyViolationError("Empty or null-byte shell command is denied")

        for pattern in self.blocked_command_patterns:
            try:
                matched = bool(re.search(pattern, command, flags=re.IGNORECASE))
            except re.error:
                matched = pattern.lower() in command.lower()
            if matched:
                raise PolicyViolationError(
                    f"Command blocked by security policy pattern: '{pattern}'"
                )

    def check_url(self, url: str) -> None:
        """Validate an HTTP(S) URL against SSRF rules and optional domain allowlists."""
        if not url or not url.strip() or any(ord(ch) < 32 for ch in url):
            raise PolicyViolationError("Invalid or empty URL")

        parsed = urlsplit(url.strip())
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"}:
            raise PolicyViolationError(
                f"URL scheme '{scheme or '<empty>'}' is not allowed; only http/https are permitted"
            )

        raw_host = parsed.hostname
        if not raw_host:
            raise PolicyViolationError(f"URL is missing a valid hostname: '{url}'")

        host = raw_host.strip().lower().rstrip(".")
        if not host:
            raise PolicyViolationError(f"URL has an empty hostname: '{url}'")

        if self.block_private_networks:
            if (
                host in _LOCAL_HOSTNAMES
                or host.endswith(".localhost")
                or host.endswith(".local")
                or host.endswith(".internal")
            ):
                raise PolicyViolationError(
                    f"Access to local or internal hostname '{host}' is blocked"
                )

            parsed_ip = _try_parse_ip(host)
            if parsed_ip is not None and _is_non_public_ip(parsed_ip):
                raise PolicyViolationError(
                    f"Access to private, loopback, or link-local IP '{host}' is blocked"
                )

        if self.allowed_domains is not None:
            if not any(
                host == domain or host.endswith(f".{domain}")
                for domain in self.allowed_domains
            ):
                raise PolicyViolationError(
                    f"Domain '{host}' is not permitted by allowed_domains policy"
                )

    def check_tool_approval(self, name: str, args: dict[str, Any]) -> None:
        """Invoke approval_hook if configured and raise PolicyViolationError on denial."""
        if self.approval_hook is not None and not self.approval_hook(name, args):
            raise PolicyViolationError(
                f"Execution of tool '{name}' was denied by approval hook"
            )
