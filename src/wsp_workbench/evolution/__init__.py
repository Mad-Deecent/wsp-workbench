"""Evolutionary search, Sandbox Auth Proxy, Message Board, Legion, MCP, and scaffolding.

Keep this package root free of eager ``openevolve`` and ``numpy`` imports so
core wheel installs can use ``auth_proxy``, ``board``, ``legion``, ``mcp``, and
``scaffold`` without installing ``wsp-workbench[evolve]``.
"""

from __future__ import annotations

__all__: list[str] = []
