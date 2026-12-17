"""Unit tests for router_backend: the RouterBackendProtocol structural contract."""

from __future__ import annotations

import inspect
from typing import Any

from custom_components.neuralbridge.router_backend import RouterBackendProtocol
from custom_components.neuralbridge.router_backends import OllamaRouterBackend


class _EchoBackend:
    async def call(self, router_config: dict[str, Any], prompt: str) -> str | None:
        return prompt if router_config else None


def test_protocol_declares_a_single_async_call() -> None:
    members = {n for n in vars(RouterBackendProtocol) if not n.startswith("_")}
    assert members == {"call"}
    assert inspect.iscoroutinefunction(RouterBackendProtocol.call)
    assert list(inspect.signature(RouterBackendProtocol.call).parameters) == [
        "self",
        "router_config",
        "prompt",
    ]


def test_ollama_backend_matches_the_protocol_signature() -> None:
    expected = inspect.signature(RouterBackendProtocol.call)
    assert inspect.iscoroutinefunction(OllamaRouterBackend.call)
    assert list(inspect.signature(OllamaRouterBackend.call).parameters) == list(expected.parameters)


async def test_structural_implementation_is_usable_through_the_protocol() -> None:
    backend: RouterBackendProtocol = _EchoBackend()
    assert await backend.call({"model": "m"}, "classify this") == "classify this"
    assert await backend.call({}, "classify this") is None
