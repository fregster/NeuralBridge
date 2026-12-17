"""A real HA conversation entity that stands in for an LLM integration in tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from homeassistant.components.conversation import (
    ChatLog,
    ConversationEntity,
    ConversationInput,
    ConversationResult,
)
from homeassistant.helpers import intent

Reply = str | Exception | Callable[[str], str]


@dataclass(frozen=True)
class Received:
    """One request a fake LLM entity received."""

    text: str
    conversation_id: str | None
    language: str


class FakeLLMEntity(ConversationEntity):
    """A conversation entity whose reply the test controls.

    Set :attr:`reply` to a string, a callable ``(text) -> str`` or an exception
    to raise. Every request is recorded in :attr:`received`. The entity goes
    through HA's chat-session and chat-log machinery like the HA Ollama
    integration does.
    """

    _attr_has_entity_name = False

    def __init__(self, name: str) -> None:
        """Create the entity; its entity_id is ``conversation.<slug of name>``."""
        self._attr_name = name
        self._attr_unique_id = f"fake_llm_{name}"
        self.reply: Reply = "ok"
        self.received: list[Received] = []

    @property
    def supported_languages(self) -> Literal["*"]:
        """Accept every language."""
        return "*"

    async def _async_handle_message(
        self, user_input: ConversationInput, chat_log: ChatLog
    ) -> ConversationResult:
        """Record the request and answer with the configured reply."""
        self.received.append(
            Received(user_input.text, user_input.conversation_id, user_input.language)
        )
        reply = self.reply
        if isinstance(reply, Exception):
            raise reply
        text = reply(user_input.text) if callable(reply) else reply
        response = intent.IntentResponse(language=user_input.language)
        response.async_set_speech(text)
        return ConversationResult(response=response, conversation_id=chat_log.conversation_id)


@dataclass
class FakeLLMs:
    """Registry of fake LLM entities keyed by entity_id."""

    entities: dict[str, FakeLLMEntity] = field(default_factory=dict)

    def __getitem__(self, entity_id: str) -> FakeLLMEntity:
        """Return the fake entity with *entity_id*."""
        return self.entities[entity_id]
