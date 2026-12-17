"""Interpret ``conversation.process`` replies from Home Assistant conversation agents.

HA's ``agent_manager.async_converse`` turns a ``HomeAssistantError`` raised by a
conversation agent into an error ``IntentResponse`` whose speech is the error text.
Every consumer of a reply must treat that as a failure, never as an answer.
"""

from __future__ import annotations

import logging
from typing import Any

from homeassistant.components.conversation import ConversationResult
from homeassistant.helpers import intent

_LOGGER = logging.getLogger(__name__)


def is_error_response(response: Any) -> bool:
    """Return ``True`` when *response* is a Home Assistant conversation error response.

    Accepts a ``conversation.process`` service response dict, an
    :class:`intent.IntentResponse` or a :class:`ConversationResult`.
    """
    if isinstance(response, ConversationResult):
        response = response.response
    if isinstance(response, intent.IntentResponse):
        return response.response_type == intent.IntentResponseType.ERROR
    section = response.get("response") if isinstance(response, dict) else None
    return isinstance(section, dict) and section.get("response_type") == "error"


def usable_response_section(
    response: Any, entity_id: str, error_log_level: int = logging.WARNING
) -> dict[str, Any] | None:
    """Return the ``response`` section of a ``conversation.process`` reply, or ``None``.

    ``None`` means failure: the reply is missing, malformed, or an HA error response.
    The error text is never logged; it can echo user content. ``error_log_level`` lets
    the built-in intent engine, whose "no match" errors are routine, log quietly. A
    ``None`` reply (the service call raised, already logged) is not logged again.
    """
    section = response.get("response") if isinstance(response, dict) else None
    if not isinstance(section, dict):
        if response is not None:
            _LOGGER.error("Agent '%s' returned unexpected response shape", entity_id)
        return None
    if is_error_response(response):
        _LOGGER.log(error_log_level, "Agent '%s' returned an error response", entity_id)
        return None
    return section


def response_speech(section: dict[str, Any]) -> str:
    """Return the plain speech text of a response section, or ``""`` when malformed."""
    plain = section.get("speech")
    plain = plain.get("plain") if isinstance(plain, dict) else None
    speech = plain.get("speech") if isinstance(plain, dict) else None
    return str(speech) if speech else ""
