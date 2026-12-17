"""Talk to the NeuralBridge entity the way the Assist pipeline does."""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.components import conversation
from homeassistant.core import Context

if TYPE_CHECKING:
    from homeassistant.components.conversation import ConversationResult
    from homeassistant.core import HomeAssistant

NEURALBRIDGE_ENTITY_ID = "conversation.neuralbridge"


async def converse(
    hass: HomeAssistant, text: str, conversation_id: str | None = None
) -> ConversationResult:
    """Send *text* to NeuralBridge through HA's conversation manager."""
    return await conversation.async_converse(
        hass,
        text,
        conversation_id,
        Context(),
        language="en",
        agent_id=NEURALBRIDGE_ENTITY_ID,
    )


def speech(result: ConversationResult) -> str:
    """Return the plain speech text of a conversation result."""
    return str(result.response.speech["plain"]["speech"])
