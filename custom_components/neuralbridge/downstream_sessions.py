"""Per-agent conversation ids for the HA conversation agents NeuralBridge calls.

Design choice (privacy first): NeuralBridge does **not** forward its own
conversation id to the HA conversation agents it routes to. Doing so would make
each agent open NeuralBridge's chat log, so a cloud LLM would read turns that a
local agent answered (data minimisation) and two writers would race on the same
HA chat log. Instead every downstream agent keeps its own HA chat session: the
first call sends no id, HA starts a session and returns its id, and later turns
of the same NeuralBridge conversation send that id back to the same agent. The
agent therefore keeps its own multi-turn context and sees only its own turns.

Ids from other agents' responses are untrusted: only a non-empty string of
bounded length is kept. The mapping is bounded (least recently used conversation
dropped first); a stale id is harmless because HA starts a fresh session for an
unknown or expired id and NeuralBridge then stores the new one.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Final

MAX_CONVERSATIONS: Final = 256
_MAX_ID_LENGTH: Final = 256


class DownstreamSessions:
    """Map (NeuralBridge conversation, downstream agent entity) to the agent's own id."""

    def __init__(self, max_conversations: int = MAX_CONVERSATIONS) -> None:
        """Create an empty mapping holding at most *max_conversations* conversations."""
        self._max = max_conversations
        self._ids: OrderedDict[str, dict[str, str]] = OrderedDict()

    def get(self, conversation_id: str | None, entity_id: str) -> str | None:
        """Return the id *entity_id* gave this conversation, or None to start a new one."""
        if not conversation_id or (agents := self._ids.get(conversation_id)) is None:
            return None
        self._ids.move_to_end(conversation_id)
        return agents.get(entity_id)

    def remember(self, conversation_id: str | None, entity_id: str, response: Any) -> None:
        """Store the conversation id in *response* (a ``conversation.process`` reply)."""
        if not conversation_id or not isinstance(response, dict):
            return
        downstream_id = response.get("conversation_id")
        if not isinstance(downstream_id, str) or not 0 < len(downstream_id) <= _MAX_ID_LENGTH:
            return
        self._ids.setdefault(conversation_id, {})[entity_id] = downstream_id
        self._ids.move_to_end(conversation_id)
        while len(self._ids) > self._max:
            self._ids.popitem(last=False)
