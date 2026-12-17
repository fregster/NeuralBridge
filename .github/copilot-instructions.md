# Copilot instructions

All rules for AI agents in this repository are in [AGENTS.md](../AGENTS.md) at the repository
root. Read it in full before making changes. It covers the toolchain (`make check`), agent type
definitions, Home Assistant patterns, security and privacy rules, testing rules and the current
work programme.

Most important points:

- Run tools only through `make <target>` or `.venv/bin/python -m <tool>`, never through the
  system `python3`/`pytest`/`ruff`/`black`/`mypy`.
- "Ollama" means the HA Ollama integration (`AGENT_TYPE_INTEGRATED`) unless the user says
  "direct".
- Never log secrets or conversation text. Treat every LLM and HTTP response as untrusted input.
- Tests first; 100 % coverage; never mock `hass.services.async_call` in `tests/integration/`.
- Work is organised by item ID in `docs/planning/platinum-programme.md`.
- Multi-line commit messages: write to a file, then `git commit -F <file>`.
