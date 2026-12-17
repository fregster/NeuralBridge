# AGENTS.md

Rules and context for AI coding agents (Claude Code, Copilot, Codex …) and humans working in
this repository. **This file is the single source of truth.** `CLAUDE.md` and
`.github/copilot-instructions.md` only point here. Where another document disagrees, this file
wins; fix the other document.

## What this is

**NeuralBridge** is a Home Assistant custom integration (domain `neuralbridge`). It is a
conversation agent for the Assist pipeline that routes each request through several AI agents:
optional **router** agents classify the request, then **processing** agents are tried in
priority order, with failover, circuit breakers, caching, guard rails, session memory and
benchmark-driven routing. It ships through HACS (the HA Marketplace from 2026.11).

**Where we are (December 2026):** feature-rich, not yet released. The current work is
[docs/planning/platinum-programme.md](docs/planning/platinum-programme.md): make the gates real,
release to the Marketplace, and reach HA Quality Scale Platinum. Rule status is tracked in
[custom_components/neuralbridge/quality_scale.yaml](custom_components/neuralbridge/quality_scale.yaml).
The baseline findings are in
[docs/planning/2026-12-quality-review.md](docs/planning/2026-12-quality-review.md).
**Pick work from the programme by item ID.** Do not start an item that depends on an open
decision (D3–D6; D1 and D2 are decided); ask the maintainer.

This repository is its own git repo inside a parent folder of other repos. **Change only this
repository.** Sibling repos (e.g. `ha-pyronix-intergration`, which is the reference for gates,
release and Quality Scale patterns) may be *read* for examples, never edited.

## Quick start

```bash
uv sync                     # Python 3.14 venv in .venv from uv.lock (pinned HA 2026.10.4 harness)
uv run pre-commit install   # once per clone
make check                  # ruff check → ruff format --check → mypy → pytest (100 %). Must be green.
```

- **Always use `make <target>` or `uv run <tool>`.** Never run bare `pytest`, `python3`, `ruff`
  or `mypy`; the system Python may be another version with an incompatible `homeassistant`.
- `make lint` first while iterating (fast), then `make check` before you hand work back.
- **Python and HA versions (decision D1):** **Python 3.14 only**; Python 3.13 is not supported.
  The **minimum HA is 2026.3**; the test harness is HA **2026.10.4**
  (`pytest-homeassistant-custom-component==0.13.375`); **production runs HA 2026.12**. Do not
  use HA APIs newer than 2026.3. (Older docs mentioning Python 3.13 or HA 2026.2 are out of
  date.)
- The `ha` dependency group in `pyproject.toml` is pinned exactly on purpose and bumped by hand,
  never floated. `hassil`, `home-assistant-intents` and `gazetteer-matcher` must match
  `homeassistant/components/conversation/manifest.json` and `package_constraints.txt` for the
  pinned HA, or every module importing `homeassistant.components.conversation` fails to collect.
- HA 2026.10+ aliases `voluptuous` to probatio at runtime. Keep importing `voluptuous` (HA 2026.3
  has no probatio); mypy treats it as untyped (see the override in `pyproject.toml`).
- Formatter is **Ruff format** (decision D2), line length 100. Black is no longer used.
- pytest runs with `filterwarnings = ["error"]`, random test order (`pytest-randomly`) and a 30 s
  per-test timeout. Fix a warning at its source; only Home Assistant's own warnings may get a
  narrowly scoped ignore with a comment.

## Gates (what currently blocks you)

| Stage | Runs | Status |
|---|---|---|
| Commit | pre-commit: ruff `--fix`, ruff format, whitespace, YAML/JSON | Partial: no mypy, tests or secret scan (P0.5) |
| Pre-push | none | Planned (P0.5) |
| PR → `main` | CI: ruff, black, mypy, pytest at 100 % | **Not required to merge** (P0.4); hassfest/HACS only on `main` (P0.3) |
| Release | none | Planned (P1.3); see [docs/RELEASING.md](docs/RELEASING.md) |

Treat `make check` as the gate whatever CI enforces. Thresholds: 100 % coverage (line; branch
from P0.8), mypy `--strict`, ruff complexity ≤ 15 (moving to 10), line length 100.

## Agent types (critical: do not confuse these)

| Constant | Value | Transport | Use |
|---|---|---|---|
| `AGENT_TYPE_LOCAL_HA` | `"home_assistant"` | HA conversation service, **always** `conversation.home_assistant` | Device control through the built-in intent engine. `assist_mode=True` (default) accepts only `action_done` responses; anything else falls through to the next agent. `assist_mode=False` accepts any non-empty reply. |
| `AGENT_TYPE_INTEGRATED` | `"existing_integration"` | HA conversation service, **user-selected** entity | Any HA-registered LLM: the **HA Ollama integration**, Gemini, OpenAI, Claude. Gets verbosity hints. No `assist_mode`. |
| `AGENT_TYPE_OLLAMA` | `"ollama"` | **Direct HTTP** to an Ollama server, bypassing HA | Niche. NeuralBridge owns the HTTP call and system prompt. |
| `AGENT_TYPE_WEB_SEARCH` | `"web_search"` | **Direct HTTP** to Brave Search / Brave Answers | Real-time facts. No HA involvement. |

**"Ollama" means the HA Ollama integration (`AGENT_TYPE_INTEGRATED`) unless the user explicitly
says "direct".** About 99 % of HA + Ollama users have the integration. Do not build features on
the direct `AGENT_TYPE_OLLAMA` path by default.

Router agents have `is_router=True` (priority 0 sets it automatically). They run first and
return a `RouterDecision` (`local_ha`, `complexity`, `web_search`, `intent_hint`, `confidence`,
`dimension`, `suggested_agent_order` …). `local_ha=True` promotes LOCAL_HA agents and
`web_search=True` promotes WEB_SEARCH agents. Processing agents (priority 1–100, lower first) are
then tried until one succeeds.

## Architecture map

```
conversation.py  NeuralBridgeAgent (ConversationEntity): async_process → _compute_result
  ├─ guard_rail.py (+ _action_handler, _cache, _types, toxicity_checker, ai_safety_checker)
  ├─ confirmation_flows.py, high_stakes_handler.py, preference_confirmation_handler.py
  ├─ router_engine.py → router_backends/{integrated,ollama}_router_backend.py
  │                   → router_decision.py (parse untrusted LLM JSON), router_utils.py
  ├─ pipeline_executor.py → agent_retry_engine.py → agent_backend.py
  │       ├─ llm_agent_proxy.py, ollama_client.py, web_search_client.py → providers/brave_*
  │       └─ circuit_breaker.py, response_cache.py, session_memory.py, statistics.py
  ├─ fragment_processor.py (compound commands), prompt_builder.py, entity_context.py
  └─ preference_memory.py / preference_analyser.py (adaptive learning, F15)
agent_benchmark.py + benchmark_*.py + probes/   agent capability profiling (F14)
config_flow.py   setup + options flow (2,700 lines; split planned in P6.4)
sensor.py        statistics / per-agent / preferences sensors (dispatcher-driven)
const/           constants package, one module per domain (see below)
languages/*.yaml own i18n for UI labels and spoken responses (en_gb is the source)
prompts/*.txt    router / agent / safety prompt templates
```

More detail: [docs/architecture/README.md](docs/architecture/README.md).

**Known design debt:** the helper modules reach into `NeuralBridgeAgent` private attributes
(`self._agent._x`, 121 uses). **Do not add new uses.** Pass what a helper needs through its
constructor or a small Protocol (P4.1).

## Rules for new and changed code

### Security and privacy (non-negotiable)
- Never log secrets (API keys, tokens, URLs with credentials) or conversation text. Log lengths,
  IDs and outcomes instead. The only exception is the user's explicit `debug_with_query` router log
  level.
- Validate all external input at the boundary: config-flow input, service data, and **every LLM
  or HTTP response** (treat it as hostile; parsers return `None`/fallback, never raise).
- Fail closed. Sanitise error messages shown to users. Never hard-code credentials.
- Local first: try local agents before cloud ones, send the cloud only what it needs, and make
  cloud use visible to the user.

### Home Assistant patterns (use these; the old code is being migrated)
- HTTP: `async_get_clientsession(hass)` injected into clients. **Never** create
  `aiohttp.ClientSession()` (Platinum `inject-websession`).
- Entry state: `entry.runtime_data` (typed dataclass), not `hass.data[DOMAIN]` (P2.1).
- Services: register in `async_setup`; raise `ServiceValidationError` / `HomeAssistantError`
  with a `translation_key`.
- Background work: `entry.async_create_background_task`, not `hass.async_create_task`.
- Entities: `_attr_has_entity_name = True` + `translation_key`; `DeviceInfo`; diagnostic
  entities get `EntityCategory.DIAGNOSTIC`.
- No blocking I/O on the event loop: file reads and CPU-heavy libraries go through
  `hass.async_add_executor_job`. Every network call has an `asyncio.timeout`.
- `conversation.process` payloads: **omit** optional keys; never send `None` (current HA
  rejects `conversation_id: None`, which caused a production bug).

### Constants
`const/` is a package. **Never add constants to `const/__init__.py`.** Add them to the domain
module (`core`, `agent`, `guard_rail`, `router`, `web_search`, `benchmark`, `preference`,
`features`) with a `Final` annotation, then re-export them in `const/__init__.py` (import list
and `__all__`).

### User-facing strings
- No user-facing text hard-coded in Python.
- HA UI text (config flow, entity names, exceptions, actions) → `strings.json` +
  `translations/`.
- Labels built at runtime and spoken responses → `languages/en_gb.yaml` first (British
  spelling), with the same key in every other `languages/*.yaml`. Read them through
  `_s()`/`_localized()`/`get_string()`. `tests/unit/test_translations.py` checks key parity.
- Decision D6 moves UI labels to HA translations. Follow the current pattern until it lands.

### Size and focus
- Functions ≤ 50 lines (target 20–30), complexity ≤ 15 (target 10), nesting ≤ 4.
- New modules: one responsibility, stated in the first line of the module docstring, ≤ 300
  lines. No `utils`/`helpers`/`misc` dumping grounds. Do not grow modules that are already over
  300 lines; split them by responsibility.
- `# noqa` / `# type: ignore` need the rule code **and** a reason.

## Testing rules

- **Test first.** Every function, branch, error path, timeout and edge case. 100 % coverage is
  the floor, not the goal: the production `conversation_id` bug had 100 % line coverage.
- **New modules get their own test module** (`tests/unit/test_<module>.py`). Do not add more to
  `tests/unit/test_conversation.py` (8,100 lines); put new entity-level tests in a new,
  behaviour-named file.
- Unit tests mock collaborators. **Integration tests (`tests/integration/`) use the real `hass`
  fixture with the `conversation` component loaded, and fake HTTP with `aioclient_mock`. Never
  mock `hass.services.async_call` there.** That is what catches HA schema changes.
- No real network: the HA harness blocks sockets, and the current harness turns an attempted
  connection into a test error.
- Parsers of untrusted input get property tests (Hypothesis) as P4.4 lands.
- Async tests need no `@pytest.mark.asyncio` (`asyncio_mode = auto`); never put it on a sync
  test.

## Repository layout rules

- Source: `custom_components/neuralbridge/`. Tests: `tests/unit/`, `tests/integration/`,
  `tests/fixtures/`. Examples: `config/examples/`. Docs: `docs/` (user guides in
  `docs/user-guide/`, design and planning in `docs/planning/`, architecture in
  `docs/architecture/`).
- Root Markdown files: only `README.md`, `AGENTS.md` and `CLAUDE.md`. GitHub community files
  (`CONTRIBUTING.md`, `SECURITY.md`, templates) live in `.github/`.
- **Ask before creating a new top-level or `docs/` directory.** Programme items that name a new
  path (e.g. `tools/`, `brand/`) count as approved.

## Dev Home Assistant host

The maintainer's dev HA instance runs the working copy (VS Code SFTP upload-on-save; connection
details are in the git-ignored `.vscode/sftp.json`, never copy them into tracked files). You may
use SSH to read logs when the maintainer allows it in the session:

```bash
ha core logs --lines 5000 | grep -i neuralbridge     # on the HA host
```

**Read-only unless the maintainer explicitly asks:** do not restart HA, edit `/config`, or call
services. Remove any personal data from log excerpts before putting them in docs or commits.

## Git and workflow

- Commit only when the maintainer asks. One concern per commit. Conventional prefixes:
  `feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `chore:`, `ci:`, `security:`.
- Branch per programme item: `p0.1-router-conversation-id`. PRs target `main` (decision D3; until
  then `dev` is the integration branch).
- Multi-line commit messages: write the message to a file and use `git commit -F <file>`. Inline
  multi-line `-m` strings and heredocs break some agent terminals.
- When pre-commit auto-fixes files, `git add` them and commit again.
- Keep this file current. If you learn something a future agent would trip over, add it here in
  the right section.
