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
decision (D5 and D6 are open; D1–D4 are decided, see the programme); ask the maintainer.

This repository is its own git repo inside a parent folder of other repos. **Change only this
repository.** Sibling repos (e.g. `ha-pyronix-intergration`, which is the reference for gates,
release and Quality Scale patterns) may be *read* for examples, never edited.

## Quick start

```bash
uv sync                     # Python 3.14 venv in .venv from uv.lock (pinned HA 2026.10.4 harness)
uv run pre-commit install   # once per clone: installs the pre-commit AND pre-push hooks
make check                  # ruff check → ruff format --check → mypy → pytest (100 %). Must be green.
make precommit              # every commit-stage hook over every file (what CI's lint job runs)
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

## Gates

| Stage | Runs |
|---|---|
| Commit (pre-commit) | whitespace/EOF/line endings, TOML/YAML/JSON, large files, private keys, gitleaks, ruff check, ruff format, codespell, actionlint, zizmor, mypy (`custom_components`, `tools`), module-size ratchet |
| Push (pre-push) | the whole test suite, fixed order, stop at first failure |
| Push to `dev`, PR to `dev`/`main` (`ci.yml`) | `lint`, `test` (100 %, plus `config_flow.py` at 100 % on its own), `test-min-ha` (HA 2026.3.x), `test-devmode` (asyncio debug), `hassfest`, `hacs`, `secrets` (gitleaks history), `workflows` (actionlint + zizmor). **All are required checks on `main`.** |
| Tag `v*` on `main` (`release.yml`) | tag = manifest version, commit on `main`, every CI job again, then the GitHub Release (+ zip) that HACS installs |
| Reports only | CodeQL, OSV dependency audit (`osv-scanner.toml`), nightly Hypothesis + weekly mutmut (`nightly.yml`), weekly newest-HA run (`compat.yml`) |

Branch model (decision D3): work on `dev` (directly for small changes, or a branch per
programme item with a PR into `dev`); `main` only moves through a PR from `dev` that passes
every required check; releases are tags on `main`. Details: [docs/RELEASING.md](docs/RELEASING.md).

Thresholds: 100 % line **and branch** coverage, mypy `--strict`, ruff complexity ≤ 15, line length 100.

**Module-size ratchet** (`tools/check_module_size.py`, `[tool.module-size]` in
`pyproject.toml`): 300 lines for `custom_components/`, 500 for `tests/`, 200 for `tools/`.
Files over budget are listed in `[tool.module-size.baseline]` and **may only shrink**; when one
shrinks, lower its number, and remove it once it is within budget. Never raise a baseline to
make room: split the module by responsibility instead.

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
conversation.py  NeuralBridgeAgent (ConversationEntity): _async_handle_message → _compute_result
  ├─ guard_rail.py (+ _action_handler, _cache, _types, toxicity_checker, ai_safety_checker)
  ├─ confirmation_flows.py, high_stakes_handler.py, preference_confirmation_handler.py
  ├─ router_engine.py → router_backends/{integrated,ollama}_router_backend.py
  │                   → router_decision.py (parse untrusted LLM JSON), router_utils.py
  ├─ pipeline_executor.py → agent_retry_engine.py → agent_backend.py
  │       ├─ llm_agent_proxy.py, ollama_client.py, web_search_client.py → providers/brave_*
  │       ├─ conversation_response.py (error replies), downstream_sessions.py (per-agent ids)
  │       └─ circuit_breaker.py, response_cache.py, session_memory.py, statistics.py
  ├─ fragment_processor.py (compound commands), prompt_builder.py, entity_context.py
  └─ preference_memory.py / preference_analyser.py (adaptive learning, F15)
agent_benchmark.py + benchmark_*.py + probes/   agent capability profiling (F14)
__init__.py      async_setup (actions) / async_setup_entry / unload
runtime_data.py  NeuralBridgeData on entry.runtime_data; merged_config(entry)
services.py      the four actions, registered once in async_setup
entity.py        base entity: has_entity_name, service DeviceInfo, dispatcher wiring
diagnostics.py   redacted config-entry diagnostics
config_flow.py   setup + options flow (2,700 lines; split planned in P6.4)
sensor.py        statistics / per-agent / preferences sensors (diagnostic, dispatcher-driven)
const/           constants package, one module per domain (see below)
languages/*.yaml own i18n for UI labels and spoken responses (en_gb is the source)
prompts/*.txt    router / agent / safety prompt templates
brand/           icons and logos (generated by tools/brand/generate_brand.py; never edit by hand)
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

### Home Assistant patterns (the code follows these; keep it that way)
- HTTP: `async_get_clientsession(hass)` injected into clients. **Never** create
  `aiohttp.ClientSession()` (Platinum `inject-websession`).
- Entry state: `entry.runtime_data` (`NeuralBridgeData`, `runtime_data.py`). Never `hass.data`.
  Code that may run while the entry is unloaded uses `get_runtime_data()` (returns `None`).
- Services: register in `async_setup`; raise `ServiceValidationError` / `HomeAssistantError`
  with a `translation_key`.
- Background work: `entry.async_create_background_task`, not `hass.async_create_task`.
- Entities: `_attr_has_entity_name = True` + `translation_key`; `DeviceInfo`; diagnostic
  entities get `EntityCategory.DIAGNOSTIC`.
- No blocking I/O on the event loop: file reads and CPU-heavy libraries go through
  `hass.async_add_executor_job`. Every network call has an `asyncio.timeout`.
- `conversation.process` payloads: **omit** optional keys; never send `None` (current HA
  rejects `conversation_id: None`, which caused a production bug).
- A HA conversation response with `response_type == "error"` is a failure, never an answer.
  Use the helpers in `conversation_response.py`.
- Conversation ids: HA's base `async_process` opens the chat session, so every turn has a real
  id (`chat_log.conversation_id`). Never fall back to a shared key such as `"default"`; refuse
  instead. Never forward NeuralBridge's id to a routed agent: `downstream_sessions.py` keeps
  each agent's own id.
- `manifest.json` must not contain `homeassistant` (hassfest rejects it for custom
  integrations); the minimum HA lives in `hacs.json` only.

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
- Parsers of untrusted input get property tests (Hypothesis, `@pytest.mark.hypothesis`). The
  default profile is fast; `HYPOTHESIS_PROFILE=nightly uv run pytest -m hypothesis --no-cov
  --timeout=0` runs 5,000 examples each (the nightly workflow does this).
- Integration tier layout: `tests/integration/conftest.py` (fixtures `conversation_ready`,
  `add_fake_llms`, `setup_neuralbridge`), `fake_llm.py` (a real `ConversationEntity` whose reply
  you set and which records what it received), `agent_configs.py` (agent dict builders),
  `conversation_client.py` (`converse()`, `speech()`).
- Shared unit fixtures for runtime data live in `tests/conftest.py` (`make_runtime_data`,
  `setup_integration`, `loaded_entry`).
- Async tests need no `@pytest.mark.asyncio` (`asyncio_mode = auto`); never put it on a sync
  test.

## Repository layout rules

- Source: `custom_components/neuralbridge/`. Tests: `tests/unit/`, `tests/integration/`,
  `tests/fixtures/`. Examples: `config/examples/`. Docs: `docs/` (user guides in
  `docs/user-guide/`, design and planning in `docs/planning/`, architecture in
  `docs/architecture/`).
- Root Markdown files: only `README.md`, `AGENTS.md` and `CLAUDE.md`. GitHub community files
  (`CONTRIBUTING.md`, `SECURITY.md`, templates) live in `.github/`.
- **Licensing (decision D4):** `custom_components/**` and `hacs.json` are Apache-2.0; everything
  else is GPL-3.0-or-later. `REUSE.toml` maps paths to licences, so files need no SPDX header;
  `reuse lint` runs in CI. The root `LICENSE` (GPL-3.0) must stay, because GitHub and HACS read
  it. See [docs/LICENSING.md](docs/LICENSING.md).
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
- Work on `dev` (decision D3). For a programme item, branch from `dev`
  (`p0.1-router-conversation-id`) and open the PR into `dev`. Only the release flow opens PRs
  from `dev` into `main`.
- Multi-line commit messages: write the message to a file and use `git commit -F <file>`. Inline
  multi-line `-m` strings and heredocs break some agent terminals.
- When pre-commit auto-fixes files, `git add` them and commit again.
- Keep this file current. If you learn something a future agent would trip over, add it here in
  the right section.
