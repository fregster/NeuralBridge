# Programme: Marketplace release and Platinum quality

**Created:** 2026-12-17 · **Baseline:** [2026-12-quality-review.md](2026-12-quality-review.md)
**Rule tracker:** [`quality_scale.yaml`](../../custom_components/neuralbridge/quality_scale.yaml)
**Reference implementation:** the Pyronix Cloud integration (`ha-pyronix-intergration`, a
sibling repository on the maintainer's machine), which already runs this gate set and targets
Platinum. Copy its patterns; do not edit it.

## Goal

1. **Listed in the HA Marketplace** (the HACS default list) with versioned, reproducible
   releases.
2. **Every rule in the HA Integration Quality Scale is `done` or `exempt` with a reason**, up to
   and including Platinum. Custom integrations are not officially graded; `quality_scale.yaml`
   is our self-assessment, and each rule must hold up under review.
3. **Tests you can trust**: every module tested on its own, branch coverage at 100 %, real-HA
   integration tests, property tests on untrusted input, and mutation testing to measure how
   good the tests are.

## How to work this programme (agents read this)

- **One item = one branch = one PR.** Item IDs (e.g. `P0.3`) go in the branch name and PR
  title: `p0.3-ci-rewrite`.
- Within a phase, items are independent unless "Needs" says otherwise. Phases 2–4 can run in
  parallel once Phase 0 is merged.
- **Definition of done for every item:** gates green (`make check`, or later
  `uv run pre-commit run --all-files`), tests written first, acceptance criteria met,
  `quality_scale.yaml` updated where a rule changed, docs updated, and this file's status column
  ticked.
- Do not mark a Quality Scale rule `done` without a test or document that proves it. Put the
  test name or doc link in the rule's `comment`.
- Do not start an item that needs an open decision (below). Ask instead.

## Decisions needed from the maintainer

| ID | Decision | Recommendation | Why | Decided |
|---|---|---|---|---|
| D1 | Minimum HA and Python | **HA 2026.3+, Python 3.14 only** | Nothing has been released, so no users are stranded. HA dropped 3.13 in 2026.3. Brand images in `brand/` need 2026.3+. One harness instead of two. (Pyronix supports both; that costs a second pinned harness and a 3.13 `conftest` shim.) | **Yes** (2026-12-17): as recommended. Harness HA 2026.10.4 (P0.2). |
| D2 | Formatter | **Ruff format at line length 100** | One tool, matches Pyronix, 100 keeps the diff small. Black then leaves the toolchain. | **Yes** (2026-12-17): Ruff format, line length 100. |
| D3 | Branch model | **Trunk: feature branch → PR → `main`; retire `dev`** | `dev` is 20 commits ahead and has never merged. Required checks only protect what goes through PRs. | **Changed** (2026-12-17): keep `dev` for development; PR `dev` → `main` with every CI check required; releases are tags on `main` that HACS installs. |
| D4 | Licence | Keep GPL-3.0 for HACS; **switch `custom_components/` to Apache-2.0 only if HA core is a goal** | HACS accepts GPL. HA core needs Apache-2.0. Pyronix splits its licences this way. | **Yes** (2026-12-17): dual licence. `custom_components/**` + `hacs.json` Apache-2.0, the rest GPL-3.0-or-later (REUSE.toml). |
| D5 | `detoxify` (about 200 MB with torch) | **Keep optional, document as unsupported on HA OS** | It cannot be installed on most HA installs. It is mocked in tests. | Open: for discussion. |
| D6 | Two i18n systems | **Move UI strings to HA `translations/`; keep `languages/` only for spoken responses** | HA's Gold translation rules only count `strings.json`/`translations/`. | Open: for discussion. |

---

## Done in the review (2026-12-17)

- [x] Pinned `requirements_test.txt`. `make check` passes from a fresh venv again.
- [x] `RouterDecision` optional fields are keyword-only (clears Ruff `PLR0917`).
- [x] `AGENTS.md` is the single source for agent rules. `CLAUDE.md` imports it. Copilot reads
      `.github/copilot-instructions.md` (the old dot-prefixed file was never loaded).
- [x] README corrected (repo owner, requirements, layout). `CONTRIBUTING`, `SECURITY`, PR
      template and `docs/RELEASING.md` added.
- [x] `quality_scale.yaml` holds an honest baseline status for all 54 rules.
- [x] README documents every action and how to remove the integration (P2.6).

---

## Progress log

### 2026-12-17: Waves 0–1 (parallel agents, merged into `dev`)

Delivered: uv + Python 3.14 + HA 2026.3 minimum, Ruff format, the full CI/CD gate set and
release workflow, manifest/brand/dual licence, `runtime_data`, actions in `async_setup`,
entity base class + service device, diagnostics, setup retry, HA's shared web session,
a real-HA integration tier, and 19 focused test modules with Hypothesis property tests.
The suite grew from 1,394 to about 1,980 tests.

**Bugs found by the new tests and fixed:**

| Bug | Found by | Severity |
|---|---|---|
| `conversation_id: None` sent to `conversation.process`: routers **and** processing agents failed on HA 2026.3+ | production log + real-HA tier | High |
| better-profanity scan ran on the event loop (up to 4 s for long input) | async-dependency review | High |
| Language code could load YAML outside `languages/` (path traversal) | property tests | Security |
| Prompt template values re-expanded as `{ha_*}` tokens (a location name could inject sensor states) | focused tests | Security |
| Router reply parser raised on NaN/Infinity/wrong types; `false` read as block | property tests | Medium |
| Router fence stripping corrupted JSON containing U+0085/U+2028 | nightly Hypothesis profile | Low |
| General query with only LOCAL_HA agents gave an empty pipeline (now keeps them as last resort) | focused tests | Medium |
| Capability block gave the router stale score maxima (`27/8`) | focused tests | Medium |
| Bare announce trigger broadcast the trigger word | focused tests | Low |
| Response cache raised on lone surrogates; exact and semantic keys collided | property tests | Medium |

### 2026-12-17: Wave 2 (agents G, H, I) and release 0.2.0b1

| Bug | Fix | Severity |
|---|---|---|
| An HA agent's error reply was spoken as the answer (no failover) | `conversation_response.py`; error replies count as failures (G) | High |
| New conversations got no id; pending confirmations shared a `"default"` key, so one speaker could confirm another's high-stakes action | `_async_handle_message` with HA chat sessions; confirmations keyed by conversation; `downstream_sessions.py` gives each routed agent its own session (H) | Security |
| High-stakes detection read `data["targets"]`, which HA never sends, so it never fired | read `data["success"]` (H) | High |
| Fractional router complexity (0.5) read as block | only an exact 0 blocks (I) | Medium |
| Circuit breaker had no half-open state | one trial call after cooldown; a failure re-opens it (I) | Medium |
| Probe matching too strict on punctuation, too loose on numbers | `benchmark_probe_eval.py` (I) | Low |
| Compound commands over 3 parts silently dropped | the reply says so (I) | Low |
| Pre-router debug log wrote user text | logs the length only | Privacy |

Branch coverage is at 100 % and enforced (`branch = true`). The suite has 2,134 tests and no
expected failures. CI on `dev` is green on both HA legs.

**Open findings for the maintainer (not fixed):**

1. **High-stakes confirmation does not stop the action** (security, needs a design
   decision). The routed HA agent has already carried out the command before NeuralBridge
   asks; "yes" only releases the spoken reply. A real fix must decide before execution
   (e.g. route high-stakes intents through a confirm-first path).
2. `_pending_preference_suggestions` has no size limit or expiry.
3. In the Assist pipeline the shared chat log can hold both the routed agent's and
   NeuralBridge's assistant entries; unsetting `current_chat_log` limits but does not
   remove this.
4. `DEFAULT_HIGH_STAKES_DOMAINS` and `DEFAULT_ANNOUNCE_MEDIA_PLAYERS` are mutable lists
   marked `Final`.

**Mutation baseline (mutmut, 5 pure-logic modules):** 747 mutants, 551 killed, 191 survived,
5 timeouts: **74 % killed**. Target: 90 % before 1.0.

## Phase 0: Stabilise and make the gates real (≈ 1 week)

Nothing else is safe until a red build blocks a merge and the suite runs against the HA that
users run.

| ID | Item | Acceptance criteria | Size | Status |
|---|---|---|---|---|
| P0.1 | **Fix the production router bug**: stop sending `conversation_id: None` to `conversation.process` (integrated router backend); check the 3 other call sites | A test that calls the **real** `conversation.process` service (unmocked `hass` with the `conversation` component set up) fails before the fix and passes after. The HA log on the dev host shows no `string value is None at 'conversation_id'` after deploy. | S | ☑ |
| P0.2 | **Move to `uv` + `pyproject` dependency groups + `uv.lock`** (lint / test / ha groups as in Pyronix). Pin `pytest-homeassistant-custom-component` per D1. Delete `requirements_test.txt` and `pytest.ini` (config moves into `pyproject`). Update `Makefile` targets to `uv run`. | `uv sync --frozen && uv run pytest` passes from a fresh clone. Dependabot ignores the HA pin (bumped by hand). | M | ☑ (2026-12-17; the Dependabot ignore lands with P0.7) |
| P0.3 | **Rewrite CI** on the Pyronix model: `permissions: {}`, concurrency, actions pinned by SHA, `persist-credentials: false`. Jobs: lint (ruff, format, mypy, codespell), tests (with the D1 matrix), **hassfest and HACS on every PR**, gitleaks over full history, actionlint + zizmor, and a `PYTHONDEVMODE` asyncio-debug test job. | Every job runs on PRs to `main`. A deliberate lint error, test failure or leaked fake secret each turns the run red. | M | ☑ |
| P0.4 | **Required status checks on `main`**: add every P0.3 job to the "Protect Main" ruleset. Apply D3. | A PR with a failing job cannot be merged (proved with a throwaway PR). | S | ☐ |
| P0.5 | **pre-commit = CI, locally**: align hook versions with the lock file; add mypy (local hook through `uv run`), gitleaks, codespell, actionlint, zizmor, `check-added-large-files`, `detect-private-key`. Add a **pre-push** stage that runs the fast unit tests. Reinstall the hooks on Python 3.14 (D1). | `pre-commit run --all-files` and `pre-commit run --hook-stage pre-push` both pass. `.git/hooks/pre-commit` no longer points at Python 3.12. | S | ☑ |
| P0.6 | **Test isolation and warnings**: fix the 2 tests that open real sockets on the current harness. Remove stray `@pytest.mark.asyncio` marks and fix the never-awaited `AsyncMock`. Set `filterwarnings = ["error"]`. Add `pytest-timeout` and `pytest-randomly`. | 0 warnings. The suite passes on the current HA with random ordering. | S | ☑ (2026-12-17) |
| P0.7 | **Supply chain**: Dependabot (actions, uv, pre-commit; weekly; 7-day cooldown), CodeQL (weekly + PR), OSV-Scanner over `uv.lock` (daily + PR). | Three workflows green. The Security tab gets results. | S | ☑ |
| P0.8 | **Gate thresholds**: branch coverage on, `fail_under = 100`. Separate 100 % check on `config_flow.py`. Add a module-size gate (`tools/check_module_size.py` from Pyronix) **with a baseline allow-list of today's oversized files, as a ratchet**: lists only shrink. Tighten complexity to 10 the same way. | Gates pass. Adding lines to an allow-listed file over its baseline fails. | M | ☑ module-size ratchet and branch coverage at 100 % (complexity 10 still to tighten) |

## Phase 1: Release pipeline and Marketplace listing (≈ 1 week, needs Phase 0)

| ID | Item | Acceptance criteria | Size | Status |
|---|---|---|---|---|
| P1.1 | **Manifest and HACS metadata**: `codeowners: ["@fregster"]`; fix the `documentation` and `issue_tracker` URLs; add `integration_type: "service"` and `loggers`; drop `aiohttp` from `requirements` (HA core provides it); pin `better-profanity`; `single_config_entry: true`. In `hacs.json`, remove `filename` or set `zip_release: true` (see P1.3), and set `homeassistant` per D1. | hassfest + HACS action green. | S | ☑ |
| P1.2 | **Brand assets**: `custom_components/neuralbridge/brand/icon.png` (256²), `icon@2x.png` (512²), plus dark and logo variants if available. Original artwork, no HA branding. | HACS "brands" check passes. The icon shows in HA 2026.3+. | S | ☑ |
| P1.3 | **Release workflow** (`release.yml`, triggered by a `v*` tag): check the tag equals `manifest.json` `version`; run the full gate set; build `neuralbridge.zip` from `custom_components/neuralbridge/`; create a **GitHub Release** with generated notes and the zip attached. Pre-release when the tag has `-beta`/`-rc`. Least privilege (`contents: write` only on the publish job). | A dry run on a fork, then a real `v0.2.0b1` pre-release. The tag/version mismatch path is tested and fails. | M | ☑ |
| P1.4 | **Repository metadata**: topics (`home-assistant`, `hacs`, `hacs-integration`, `homeassistant-custom-component`, `conversation-agent`, `llm`, `ollama`, `assist`); short description. | `gh repo view` shows them. | XS | ☑ (2026-12-17; manifest category `ai_voice`) |
| P1.5 | **Changelog and versioning policy**: `docs/CHANGELOG.md` (Keep a Changelog), SemVer, and the release notes template in `docs/RELEASING.md`. | The first release has a changelog entry. | XS | ☑ |
| P1.6 | **First stable release and HACS default submission**: after a beta soak on the dev host, release `v0.2.0` and open the PR to `hacs/default` (`integration` file, alphabetical). | All `hacs/default` automated checks pass. (Review can take months, which is outside our control.) | S | ☐ |

## Phase 2: Bronze completion (needs Phase 0)

| ID | Rule(s) | Item | Size | Status |
|---|---|---|---|---|
| P2.1 | `runtime-data` | Typed `NeuralBridgeData` dataclass on `entry.runtime_data` (`type NeuralBridgeConfigEntry = ConfigEntry[NeuralBridgeData]`). Remove `hass.data[DOMAIN]`. | M | ☑ |
| P2.2 | `action-setup` | Move service registration to `async_setup` in a focused `services.py`. Handlers resolve entries through `hass.config_entries.async_loaded_entries(DOMAIN)`. | S | ☑ |
| P2.3 | `has-entity-name`, `entity-translations` (start) | `_attr_has_entity_name = True`, `translation_key` on every entity, names in `strings.json`. | S | ☑ |
| P2.4 | `common-modules` | `entity.py` base class (device info, has_entity_name, dispatcher wiring) shared by sensors and the conversation entity. | S | ☑ |
| P2.5 | `test-before-setup` | Decide: either check required resources (e.g. a configured router entity exists) and raise `ConfigEntryNotReady`, or mark `exempt` with the reason (multi-agent failover is the design). | S | ☑ |
| P2.6 | `docs-removal-instructions`, `docs-actions` | README sections: removing the integration, and every action with its fields and an example. | XS | ☐☑ (review) |
| P2.7 | `dependency-transparency` | Pin `better-profanity`; document `detoxify` per D5. | XS | ◐ pinned; detoxify waits on D5 |

## Phase 3: Silver (needs Phase 2.1–2.2)

| ID | Rule(s) | Item | Size | Status |
|---|---|---|---|---|
| P3.1 | `action-exceptions`, `exception-translations` (start) | Service handlers raise `ServiceValidationError` (bad input, such as an unknown `agent_id`) and `HomeAssistantError` (failures), with `translation_key`. | S | ☑ |
| P3.2 | `reauthentication-flow` | Reauth for agents that hold API keys (Brave). Raise `ConfigEntryAuthFailed` on a 401/403 from the provider. | M | ☐ |
| P3.3 | `log-when-unavailable`, `entity-unavailable` | The circuit breaker logs **once** on open and **once** on recovery. Per-agent entities go `unavailable` while their circuit is open (or are marked exempt with a reason). | S | ☑ |
| P3.4 | `parallel-updates` | `PARALLEL_UPDATES = 0` in `sensor.py` and `conversation.py`. | XS | ☑ |
| P3.5 | `integration-owner` | Done by P1.1 (correct codeowner). | — | ☑ |
| P3.6 | `config-entry-unloading` | Background work through `entry.async_create_background_task`. Nothing outlives an unload (test: unload with a benchmark in flight). | S | ☑ |

## Phase 4: Test architecture (can run alongside Phases 2–3)

The aim is tests that **find bugs**, not just tests that cover lines. The production bug in
P0.1 had 100 % line coverage.

| ID | Item | Acceptance criteria | Size | Status |
|---|---|---|---|---|
| P4.1 | **Give helper modules a narrow interface** instead of `self._agent._x` (121 uses, 33 attributes). Introduce small Protocols or context objects (e.g. `RoutingContext`, `AgentRegistry`) passed in at construction. Do one module per PR, starting with `router_engine` and `pipeline_executor`. | `grep -c 'self\._agent\._'` falls to 0 over the series. Each refactored module is built in its tests without a `NeuralBridgeAgent`. | L | ☐ |
| P4.2 | **One test module per source module.** Split `test_conversation.py` (8,108 lines) and `test_config_flow.py` (3,574) by behaviour; no test file over 500 lines. Add the missing ~30 module tests. | Every `custom_components/neuralbridge/**/x.py` has `tests/unit/**/test_x.py`. The module-size gate covers `tests/`. | L | ◐ 19 new focused test modules; big files not split yet |
| P4.3 | **Real integration tier** in `tests/integration/`: the real `hass` fixture with the `conversation` component loaded, NeuralBridge set up through its config flow, HTTP faked with `aioclient_mock` (Ollama, Brave). **Never mock `hass.services.async_call`** in this tier. Cover routing, failover, the circuit breaker, guard rails, cache, and setup/unload/reload. Replace the skipped `test_full_flow.py`. | At least one end-to-end test for each agent type and each RouterDecision branch. P0.1 would have been caught. | L | ◐ routing, failover, agent types, lifecycle; breaker/guard rails/cache to do |
| P4.4 | **Property-based tests (Hypothesis)** for every parser of untrusted input: router JSON (`router_decision`, `router_utils`), Ollama and Brave responses, guard-rail patterns, cache-key normalisation, language YAML. A nightly job runs the `nightly` profile. | Parsers never raise on arbitrary input (they return `None` or a fallback). Round-trip properties hold. | M | ☑ |
| P4.5 | **Mutation testing (mutmut)**, weekly, report only, scoped to the pure-logic modules (`router_decision`, `router_utils`, `circuit_breaker`, `response_cache`, `guard_rail`, `session_memory`). | A baseline score is recorded here. Surviving mutants are triaged into test PRs. | M | ☑ |
| P4.6 | **Supported-HA compatibility job**: a weekly CI run against the newest `pytest-homeassistant-custom-component` (unpinned), which opens an issue when it fails. | We hear about HA API breaks before users do. | S | ☑ |
| P4.7 | **Deploy smoke test**: script `tools/deploy_test_ha.sh` (Pyronix pattern) to push to the dev HA host, restart, and scan `ha core logs` for `neuralbridge` ERROR/WARNING lines. Run it before every release. | A documented step in `docs/RELEASING.md`. | S | ☐ |

## Phase 5: Gold (needs Phases 2–3)

| ID | Rule(s) | Item | Size | Status |
|---|---|---|---|---|
| P5.1 | `devices` | A service device per config entry (`DeviceEntryType.SERVICE`). Optionally one device per agent. | S | ☑ |
| P5.2 | `diagnostics` | `diagnostics.py` with `async_redact_data` (API keys, URLs with credentials, conversation text). A test proves redaction. | S | ☑ |
| P5.3 | `entity-category`, `entity-disabled-by-default`, `entity-device-class` | Statistics sensors become `DIAGNOSTIC`. Per-agent sensors are disabled by default. Device classes or units where they apply (latency → `DURATION`, ms). | S | ☑ |
| P5.4 | `entity-translations`, `icon-translations`, `exception-translations` | Finish D6: every UI string comes from `strings.json`, `icons.json` exists, and `translations/` has de, es and fr (taken from `languages/`). | M | ◐ entity names, icons, action errors; options labels wait on D6 |
| P5.5 | `reconfiguration-flow` | `async_step_reconfigure` for entry-level settings. | M | ☐ |
| P5.6 | `repair-issues` | Repair issues for: missing router or agent entity, invalid API key (until reauth completes), and `detoxify` enabled but not installed. | M | ☐ |
| P5.7 | `dynamic-devices`, `stale-devices` | Agents added or removed in options create or remove their entities and devices without a restart. | M | ☐ |
| P5.8 | `docs-*` (Gold) | README sections: how data updates, known limitations, supported providers, and use cases (much already exists; restructure). | S | ☑ |
| P5.9 | `discovery`, `discovery-update-info` | Mark `exempt`: a software router with nothing to discover. (Zeroconf for Ollama could be a later enhancement.) | XS | ☑ |

## Phase 6: Platinum and structure (needs Phase 5)

| ID | Rule(s) | Item | Size | Status |
|---|---|---|---|---|
| P6.1 | `inject-websession` | All 5 `aiohttp.ClientSession()` uses replaced with `async_get_clientsession(hass)`, injected into clients. No client closes a session it does not own. | M | ☑ |
| P6.2 | `async-dependency` | Confirm every I/O path is async (it is today), and that `better-profanity` loading stays in the executor. Optional, only for the HA-core route: move the Ollama and Brave clients into a PyPI library (Pyronix model). | S / L | ☑ |
| P6.3 | `strict-typing` | Already passes `mypy --strict`. Add `py.typed` and remove module-level `ignore_missing_imports` overrides that are no longer needed (`pyproject` reports 3 unused sections). | XS | ☐ |
| P6.4 | Structure | **Split `config_flow.py` (2,706 lines, 59 steps)** into a focused package (`config_flow/` + `options/agents.py`, `options/guard_rails.py`, `options/router.py` …). Shrink every allow-listed oversized module until the P0.8 allow-list is empty. | L | ☐ |
| P6.5 | Docs consolidation | Merge `DEVELOPMENT_GUIDE.md`, `CODING_STANDARDS.md` and `STANDARDS_REFERENCE.md` into one standards document. `AGENTS.md` links to it. | S | ☐ |

## Phase 7: Feature work resumes

Feature 7 (multi-user profiles; see [feature-backlog.md](feature-backlog.md)) and the Python
3.14 plan ([python-3.14-upgrade.md](python-3.14-upgrade.md), which D1 replaces) wait until the
Phase 0 gates are live, so new features are built to the new standard.

---

## Progress summary

| Phase | Items | Done |
|---|---|---|
| 0 Gates | 8 | 7 |
| 1 Release | 6 | 5 |
| 2 Bronze | 7 | 6 (+1 partial) |
| 3 Silver | 6 | 5 |
| 4 Tests | 7 | 3 (+2 partial) |
| 5 Gold | 9 | 5 (+1 partial) |
| 6 Platinum | 5 | 2 |
