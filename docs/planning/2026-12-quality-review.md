# Quality and release-gate review (December 2026)

**Date:** 2026-12-17
**Scope:** this repository only (`fregster/NeuralBridge`, branch `dev` at `a44182a`)
**Purpose:** baseline before the work in [platinum-programme.md](platinum-programme.md).
Every finding here was measured, not assumed. The commands are listed so the numbers can be
re-checked.

---

## 1. Headline

The code is in better shape than the release process. Lint, format and strict typing are clean,
and the suite has 1,394 tests at 100 % line coverage. But nothing has ever been released.
`main` is 20 commits behind `dev`. No CI check is required to merge. A fresh clone could not run
the tests at all. The suite tests an HA version 10 releases older than the one in production, and
a production bug went through it unnoticed.

| Area | Status | Evidence |
|---|---|---|
| Lint / format / types | 🟢 Clean after a one-line fix | `make lint`, `make format-check`, `make type` |
| Tests | 🟢 1,394 pass, 100 % line, 99.57 % branch | `pytest --cov-branch` |
| Fresh-clone reproducibility | 🔴 Was broken (now fixed) | Unpinned `hassil` resolved 3.13.1 against HA 2026.2.3, so 7 test modules failed to import |
| Current-HA compatibility | 🔴 Not tested | Production is HA **2026.12.2** on Python 3.14; the suite pins HA 2026.2.3 / Python 3.13 |
| Production health | 🔴 Router broken | See §3 |
| Test design | 🟠 Mostly indirect | ~30 modules have no test file of their own; see §4 |
| Merge gate | 🔴 None | The `main` ruleset needs a PR but no status checks |
| Release process | 🔴 None | No releases, no tags, no release workflow; `hacs.json` names a zip that is never built |
| Agent instructions | 🟠 Stale, split across 3 places, one never loaded | See §6 |
| HA Quality Scale | 🟠 Bronze minus 8 rules (17 done, 5 exempt, 32 todo of 54) | See [quality_scale.yaml](../../custom_components/neuralbridge/quality_scale.yaml) |

---

## 2. Toolchain and gates as found

### Commit (pre-commit)
- Hooks: black, ruff `--fix`, trailing-whitespace, end-of-file, check-yaml, check-json.
- **No mypy, no tests, no secret scan** at commit time.
- `black` hook pinned to `language_version: python3.12`, which contradicts the project's
  Python rule. The installed `.git/hooks/pre-commit` also runs from a Python 3.12 install.
- Hook versions (`ruff v0.15.1`, `black 26.1.0`) differ from what CI installs, because CI
  installs whatever is latest.

### Pre-push
- **None.**

### PR to `main`
- `CI` (lint + test) runs on push to `dev` and on PRs to `main`. `Validate` (HACS + hassfest)
  runs only on `main`.
- Ruleset "Protect Main": blocks deletion and force-push, needs a PR with **0 approvals and no
  required status checks**. A red CI cannot block a merge.
- Actions are pinned to tags (`@v4`) or branches (`@main`, `@master`), not commit SHAs.
- Codecov upload is `continue-on-error` and has no token, so it adds nothing.
- No CodeQL, no dependency audit, no secret scan, no workflow lint (actionlint/zizmor), and no
  Dependabot.

### Release
- **No release has ever been made.** `gh release list` is empty and there are no tags.
- No release workflow. `hacs.json` sets `"filename": "neuralbridge.zip"` without
  `zip_release`. HACS ignores `filename` unless `zip_release` is true, and nothing builds that
  zip anyway.
- `manifest.json` `version` is `0.1.0` and nothing enforces that it matches a tag.

### Reproducibility
- `requirements_test.txt` used open ranges (`hassil>=3.0.0`, `ruff>=0.1.0` …). A fresh resolve
  on 2026-12-17 gave a `hassil` that HA 2026.2.3 cannot import, and a Ruff that adds rule
  `PLR0917`. **Fixed in this review:** every package is now pinned, and `RouterDecision` takes
  its optional fields as keyword-only arguments. `make check` passes from a fresh venv.
- No lock file (`uv.lock`); see programme Phase 0.

---

## 3. Production evidence (HA 2026.12.2, read-only SSH)

```
ERROR [custom_components.neuralbridge.router_backends.integrated_router_backend]
  Error calling routing agent conversation.ollama_conversation:
  string value is None at 'conversation_id'
WARNING [custom_components.neuralbridge.router_engine]
  Router 'Routing agent' returned no response — applying fallback
```

- **Cause:** `IntegratedRouterBackend.call()` passes `"conversation_id": None` to
  `conversation.process`. Current HA validates the service schema and rejects `None`. The key
  should be left out.
- **Effect:** every request through an integrated router (the common HA Ollama integration
  set-up) silently falls back to the default decision. Routing never actually runs.
- **Why the tests missed it:** service calls are mocked, so HA's real service schema never sees
  the payload. This is the strongest argument for the integration-test tier in the programme.
- **Related risk:** `agent_backend.py` (×2) and `llm_agent_proxy.py` pass
  `user_input.conversation_id`, which can also be `None`.

---

## 4. Code and test design

| Finding | Evidence | Impact |
|---|---|---|
| The god-class split moved code but not ownership | 8 helper modules reach into `NeuralBridgeAgent` private state **121 times** across **33 attributes** (`self._agent._x`) | Helpers cannot be built or tested alone. Coverage comes through the entity. |
| Indirect coverage | ~30 modules have no `tests/unit/test_<module>.py`, including `router_engine`, `pipeline_executor`, `router_decision`, `router_utils`, `agent_retry_engine`, `confirmation_flows` and the providers | Correct today, but a test that fails points at the entity, not the faulty module |
| Monolithic tests | `test_conversation.py` is 8,108 lines and `test_config_flow.py` 3,574 | Slow to read, hard to hand to an agent |
| Oversized modules | `config_flow.py` 2,706 lines (59 steps); 21 modules over 300 lines | Breaks the single-focus rule. Agents run out of context. |
| Complexity headroom | At a complexity limit of 10 (the Pyronix standard): 6 × C901 and 2 × PLR0912 | Fine under the current limit of 15, but the limit is loose |
| Test isolation | On HA 2026.10 / Python 3.14, 2 tests open real sockets (`test_run_ollama_probes_aggregates_results`, `test_classify_with_router_appends_pref_hint`) | Hidden on the old harness. The current harness turns them into errors. |
| Test hygiene | 7 warnings: `@pytest.mark.asyncio` on sync tests, and one never-awaited `AsyncMock` | Noise that hides real warnings |
| Placeholder tests | `tests/integration/test_full_flow.py` is skipped ("pending implementation"); 5 HACS-manifest tests skip | The "integration" tier barely exists |
| Stray file | `tests/unit/test_conversation.py.bak` (git-ignored, local only) | Clutter |

### HA-specific code issues (feed the Quality Scale)
- Services are registered in `async_setup_entry` and removed when the last entry unloads. HA
  wants them in `async_setup` (`action-setup`).
- State is kept in `hass.data[DOMAIN][entry_id]`, not `entry.runtime_data`.
- 5 `aiohttp.ClientSession()` instances are created by hand (`ollama_client`, both Brave
  providers, 3 in `config_flow`). Platinum `inject-websession` needs
  `async_get_clientsession(hass)`.
- Long-running benchmark tasks use `hass.async_create_task`, which HA waits for during start-up.
  Use `entry.async_create_background_task`.
- Entities set `_attr_name` by hand: no `has_entity_name`, no `DeviceInfo`, no translation keys,
  no entity category. Per-agent statistics sensors are enabled by default.
- Two i18n systems run side by side. `languages/*.yaml` covers 5 languages and is used for
  config-flow labels and spoken responses. HA's `translations/` has **English only**. HA's Gold
  rules (entity, exception and icon translations) only count HA's mechanism.
- Service handlers never raise `ServiceValidationError`. For example, `run_benchmark` with an
  unknown `agent_id` silently does nothing.
- Missing: diagnostics, repair issues, reconfigure flow, reauth flow (Brave API key),
  `brand/` icons, `icons.json`.
- `manifest.json`: `codeowners` is `@pfrye` (the repo owner is `fregster`). `documentation` and
  `issue_tracker` URLs point at `pfrye/NeuralBridge`. No `integration_type`. `aiohttp` is listed
  even though HA core provides it.
- `detoxify` (about 200 MB with torch) is an undeclared optional dependency. It is fine to keep
  it optional, but it needs documenting as unsupported on HA OS.
- Router query logging (`router_engine.py:447`) logs user text, but only when the user picks
  the `debug_with_query` log level. That is acceptable if the option text warns about it; check the
  wording.

---

## 5. Repository and marketplace readiness

HA 2026.11 builds HACS into Home Assistant as the Marketplace. Default-list inclusion
([hacs.xyz/docs/publish/include](https://hacs.xyz/docs/publish/include/)) needs:

| Requirement | Status |
|---|---|
| Public GitHub repo, issues enabled, description | ✅ |
| Repository topics | ❌ none set |
| OSI licence detected by GitHub | ✅ GPL-3.0 |
| HACS action passes | ❓ only ever run on `main` |
| hassfest passes | ❓ only ever run on `main` |
| At least one **full GitHub Release** (not just a tag) | ❌ |
| `brand/icon.png` in the integration (HA 2026.3+ reads `custom_components/<domain>/brand/`) | ❌ |
| `manifest.json` has domain, documentation, issue_tracker, codeowners, name, version | ⚠️ present, but URLs and owner are wrong |
| `hacs.json` has `name` | ✅ (`filename` is misused; see §2) |
| README explains usage | ⚠️ thorough, but install links point at the wrong owner |

---

## 6. Agent instructions as found

- `CLAUDE.md` (root) and `.github/.copilot-instructions.md` (943 lines) overlap and disagree.
  The Copilot file has two items numbered "2." in the Ollama warning, and refers to
  `docs/IMPLEMENTATION_SUMMARY.md` and `docs/PROJECT_SETUP.md`, which do not exist.
- The Copilot file has a leading dot, so **GitHub Copilot never loads it**. It must be
  `.github/copilot-instructions.md`.
- Both say "Python 3.13 is the only supported runtime — no exceptions". That was true for HA
  2026.1 and is wrong now: HA dropped 3.13 in 2026.3, and production runs 3.14.
- `docs/DEVELOPMENT_GUIDE.md`, `docs/CODING_STANDARDS.md` and the Copilot file repeat the same
  standards three times, with drift between them.
- README development section: says "Python 3.11+", lists `const.py` (now a package), and uses
  bare `pytest` / `black`, which the project's own rules forbid.

**Resolved in this review:** see the programme's "Done in the review" list.

---

## 7. How to reproduce these numbers

```bash
make check                                                     # lint, format, types, tests
.venv/bin/python -m pytest --cov-branch --cov-fail-under=0 -q  # branch coverage
gh api repos/fregster/NeuralBridge/rulesets/12954260           # merge rules
# Current-HA leg (until Phase 0 adds it to CI):
uv venv --python 3.14 /tmp/nb314 && uv pip install --python /tmp/nb314/bin/python \
  pytest-homeassistant-custom-component better-profanity
# then install the versions in homeassistant/components/conversation/manifest.json "requirements"
/tmp/nb314/bin/python -m pytest -q
```
