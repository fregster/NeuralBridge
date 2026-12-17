# Changelog

All notable changes to NeuralBridge are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, a minor version may change the
configuration; such changes are listed under **Changed**). Release steps are in
[RELEASING.md](RELEASING.md).

## [Unreleased]

Work on `dev` since the last merge to `main`.

## [0.2.0b1] - 2026-12-17

First public pre-release, offered through HACS to users who opt in to beta versions.

### Upgrade notes

- Requires Home Assistant 2026.3 or newer and Python 3.14.
- Every conversation now runs under a real Home Assistant conversation id. Callers that
  send no id get one back and can use it to continue the conversation.
- A Home Assistant conversation agent that replies with an error now counts as a failure,
  so NeuralBridge tries the next agent. This includes the local Home Assistant agent with
  `assist_mode` off.
- Per-agent sensors are diagnostic entities and disabled by default.
- A compound command with more than three parts runs the first three and says so.
- Benchmark scores can shift: answers with trailing punctuation now match exact probes,
  and numeric probes need a whole-number match.

### Added

- Priority-based routing: optional router agents classify each request (`RouterDecision`)
  before processing agents are tried in priority order, with failover.
- Router engine, pipeline executor and retry engine with per-agent circuit breakers.
- Response cache (LRU with TTL, SHA-256 keys), session memory and per-agent statistics
  sensors.
- Guard rails split into focused checkers: privacy and security patterns, toxicity,
  AI safety classification, and confirmation of high-stakes commands.
- Preference memory and analyser (adaptive learning) with confirmation flows.
- Agent benchmarking: capability probes, host classification, a profile store and a
  scheduler.
- Brave Search and Brave Answers providers for web-search agents.
- `services.yaml`, and an example Lovelace performance dashboard.
- Actions registered in `async_setup`, with translated validation errors.
- A NeuralBridge service device; entities with translated names, diagnostic categories
  and `PARALLEL_UPDATES`.
- Redacted config-entry diagnostics.
- Setup is retried when the persistent stores cannot be read.
- Brand images (icon and logo) shipped with the integration; manifest category
  `ai_voice`.

### Changed

- `const.py` became the `const/` package, one module per domain.
- The router, guard-rail and pipeline modules were split into focused sub-modules.
- Python 3.14 only and Home Assistant 2026.3 or newer (decision D1). The development
  environment is managed by `uv` with dependency groups and `uv.lock`; the Home Assistant
  test harness is pinned.
- Ruff format replaces Black (decision D2).
- Entry state lives in typed `entry.runtime_data`.
- HTTP clients use Home Assistant's shared aiohttp session.
- The circuit breaker has a real half-open state: after the cooldown one trial call is
  allowed, and a failure re-opens it at once. An outage and its recovery are each logged
  once.
- Benchmark work is tied to the config entry lifecycle.
- Licensing: `custom_components/` and `hacs.json` are Apache-2.0; the rest of the
  repository is GPL-3.0-or-later (decision D4).

### Fixed

- `conversation.process` was called with `conversation_id: None`, which current Home
  Assistant rejects, so routed requests failed.
- New conversations were not given an id, so follow-up turns lost session memory.
- An error reply from a Home Assistant conversation agent was spoken as the answer.
- High-stakes confirmation never fired against a real Home Assistant, because the
  targets were read from the wrong part of the intent response.
- The better-profanity scan blocked the event loop.
- The router reply parser raised on non-finite or wrong-type fields, and fenced replies
  containing U+0085 or U+2028 failed to parse.
- A fractional router complexity below 1 was treated as the block signal.
- The router capability block stated stale score maxima.
- The response cache raised on lone surrogates and could mix key spaces.
- A general query with only local Home Assistant agents produced an empty pipeline; they
  are now kept as a last resort.
- A bare announce trigger broadcast the trigger word.
- Benchmark probes failed on trailing punctuation and matched numbers inside other
  numbers.

### Security

- The entity-context cache key uses SHA-256 instead of MD5.
- Pending confirmations are keyed by conversation. Before, a missing id fell back to a
  shared `"default"` key, so one caller could confirm another's high-stakes action.
- Language codes could select YAML files outside `languages/` (path traversal).
- Prompt template values were re-expanded as `{ha_*}` tokens (template injection).
- User text is no longer written to the debug log by the deterministic pre-router.

### Development

- December 2026 quality review and the Marketplace/Platinum programme
  (`docs/planning/`); `AGENTS.md` is the single rule set for contributors and agents.
- Tests no longer open real sockets, carry stray asyncio marks or leave mocks
  un-awaited; warnings are errors.
- CI rewritten (P0.3): lint, tests (current and minimum Home Assistant, asyncio debug
  mode), hassfest, HACS, gitleaks over the full history, and workflow linting
  (actionlint, zizmor), all on every PR to `main` and `dev`.
- pre-commit runs the same checks locally, with a pre-push test stage (P0.5).
- Module-size gate with a baseline ratchet for files already over budget (P0.8).
- Tag-driven release workflow that publishes a GitHub Release with `neuralbridge.zip`
  (P1.3).
- CodeQL, OSV-Scanner over `uv.lock`, and Dependabot (P0.7); nightly Hypothesis and
  weekly mutation testing; a weekly run against the newest Home Assistant.
- A real-Home-Assistant integration test tier, dedicated and property-based tests for
  every module, and 100 % line and branch coverage enforced.

[Unreleased]: https://github.com/fregster/NeuralBridge/compare/v0.2.0b1...dev
[0.2.0b1]: https://github.com/fregster/NeuralBridge/releases/tag/v0.2.0b1
