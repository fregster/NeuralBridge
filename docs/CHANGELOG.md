# Changelog

All notable changes to NeuralBridge are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, a minor version may change the
configuration; such changes are listed under **Changed**). Release steps are in
[RELEASING.md](RELEASING.md).

## [Unreleased]

Work on `dev` since the last merge to `main`. No version has been released yet.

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

### Changed

- `const.py` became the `const/` package, one module per domain.
- The router, guard-rail and pipeline modules were split into focused sub-modules.
- Python 3.14 only and Home Assistant 2026.3 or newer (decision D1). The development
  environment is managed by `uv` with dependency groups and `uv.lock`; the Home Assistant
  test harness is pinned.
- Ruff format replaces Black (decision D2).

### Security

- The entity-context cache key uses SHA-256 instead of MD5.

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

[Unreleased]: https://github.com/fregster/NeuralBridge/compare/main...dev
