# Contributing to NeuralBridge

Thank you for helping. This guide covers the essentials. The full rule set, written for humans
and AI agents alike, is [AGENTS.md](../AGENTS.md).

## Set up

```bash
git clone https://github.com/fregster/NeuralBridge.git
cd NeuralBridge
uv venv --python 3.13 .venv                       # or: python3.13 -m venv .venv
uv pip install --python .venv/bin/python -r requirements_test.txt
.venv/bin/python -m pre_commit install
make check                                        # must be green before you start
```

Use `make` targets (or `.venv/bin/python -m <tool>`), never the system `pytest`/`ruff`/`black`/
`mypy`. The pinned Home Assistant test harness only works inside the project venv.

## Make a change

1. **Find or open an issue.** Larger work is planned in
   [docs/planning/platinum-programme.md](../docs/planning/platinum-programme.md); quote the item
   ID (for example `P2.1`) if you pick one up.
2. **Branch from `main`**: `git checkout -b p2.1-runtime-data` (or `fix/<short-name>`).
3. **Write the test first.** Every branch and error path is tested; coverage must stay at 100 %.
   New modules get their own `tests/unit/test_<module>.py`.
4. **Implement**, keeping functions short (≤ 50 lines, complexity ≤ 15) and fully typed.
5. **Run `make check`.** It runs lint, format check, mypy `--strict` and the test suite with the
   coverage gate.
6. **Update docs**: README for user-visible behaviour, `quality_scale.yaml` if a rule's status
   changed, and the programme status column.
7. **Open a PR to `main`** and fill in the template.

## Commit messages

Conventional prefixes: `feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `ci:`, `chore:`,
`security:`. One concern per commit.

## Strings and translations

No user-facing text in Python. HA UI text goes in `strings.json` (and `translations/`). Runtime
labels and spoken responses go in `custom_components/neuralbridge/languages/en_gb.yaml` first
(British English), with the same key added to every other language file.

## Security and privacy

Never log API keys, tokens or conversation text. Treat every LLM and HTTP response as untrusted.
To report a vulnerability, see [SECURITY.md](SECURITY.md); please don't open a public issue.

## Releases

Maintainers only; see [docs/RELEASING.md](../docs/RELEASING.md).
