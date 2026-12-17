# Releasing NeuralBridge

> **Status (2026-12-17):** the pipeline below is in place; no release has been made yet.

## Branch model (decision D3)

```
feature branch ──PR──▶ dev ──PR (all required checks)──▶ main ──tag vX.Y.Z──▶ GitHub Release ──▶ HACS
```

- **Development happens on `dev`.** Work on a branch per programme item and open the PR
  against `dev`, or commit to `dev` directly for small changes. CI runs on every push to
  `dev` and on every PR.
- **`main` only moves through a PR from `dev`.** The PR must pass every required check
  (below) before it can merge.
- **Releases are tags on `main`.** A pushed `v*` tag runs `release.yml`, which publishes
  the GitHub Release that HACS installs.

## Versioning

- [SemVer](https://semver.org/). Before 1.0, a minor bump may break configuration; say so
  in the changelog.
- Pre-releases use PEP 440 suffixes: `0.2.0b1`, `0.2.0rc1` in `manifest.json`, tagged
  `v0.2.0b1`. The release workflow marks any version containing `a`, `b` or `rc` as a
  GitHub pre-release; HACS offers those only to users who opt in to beta versions.
- **The single source of the version is `custom_components/neuralbridge/manifest.json`.**
  The tag must equal `v` + that version; the release workflow refuses a mismatch. Keep
  `pyproject.toml` `version` in step.

## Gates

| Stage | What runs | Where |
|---|---|---|
| Commit | pre-commit: whitespace, EOF, line endings, TOML/YAML/JSON, large files, private keys, gitleaks, ruff check, ruff format, codespell, actionlint, zizmor, mypy, module size | `.pre-commit-config.yaml` |
| Push | pre-push: the whole test suite, fixed order, stop at first failure | `.pre-commit-config.yaml` |
| Push to `dev`, PR to `dev` or `main` | CI, every job below | `.github/workflows/ci.yml` |
| Tag `v*` | Tag/version and on-`main` checks, CI again on the tagged commit, then publish | `.github/workflows/release.yml` |
| After release | Smoke test on the dev HA host | manual, step 7 below |

Install the hooks once per clone with `uv run pre-commit install` (it installs both the
pre-commit and pre-push hooks). `make precommit` runs every commit-stage hook over every
file.

### Required status checks on `main`

These are the job names in `ci.yml`. Add each one to the `main` branch ruleset
(programme item P0.4); renaming a job means updating the ruleset in the same change.

| Check | What it proves |
|---|---|
| `lint` | ruff check, ruff format, mypy strict (`custom_components`, `tools`), codespell, `reuse lint`, module-size ratchet |
| `test` | Python 3.14 with the HA pinned in `uv.lock`; 100 % coverage overall and for `config_flow.py` |
| `test-min-ha` | The suite on the minimum supported HA (2026.3.x, decision D1) |
| `test-devmode` | The suite with `PYTHONDEVMODE=1` and `PYTHONASYNCIODEBUG=1` |
| `hassfest` | Home Assistant's manifest and integration validation |
| `hacs` | HACS repository validation |
| `secrets` | gitleaks over the full git history (`.gitleaks.toml`) |
| `workflows` | actionlint and zizmor over every workflow |

Other workflows report but do not gate merges: `codeql.yml` (code scanning),
`dependency-audit.yml` (OSV-Scanner over `uv.lock`), `nightly.yml` (Hypothesis nightly
profile, weekly mutation testing), and `compat.yml` (weekly run against the newest Home
Assistant, which opens an issue when it fails).

## Release steps

1. **Choose the version.** Check that `dev` is green and the programme items intended for
   this release are merged into it.
2. **Bump the HA pins if needed** (on `dev`). Moving the tested HA means changing
   `pytest-homeassistant-custom-component` and the matching `hassil` /
   `home-assistant-intents` / `gazetteer-matcher` pins in the `ha` group (versions from
   that HA's `homeassistant/components/conversation/manifest.json`), then `uv lock`.
   Moving the **minimum** HA means also updating the `test-min-ha` job's `env` in
   `ci.yml` (the harness release that pins the newest patch of the new minimum, and that
   HA's conversation requirements), `hacs.json` `homeassistant` and the docs.
3. **Release PR into `dev`** (`chore: release vX.Y.Z`):
   - `manifest.json` `version` (and `pyproject.toml` `version`)
   - `docs/CHANGELOG.md`: rename *Unreleased* to `[X.Y.Z] - YYYY-MM-DD`, start a new empty
     *Unreleased* section, and update the comparison links at the bottom
   - README badges or version notes if they changed
4. **PR `dev` → `main`.** Every required check must pass. Merge it (a merge commit, so
   `dev` and `main` keep a common history).
5. **Tag the merge commit on `main`** and push the tag:
   ```bash
   git switch main && git pull --ff-only
   git tag -a vX.Y.Z -m "NeuralBridge X.Y.Z"
   git push origin vX.Y.Z
   ```
6. **The workflow publishes.** `release.yml` checks the tag against `manifest.json` and
   that the commit is on `main`, runs every CI job again on the tagged commit, builds
   `neuralbridge.zip` from the contents of `custom_components/neuralbridge/`, and creates
   the GitHub Release with generated notes and the zip attached (a pre-release for
   `a`/`b`/`rc` versions). If a check fails, nothing is published: fix on `dev`, bump the
   version, and tag again. HACS picks up the newest release, and its tag becomes the
   version users see.
7. **Smoke test** on the dev HA host: update through HACS (or deploy), restart, then:
   ```bash
   ha core logs --lines 5000 | grep -i neuralbridge
   ```
   Expect no ERROR lines. Ask a router question and a device command through Assist.
8. If it is broken: **yank, don't rewrite.** Mark the GitHub Release as a pre-release (or
   delete it) and ship an `X.Y.Z+1` fix. Never move or reuse a published tag.

### Release notes

The workflow generates notes from the merged PRs. After it runs, edit the release and
put the changelog section for the version at the top:

```markdown
## Highlights
- One or two lines on what users will notice.

## Breaking changes
- Configuration or behaviour that changes on upgrade, with what to do (or "None").

## Changelog
<the docs/CHANGELOG.md section for this version>

## Requirements
- Home Assistant 2026.3 or newer.
```

## Marketplace (HACS default list), first time only

Requirements are checked by the `hacs/default` bot
([hacs.xyz/docs/publish/include](https://hacs.xyz/docs/publish/include/)): passing HACS
and hassfest actions, at least one full GitHub Release, `brand/icon.png` in the
integration, a repo description and topics, issues enabled, and an OSI licence. Then open
a PR to [hacs/default](https://github.com/hacs/default) adding `fregster/NeuralBridge` to
the `integration` file in alphabetical order (programme item P1.6).
