# Releasing NeuralBridge

> **Status (2026-12-17):** no release has been made yet. The automated pipeline below is
> programme item **P1.3** and does not exist yet. Until it does, follow *Interim manual
> release* at the end.

## Versioning

- [SemVer](https://semver.org/). Before 1.0, a minor bump may break configuration; say so in
  the changelog.
- Pre-releases: `0.2.0b1`, `0.2.0rc1` in `manifest.json`, tagged `v0.2.0b1`. HACS offers
  pre-releases only to users who opt in to beta versions.
- **The single source of the version is `custom_components/neuralbridge/manifest.json`.** The
  tag must equal `v` + that version; the release workflow refuses a mismatch.

## Gates a release passes

| Stage | Gate |
|---|---|
| Commit | pre-commit (format, lint, mypy, secrets, whitespace) |
| Push | pre-push: fast unit tests (P0.5) |
| PR → `main` | Required checks: lint, types, tests (100 % coverage; Python matrix per D1), hassfest, HACS, gitleaks, actionlint/zizmor, asyncio debug tests (P0.3–P0.4) |
| Tag `v*` | The release workflow re-runs every gate on the tagged commit, checks tag = version, builds the zip, and publishes the GitHub Release (P1.3) |
| After release | Deploy smoke test on the dev HA host: no `neuralbridge` errors in `ha core logs` (P4.7) |

## Release steps (target process)

1. **Choose the version.** Check `main` is green and the programme items intended for this
   release are merged.
2. **Bump the HA pins if needed.** Moving the minimum HA means changing
   `pytest-homeassistant-custom-component` and the matching `hassil` /
   `home-assistant-intents` pins (versions from `homeassistant/package_constraints.txt`), plus
   `hacs.json` `homeassistant`.
3. **Release PR** (`chore: release vX.Y.Z`):
   - `manifest.json` `version`
   - `docs/CHANGELOG.md`: move *Unreleased* into a dated `X.Y.Z` section (P1.5)
   - README badges or version notes if they changed
4. **Merge**, then tag the merge commit and push the tag:
   ```bash
   git switch main && git pull
   git tag -a vX.Y.Z -m "NeuralBridge X.Y.Z"
   git push origin vX.Y.Z
   ```
5. **The workflow publishes** the GitHub Release with notes and `neuralbridge.zip`. HACS picks
   up the newest release, and its tag becomes the version users see.
6. **Smoke test** on the dev HA host: update through HACS (or deploy), restart, then:
   ```bash
   ha core logs --lines 5000 | grep -i neuralbridge
   ```
   Expect no ERROR lines. Ask a router question and a device command through Assist.
7. If it is broken: **yank, don't rewrite.** Mark the GitHub Release as a pre-release (or delete
   it) and ship a `X.Y.Z+1` fix. Never move or reuse a published tag.

## Marketplace (HACS default list), first time only

Requirements are checked by the `hacs/default` bot
([hacs.xyz/docs/publish/include](https://hacs.xyz/docs/publish/include/)): passing HACS and
hassfest actions, at least one full GitHub Release, `brand/icon.png` in the integration, a repo
description and topics, issues enabled, and an OSI licence. Then open a PR to
[hacs/default](https://github.com/hacs/default) adding `fregster/NeuralBridge` to the
`integration` file in alphabetical order (programme item P1.6).

## Interim manual release (until P1.3 lands)

1. On a clean checkout of the commit to release: `make check` must pass.
2. Run HACS and hassfest validation (the `Validate` workflow; trigger it with
   `workflow_dispatch` on that ref).
3. Set `manifest.json` `version`, commit, then tag `vX.Y.Z` and push the tag.
4. `gh release create vX.Y.Z --generate-notes` (add `--prerelease` for beta and rc versions). Do
   not attach a zip unless `hacs.json` sets `zip_release: true`.
5. Do step 6 (smoke test) above.
