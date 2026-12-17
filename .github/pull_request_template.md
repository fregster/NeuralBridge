## What and why

<!-- One concern per PR. Link the issue, or the programme item ID (e.g. P2.1). -->

## How it was tested

<!-- New or changed tests. For HA-facing changes, the integration test that uses the real
     conversation component. Any manual check on a dev HA instance. -->

## Checklist

- [ ] `make check` passes locally (lint, format, mypy --strict, tests at 100 % coverage)
- [ ] Tests written first; every new branch and error path covered
- [ ] No secrets or conversation text logged; untrusted input validated
- [ ] User-facing strings in `strings.json` / `languages/*.yaml`, not in Python
- [ ] README / docs updated for user-visible changes
- [ ] `quality_scale.yaml` and `docs/planning/platinum-programme.md` updated if affected
