# Licensing

NeuralBridge uses two licences. Which one applies depends on where a file lives.

| Path | Licence | Full text |
|---|---|---|
| `custom_components/**` (the Home Assistant integration: Python code, `manifest.json`, `strings.json`, translations, language files, prompts, brand images) | **Apache-2.0** | [LICENSES/Apache-2.0.txt](../LICENSES/Apache-2.0.txt) |
| `hacs.json` | **Apache-2.0** | [LICENSES/Apache-2.0.txt](../LICENSES/Apache-2.0.txt) |
| Everything else: tests, tools, documentation, CI, configuration, `uv.lock` | **GPL-3.0-or-later** | [LICENSES/GPL-3.0-or-later.txt](../LICENSES/GPL-3.0-or-later.txt) |

Copyright 2026 Paul Fryer.

## Why two licences

- **The integration is Apache-2.0** because that is the licence of Home Assistant core. Code
  under Apache-2.0 can move into core later without being relicensed. It is also the code that
  HACS installs on your Home Assistant, so you get the licence Home Assistant itself uses.
- **The rest stays GPL-3.0-or-later**, the licence the project started with. The test suite,
  tooling and documentation are not installed on anyone's Home Assistant and gain nothing from
  a change.

The root [LICENSE](../LICENSE) file holds the GPL-3.0 text. It stays so that GitHub (and the
HACS checks, which ask GitHub) see an OSI-approved licence for the repository. It does not
override the table above.

## How this is recorded

The repository follows the [REUSE](https://reuse.software) specification. [REUSE.toml](../REUSE.toml)
maps every path to its licence and copyright, so files do not need their own licence headers.
Check it with:

```bash
uvx reuse lint
```

If a file carries its own `SPDX-License-Identifier` header, that header wins over
`REUSE.toml` for that file.

## Contributing

By sending a contribution you agree to license it under the licence of the directory it
changes: **Apache-2.0** for `custom_components/` and `hacs.json`, **GPL-3.0-or-later** for
everything else. A pull request that touches both is licensed per file in the same way.

Only add code you wrote yourself or code whose licence allows it. Third-party code copied into
`custom_components/` must be Apache-2.0 compatible (for example MIT, BSD or Apache-2.0, not GPL),
and must keep its own copyright and licence notice in an SPDX header.
