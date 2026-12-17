# Security policy

## Supported versions

Until 1.0, only the latest release receives security fixes.

## Reporting a vulnerability

Please **do not** open a public issue. Report it privately through GitHub:
**Security → Report a vulnerability** on this repository (private vulnerability reporting).

Include what you found, how to reproduce it, and the impact you expect. You should get a
reply within 7 days. We will agree a disclosure date with you once a fix is ready.

## Scope

NeuralBridge handles API keys (for example Brave Search) and conversation text, and passes text
to large language models. Especially relevant:

- Leaking secrets or conversation text through logs, diagnostics, events or sensor attributes.
- Prompt-injection paths that bypass guard rails or high-stakes confirmation for device control.
- Untrusted LLM or HTTP responses that crash the integration or block the event loop.
