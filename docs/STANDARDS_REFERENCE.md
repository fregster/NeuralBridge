# NeuralBridge standards reference (long form)

> **This is reference material.** [AGENTS.md](../AGENTS.md) is the authoritative rule set and wins
> wherever this document disagrees. This file was `.github/.copilot-instructions.md` until
> 2026-12-17; Copilot never loaded it because of the leading dot. Merging it with
> `DEVELOPMENT_GUIDE.md` and `CODING_STANDARDS.md` is programme item P6.5.

## Project Vision

NeuralBridge is a flexible conversation agent that routes requests through multiple AI agents based on priority:
- **Router agents:** Identified by `is_router=True` (any agent type). Setting `priority = 0` automatically enables this flag (legacy shortcut). Run before all processing agents to classify requests into a `RouterDecision`.
- **Priority 1-100:** Processing agents tried in order (lower = higher priority)
- **Automatic Failover:** If one agent fails, try the next

## Architecture

### Agent Types

> **CRITICAL — "Ollama" naming disambiguation (read before writing Ollama-related code):**
>
> The word "Ollama" is used in two completely separate contexts in this project.
>
> 1. **The HA Ollama integration** — configured under Settings → Devices & Services → Ollama
>    inside Home Assistant.  This registers a **native HA conversation entity**.  NeuralBridge
>    routes to it via HA's conversation service; it is an **`AGENT_TYPE_INTEGRATED`** agent —
>    the user selects the entity in the config UI.  **This is how ~99% of HA users who run
>    Ollama will have it configured.**
>
> 2. **`AGENT_TYPE_OLLAMA`** (`"ollama"`) — a direct HTTP connection to an Ollama server that
>    **completely bypasses Home Assistant**.  NeuralBridge makes raw REST calls, injects its
>    own system prompt, and manages the connection itself.  This is a **niche, low-usage
>    path** for advanced setups where Ollama has deliberately NOT been configured as a HA
>    integration.
>
> **When a user says "Ollama agent", assume they mean the HA Ollama integration
> (`AGENT_TYPE_INTEGRATED`) unless they explicitly say "direct Ollama" or "NeuralBridge direct
> connection".  Do NOT default to developing or suggesting `AGENT_TYPE_OLLAMA` code paths
> when `AGENT_TYPE_INTEGRATED` is the correct answer.**

There are four agent types.  The distinction between transport mechanisms is critical:

| Type constant | Config value | Transport | Description |
|---|---|---|---|
| `AGENT_TYPE_LOCAL_HA` | `"home_assistant"` | HA conversation service | Routes **specifically** to `conversation.home_assistant` (the built-in HA intent processor) via HA's conversation service. This is the **device control** path: handles "turn the lights off"-style commands and returns `action_done`. Has `assist_mode` toggle to control whether non-device responses fall through. **Does NOT let you select a different entity — always uses the built-in HA intent processor.** |
| `AGENT_TYPE_INTEGRATED` | `"existing_integration"` | HA conversation service | Routes to any **user-selected** HA conversation entity — the HA Ollama integration, Gemini, OpenAI Conversation, or any other HA-registered LLM. Same transport as `LOCAL_HA` but entity_id is user-configurable. No `assist_mode` filter (any non-empty response accepted). Receives verbosity hints. **Use this for Gemini, the HA Ollama integration, ChatGPT, etc.** |
| `AGENT_TYPE_OLLAMA` | `"ollama"` | **Direct HTTP** to Ollama (bypasses HA) | Direct REST API connection to an Ollama server — **NOT the HA Ollama integration**. NeuralBridge owns the HTTP call, injects its own system prompt, and controls model parameters independently of HA. **NICHE / LOW-USAGE PATH — most deployments should use LOCAL_HA or EXISTING instead.** |
| `AGENT_TYPE_WEB_SEARCH` | `"web_search"` | **Direct HTTP** to search API | Direct API query to an external search or AI service (e.g. Brave Search, Brave AI). Zero HA involvement — raw HTTP calls made by NeuralBridge's `WebSearchClient`. |

**Key rule:** `local_ha=true` in a `RouterDecision` promotes `AGENT_TYPE_LOCAL_HA` agents.  A query classified `web_search=true` promotes `AGENT_TYPE_WEB_SEARCH` agents.  `AGENT_TYPE_OLLAMA` and `AGENT_TYPE_INTEGRATED` sit in between and handle general-knowledge questions.

### The `assist_mode` Flag (LOCAL_HA only)

The `assist_mode` boolean on an `AGENT_TYPE_LOCAL_HA` agent controls whether the built-in
HA intent processor is used **exclusively for device control** or also for general Q&A.

| `assist_mode` | Behaviour |
|---|---|
| `True` (default for LOCAL_HA) | Only accepts responses where HA successfully executed a home-control intent (`response_type == "action_done"`). Any response that is not a device action falls through to the next lower-priority agent — enabling "device commands go to HA; everything else goes to an LLM" routing. |
| `False` | Accepts any non-empty response from the HA conversation service — appropriate when you want `conversation.home_assistant` to also answer general questions. |

**Critical distinctions:**
- **`AGENT_TYPE_LOCAL_HA`** always targets `conversation.home_assistant` (the built-in HA intent processor). It is the device-control path. Do NOT place Gemini, the HA Ollama integration, or ChatGPT here — use `AGENT_TYPE_INTEGRATED` for those.
- **`AGENT_TYPE_INTEGRATED`** is what you configure for Gemini, the HA Ollama integration, OpenAI Conversation, etc. It accepts any HA conversation entity and has no `assist_mode` filter.
- **`AGENT_TYPE_OLLAMA`** is a *direct HTTP* Ollama connection — it is **NOT** the HA Ollama integration. **Never confuse the two.**
- **`AGENT_TYPE_WEB_SEARCH`** is a *direct* API call to Brave Search / Brave AI — Zero HA involvement.

### Routing Logic
```python
1. Load configured agents from config entry
2. Sort by priority (0 = highest)
3. If is_router agents exist (is_router=True or priority==0), run router classification
4. Try processing agents (priority 1+) in order
5. Return first successful response
6. Fallback if all fail
```

## Project Structure

### Directory Layout

The project follows a **strict directory structure**. Do NOT create new root-level directories without explicit user approval.

**Approved Root Structure:**
```
NeuralBridge/
├── .github/              # GitHub Actions, workflows, Copilot instructions
├── custom_components/    # Home Assistant integration code (main source)
│   └── neuralbridge/     # Integration package
│       ├── const/        # Constants package (one module per domain — see below)
│       └── languages/    # Language/translation YAML files (en_gb = default)
├── tests/                # Test suite (unit + integration)
│   ├── unit/             # Unit tests
│   ├── integration/      # Integration tests
│   └── fixtures/         # Test fixtures and sample data
├── docs/                 # ALL documentation (no docs at root)
│   ├── CODING_STANDARDS.md       # Coding standards quick reference
│   ├── DEVELOPMENT_GUIDE.md      # Comprehensive development guide
│   ├── CONFIGURATION_EXAMPLES.md # Configuration examples
│   ├── STRUCTURE.md              # Directory structure reference
│   ├── api/              # API documentation
│   ├── architecture/     # Architecture diagrams and design docs
│   ├── user-guide/       # User-facing documentation (incl. quick-start.md)
│   └── planning/         # Design docs, requirements, milestones
├── config/               # Configuration examples
│   └── examples/         # Sample configurations
├── .gitignore            # Git ignore rules
├── .gitattributes        # Git attributes (if needed)
├── AGENTS.md             # Agent rules, single source of truth (MUST stay at root)
├── CLAUDE.md             # Imports AGENTS.md (MUST stay at root)
├── README.md             # Main project README (MUST stay at root)
├── LICENSE               # Project license
├── pyproject.toml        # Python project configuration
├── pytest.ini            # Pytest configuration
├── requirements_test.txt # Test dependencies
└── hacs.json             # HACS integration metadata
```

**Rules:**
1. **NEVER** create new root-level directories (e.g., `planning/`, `scripts/`, `tools/`) without asking
2. **NEVER** create new root-level `.md` files — `README.md`, `AGENTS.md` and `CLAUDE.md` are the ONLY markdown files permitted at the root
3. **ALWAYS** place documentation in `docs/` with appropriate subdirectories
4. **ALWAYS** place tests in `tests/unit/` or `tests/integration/`
5. **ALWAYS** place configuration examples in `config/examples/`
6. **ALWAYS** place source code in `custom_components/neuralbridge/`
7. **NEVER** add new constants to `const/__init__.py` directly — always add them to the appropriate domain module in `const/` (see **Constants Package** below)
8. If you need a new category, **ASK FIRST** before creating folders

### Constants Package

> **CRITICAL — No god-file constants.**
> The old monolithic `const.py` has been replaced by `custom_components/neuralbridge/const/` — a package of focused domain modules.  **Never add constants directly to `const/__init__.py`** — that file only re-exports everything.

#### Domain → file mapping

| Domain | File | What belongs here |
|---|---|---|
| Core identity, agent types, hass.data, priorities, messages | `const/core.py` | `DOMAIN`, `AGENT_TYPE_*`, `STORAGE_*`, `PRIORITY_*`, `DATA_*`, `SIGNAL_STATS_*`, `SERVICE_CLEAR_CONVERSATION`, `MSG_*`, `FALLBACK_*` |
| Per-agent config | `const/agent.py` | `CONF_AGENT_*`, `CONF_SYSTEM_PROMPT`, `CONF_DEFAULT_PROMPT`, `CONF_IS_ROUTER`, `CONF_MAX_RETRIES`, `CANNOT_ANSWER_*`, circuit breaker defaults |
| Guard rails | `const/guard_rail.py` | `CONF_GUARD_RAIL_*`, `GUARD_RAIL_ACTION_*`, `GUARD_RAIL_CATEGORY_*`, `EVENT_GUARD_RAIL_*` |
| Router / classification | `const/router.py` | `ROUTER_CLASSIFICATION_PROMPT`, `ROUTER_RESPONSE_KEY_*`, `CONF_ROUTER_*`, `ROUTING_STRATEGY_*`, `VALID_ROUTER_*` |
| Web search | `const/web_search.py` | `SEARCH_PROVIDER_*`, `CONF_SEARCH_*`, `DEFAULT_SEARCH_*` |
| Benchmark profiling (F14) | `const/benchmark.py` | `BENCHMARK_*`, `CONF_BENCHMARK_*`, `EVENT_BENCHMARK_*`, `DATA_BENCHMARKER` |
| Preference learning (F15) | `const/preference.py` | `CONF_PREFERENCE_*`, `CONF_ADAPTIVE_LEARNING_*`, `PREFERENCE_*`, `DATA_PREFERENCE_*`, `SERVICE_CLEAR_PREFERENCES`, `EVENT_PREFERENCE_*`, `SIGNAL_PREFERENCES_*` |
| Feature toggles (F2/4/6/9/10/11) | `const/features.py` | `CONF_ANNOUNCE_*`, `CONF_HIGH_STAKES_*`, `CONF_RESPONSE_CACHE_*`, `CONF_RESPONSE_VERBOSITY`, `VERBOSITY_*`, `CONF_FORCE_RESPONSE_*`, `CONF_SPLIT_COMPOUND_*`, `COMPOUND_*`, `CONF_ENABLE_HOME_CONTROL`, events for announce/high-stakes |

#### Adding a new constant — checklist

1. Identify the correct domain file from the table above.
2. Add the constant to that file (with a `Final` type annotation).
3. Add the name to the explicit import list and `__all__` in `const/__init__.py`.
4. Run `make check` to confirm no import or type errors.

#### Adding a brand-new domain

If a new feature introduces constants that do not cleanly fit any existing domain:
1. Create `const/<new_domain>.py` following the style of existing modules.
2. Import and re-export everything in `const/__init__.py`.
3. Update this table.

**Documentation Organization:**
- Architecture docs → `docs/architecture/`
- API reference → `docs/api/`
- User guides → `docs/user-guide/`
- Quick start guide → `docs/user-guide/quick-start.md`
- Planning/design → `docs/planning/` (requirements, milestones, design decisions)
- Development guides → `docs/` (e.g., `docs/DEVELOPMENT_GUIDE.md`, `docs/CODING_STANDARDS.md`)

## Technical Requirements

### Python Standards

> **Versions:** see the *Quick start* section of [AGENTS.md](../AGENTS.md). In short, the test
> venv is Python 3.13 with HA 2026.2.3, production runs HA 2026.12 on Python 3.14, and the
> minimum version is open decision D1. The old rule "Python 3.13 is the only supported
> runtime" stopped being true when HA dropped 3.13 in 2026.3.

- **Async First:** All I/O must be async (network, file, HA services)
- **Type Hints:** Full PEP 484 type hints on all functions (required, not optional)
- **Type Checking:** Code must pass `mypy --strict`

### Home Assistant Integration
- **Framework:** Home Assistant `conversation` component
- **Base Class:** `homeassistant.components.conversation.ConversationEntity`
- **Async Services:** Use `hass.services.async_call()` for HA services
- **Config Entry:** Store agent configuration in ConfigEntry.data
- **Entity Platform:** Use proper entity platform setup/teardown

### Testing Requirements (CRITICAL)

**Target: 100% Unit Test Coverage**

#### Toolchain (CRITICAL — always use `make`, never system tools)

> **NEVER** run `python3`, `pytest`, `black`, `ruff`, or `mypy` directly from the system PATH.
> The system may have Python 3.12 on `$PATH` which has an incompatible `homeassistant` version.
> **ALWAYS** use `make` targets, which internally use `.venv/bin/python -m <tool>` (Python 3.13).

```bash
# ✅ CORRECT — always use make
make check        # full pre-commit suite: lint → format-check → type → test
make lint         # ruff only
make format       # black + ruff --fix
make type         # mypy strict
make test         # pytest with 100% coverage gate

# ✅ Also acceptable when make targets are unavailable
.venv/bin/python -m pytest ...
.venv/bin/python -m ruff check ...
.venv/bin/python -m black ...
.venv/bin/python -m mypy ...

# ❌ FORBIDDEN — may silently use Python 3.12 and corrupt test results
pytest            # system pytest (Python 3.12)
python3 -m pytest # system python3 may not have homeassistant installed
ruff check        # system ruff (wrong target-version)
black .           # system black (wrong target-version)
```

### Lint-First Test Workflow (MANDATORY)

**Run ruff BEFORE running or committing tests.** This prevents lint failures from blocking CI after tests pass locally.

```bash
# Step 1 — Lint (must be clean before proceeding)
make lint

# Step 2 — Run tests only after lint is clean
make test

# Or run the full suite in one go (preferred)
make check
```

**Never commit a test file that fails `ruff check`.** Common ruff violations in test files to prevent:

| Rule | Description | Fix |
|------|-------------|-----|
| `PLC0415` | `import` inside a function/test body | Move to top-level imports |
| `ERA001` | Commented-out code (e.g. `# r"\bpattern\b"`) | Remove or replace with a plain comment |
| `RUF002/003` | Ambiguous Unicode in docstring/comment (e.g. `–` EN DASH) | Replace with `-` HYPHEN-MINUS |
| `PLR2004` | Magic value in comparison (e.g. `== 200`, `>= 0.9`) | Define a named constant |
| `ARG002` | Unused method argument | Prefix with `_` (e.g. `_user_input`) |
| `PLR0911` | Too many return statements (> 6) | Extract helper function |
| `SIM117` | Nested `with` statements | Combine with `with (ctx1, ctx2):` |
| `PLW0108` | Unnecessary lambda (e.g. `lambda e: list.append(e)`) | Use `list.append` directly |
| `RUF012` | Mutable class attribute without `ClassVar` | Annotate with `ClassVar[...]` |
| `TC001/TC002` | Runtime import only needed as a type hint | Move to `if TYPE_CHECKING:` block |
| `F401` | Imported but unused | Remove the import |

Every function, method, and code path MUST have tests:

1. **Unit Tests** (`tests/unit/`)
   - Test each function/method in isolation
   - Mock all external dependencies (HA, aiohttp, etc.)
   - Test success paths AND all error paths
   - Test edge cases and boundary conditions
   - Use `pytest-asyncio` for async code
   - Use `pytest-homeassistant-custom-component` fixtures

2. **Integration Tests** (`tests/integration/`)
   - Test end-to-end flows with real HA components
   - Test agent routing logic with multiple agents
   - Test config flow UI interactions
   - Test actual conversation processing

3. **Test Structure**
   ```python
   # Good test example
   async def test_function_name_success_case(hass, mock_config_entry):
       """Test function with successful input."""
       # Arrange: Set up test data
       # Act: Call the function
       # Assert: Verify expected results


   async def test_function_name_error_case(hass, mock_config_entry):
       """Test function handles errors correctly."""
       # Test error handling


   async def test_function_name_edge_case(hass, mock_config_entry):
       """Test function with edge case input."""
       # Test boundary conditions
   ```

4. **Coverage Requirements**
   - Minimum: 100% (no exceptions)
   - Report: HTML + terminal output
   - CI/CD: Fail build if coverage drops below 100%
   - Use `pytest-cov` with `--cov-fail-under=100`

5. **What to Test**
   - ✅ All success paths
   - ✅ All error/exception paths
   - ✅ All timeout scenarios
   - ✅ All validation logic
   - ✅ All conditional branches (if/else/elif)
   - ✅ All loop iterations (empty, single, multiple)
   - ✅ All edge cases (None, empty strings, invalid data)
   - ✅ All async operations
   - ✅ All cleanup/teardown logic

## Terminal Command Guidelines

The VS Code Copilot terminal tool has specific failure modes that must be avoided
to prevent the shell entering stuck/dquote states mid-session.

### What Fails (NEVER use these patterns)

| Pattern | Why it fails |
|---------|-------------|
| `git commit -m "..."` with embedded newlines | Shell tokenises the multi-line string incorrectly, drops into `dquote>` prompt |
| `heredoc` (`<< 'EOF' ... EOF`) | Tool escaping corrupts content; shell often enters stuck `heredoc>` state |
| `python3 -c "..."` with multi-line triple-quoted strings | Same dquote corruption as above |
| `printf '...'` with single-quotes inside the string | Single-quote terminates the outer quotes, breaking the command |
| Chaining `&&` after any of the above | Corruption propagates to subsequent commands in the same call |

### What Works (ALWAYS use these patterns)

**Multi-line text to a file** — write a Python script and run it:

```python
# /tmp/write_file.py  (create with create_file tool, then run)
with open("/tmp/target.txt", "w") as f:
    f.write("line one\n")
    f.write("line two\n")
```

```bash
python3 /tmp/write_file.py
```

**Git commit with a long/multi-line message** — write the message to a file first:

```bash
# write message with a python script, then:
git commit -F /tmp/commit_msg.txt
```

**Short single-line git commit** — only safe when the message fits on one line with no special characters:

```bash
git commit -m "fix: short one-line message"
```

**One-liner Python** — only safe for truly trivial, single-expression commands:

```bash
python3 -c "print('hello')"   # fine
```

### Temp File Hygiene

- Clean up all `/tmp/` files created during a task before finishing.
- After a `pre-commit` hook auto-fixes files, always `git add <fixed-file>` and retry.
- If a commit fails due to pre-commit hooks, the staged index is preserved — just fix and retry.

## Code Quality Standards (SonarQube Compliance)

### Security (CRITICAL - Security > Performance)

**OWASP Top 10 Compliance:**
1. **Injection Prevention**
   - Never concatenate user input into commands/queries
   - Use parameterized queries/templates
   - Validate and sanitize all external input
   - Escape output appropriately

2. **Authentication & Authorization**
   - Respect HA's authentication system
   - Never bypass HA security checks
   - Validate entity IDs exist before using
   - Check permissions before operations

3. **Sensitive Data Protection**
   - Never log API keys, tokens, or secrets
   - Use HA's credential storage (not plain text)
   - Sanitize logs of PII/sensitive data
   - Don't expose internal details in errors

4. **Security Misconfiguration**
   - No debug code in production
   - No hardcoded credentials
   - Secure defaults (opt-in, not opt-out)
   - Fail securely (closed by default)

5. **Input Validation**
   - Validate ALL user input (UI, API, config)
   - Check types, ranges, formats
   - Reject invalid input (don't try to fix it)
   - Use schema validation (voluptuous)

**Defensive Coding:**
```python
# Good: Defensive validation
def process_url(url: str) -> str:
    """Process URL safely."""
    if not url:
        raise ValueError("URL cannot be empty")
    if not url.startswith(("http://", "https://")):
        raise ValueError("URL must be http or https")
    # Additional validation...
    return url.strip()


# Bad: Assumes input is valid
def process_url(url: str) -> str:
    """Process URL."""
    return url.strip()  # No validation!
```

**Security Checklist:**
- [ ] No SQL injection vulnerabilities
- [ ] No command injection vulnerabilities
- [ ] No XSS vulnerabilities
- [ ] No path traversal vulnerabilities
- [ ] No hardcoded secrets
- [ ] No logging of sensitive data
- [ ] Input validation on all external data
- [ ] Proper error messages (no stack traces to users)
- [ ] Rate limiting where applicable
- [ ] Secure defaults (privacy-first)

### Privacy First (DEFAULT)

**Privacy > Convenience > Performance**

1. **Data Minimization**
   - Only send to cloud what's absolutely necessary
   - Prefer local processing
   - Don't collect unnecessary data

2. **User Control**
   - Clear indication of what goes to cloud
   - Easy to opt-out of cloud features
   - Transparent about data usage

3. **Local-First Design**
   - Try local agents before cloud
   - Cache locally when possible
   - Fail closed (block if unsure about privacy)

### Complexity Limits

**Cognitive Complexity (SonarQube):**
- **Functions:** Max complexity 15 (target 10)
- **Methods:** Max complexity 10 (target 7)
- **File:** Max complexity 50

**Cyclomatic Complexity:**
- **Functions:** Max 10 paths
- **Avoid:** Deep nesting (max 4 levels)

```python
# Good: Low complexity
async def try_agent(agent_config: dict, input: ConversationInput) -> Result | None:
    """Try single agent (simple, focused)."""
    agent_type = agent_config.get("type")

    if agent_type == AGENT_TYPE_OLLAMA:
        return await self._process_ollama(agent_config, input)
    if agent_type == AGENT_TYPE_INTEGRATED:
        return await self._process_existing(agent_config, input)

    _LOGGER.error("Unknown agent type: %s", agent_type)
    return None

# Bad: High complexity (nested ifs, try/except, loops)
async def try_agent_complex(...):
    """Don't do this - too complex!"""
    try:
        if condition1:
            for item in items:
                if condition2:
                    try:
                        if condition3:
                            # Too deep!
```

**Reduce Complexity:**
- Extract helper functions
- Use early returns
- Avoid else after return
- Use guard clauses
- Prefer flat over nested

### Function/Method Length

**Line Limits:**
- **Functions:** Max 50 lines (target 20-30)
- **Methods:** Max 40 lines (target 15-25)
- **Rationale:** Easier to test, read, maintain

**If function is too long:**
1. Extract logical sections to helper functions
2. Use composition over single large function
3. Each function should do ONE thing

```python
# Good: Short, focused functions
async def async_process(self, user_input: ConversationInput) -> ConversationResult:
    """Process input through agents."""
    agents = self._get_sorted_agents()

    if not agents:
        return self._create_error_result(NO_AGENTS_RESPONSE)

    if routers := self._get_router_agents(agents):
        if not await self._check_routers(user_input, routers):
            return self._create_blocked_result()

    return await self._try_processing_agents(agents, user_input)


# Bad: One giant function doing everything (100+ lines)
```

### Line Length

**Character Limits:**
- **Target:** 100 characters per line (soft limit)
- **Maximum:** 115 characters per line (hard limit)
- **Rationale:** Readability, side-by-side diffs, code reviews

**Black Configuration:**
```toml
[tool.black]
line-length = 100  # Soft target
```

**Breaking Long Lines:**
```python
# Good: Readable line breaks
result = await self.hass.services.async_call(
    CONVERSATION_DOMAIN,
    "process",
    {
        "text": user_input.text,
        "agent_id": entity_id,
        "conversation_id": user_input.conversation_id,
    },
    blocking=True,
    return_response=True,
)

# Good: Break long strings
error_message = (
    "Failed to connect to Ollama at {url}. Please check the URL and ensure Ollama is running."
)

# Bad: Too long
result = await self.hass.services.async_call(
    CONVERSATION_DOMAIN,
    "process",
    {"text": user_input.text, "agent_id": entity_id, "conversation_id": user_input.conversation_id},
    blocking=True,
    return_response=True,
)
```

## Code Style & Formatting

### Python Style (PEP 8 + Home Assistant)

**Formatting Tools:**
- **Black:** Auto-formatting (line-length=100)
- **Ruff:** Linting (replaces flake8, isort, pylint)
- **Mypy:** Type checking (strict mode)

**Configuration:**
```toml
[tool.ruff]
line-length = 100
target-version = "py313"

[tool.ruff.lint]
select = [
    "E",    # pycodestyle errors
    "W",    # pycodestyle warnings
    "F",    # pyflakes
    "I",    # isort
    "C",    # complexity
    "B",    # bugbear
    "S",    # security (bandit)
    "T20",  # print statements
    "SIM",  # simplify
]

[tool.mypy]
strict = true
```

**Naming Conventions:**
- Classes: `PascalCase` (e.g., `NeuralBridgeAgent`)
- Functions/Methods: `snake_case` (e.g., `async_process`)
- Constants: `UPPER_SNAKE_CASE` (e.g., `DOMAIN`, `DEFAULT_TIMEOUT`)
- Private: `_leading_underscore` (e.g., `_process_ollama`)
- Type vars: `PascalCase` with `T` suffix (e.g., `ConfigT`)

**Import Order (ruff isort):**
```python
# Standard library
from __future__ import annotations
import asyncio
import logging

# Third-party
import aiohttp
import voluptuous as vol

# Home Assistant
from homeassistant.core import HomeAssistant
from homeassistant.helpers import config_validation as cv

# Local
from .const import DOMAIN
from .ollama_client import OllamaClient
```

### Documentation

**Docstrings (Required):**
```python
def function_name(param1: str, param2: int) -> bool:
    """Short one-line summary.

    Longer description if needed. Explain what the function does,
    not how it does it. Focus on the "why" and "what".

    Args:
        param1: Description of param1.
        param2: Description of param2.

    Returns:
        Description of return value.

    Raises:
        ValueError: When param1 is empty.
        TimeoutError: When operation exceeds timeout.
    """
```

**When to Document:**
- ✅ All public functions/methods (required)
- ✅ All classes (required)
- ✅ Complex private functions
- ✅ Non-obvious logic
- ❌ Don't document obvious code
- ❌ Don't repeat what code says

**Comments:**
```python
# Good: Explains WHY
# Router agents (priority 0) run before processing agents
# to classify requests and filter inappropriate content
if priority == PRIORITY_ROUTER:
    ...

# Bad: Explains WHAT (code already says this)
# Check if priority equals PRIORITY_ROUTER
if priority == PRIORITY_ROUTER:
    ...
```

## Error Handling & Logging

### Exception Handling

**Principles:**
1. **Catch Specific Exceptions** (not bare `except:`)
2. **Let Unexpected Errors Bubble** (don't hide bugs)
3. **Provide Context** (log what was happening)
4. **Fail Gracefully** (fallback, don't crash)

```python
# Good: Specific exception handling
try:
    response = await client.generate(prompt)
except aiohttp.ClientError as err:
    _LOGGER.error("Ollama connection failed: %s", err)
    return None
except asyncio.TimeoutError:
    _LOGGER.warning("Ollama request timed out")
    return None

# Bad: Catch-all hides bugs
try:
    response = await client.generate(prompt)
except Exception:  # Too broad!
    return None  # Swallows all errors
```

**When to Catch:**
- ✅ Expected errors (network, timeout, validation)
- ✅ External service failures
- ✅ User input errors
- ❌ Programming errors (let them raise)
- ❌ Unexpected errors (let them bubble)

### Logging

**Log Levels:**
- `DEBUG`: Detailed flow, routing decisions, internal state
- `INFO`: Major events, agent successes, configuration changes
- `WARNING`: Recoverable issues, fallbacks, deprecations
- `ERROR`: Operation failures, external service errors
- `EXCEPTION`: Unexpected errors with stack traces

```python
# Good: Appropriate levels
_LOGGER.debug("Trying agent: %s (priority: %d)", name, priority)
_LOGGER.info("Agent %s successfully handled request", name)
_LOGGER.warning("Agent %s timed out, trying next agent", name)
_LOGGER.error("Failed to connect to Ollama at %s: %s", url, err)
_LOGGER.exception("Unexpected error in routing logic")  # Includes traceback

# Bad: Wrong levels
_LOGGER.error("Trying agent")  # Not an error!
_LOGGER.debug("All agents failed!")  # Should be WARNING/ERROR
```

**Logging Security:**
- ❌ NEVER log passwords, API keys, tokens
- ❌ NEVER log full user conversations (PII)
- ✅ Sanitize URLs (remove credentials)
- ✅ Truncate long user input in logs
- ✅ Log agent names, not configurations

```python
# Good: Safe logging
_LOGGER.debug("Ollama request to %s with model %s", sanitize_url(url), model_name)

# Bad: Exposes secrets
_LOGGER.debug("Ollama request: %s", full_request_with_api_key)
```

## Performance Considerations

**Remember: Security > Privacy > Performance**

### Async Best Practices

```python
# Good: Proper async usage
async def fetch_multiple(urls: list[str]) -> list[str]:
    """Fetch multiple URLs concurrently."""
    tasks = [fetch_one(url) for url in urls]
    return await asyncio.gather(*tasks, return_exceptions=True)


# Bad: Sequential when could be parallel
async def fetch_multiple(urls: list[str]) -> list[str]:
    """Inefficient sequential fetching."""
    results = []
    for url in urls:
        results.append(await fetch_one(url))  # Waits for each!
    return results
```

### Timeouts (Required)

```python
# Good: Always use timeouts
async with asyncio.timeout(30):
    result = await external_call()

# Bad: No timeout (hangs forever)
result = await external_call()
```

### Resource Cleanup

```python
# Good: Proper cleanup
async def async_will_remove_from_hass(self) -> None:
    """Clean up resources."""
    for client in self._ollama_clients.values():
        await client.close()
    self._ollama_clients.clear()


# Bad: No cleanup (leaks resources)
```

## Home Assistant Specific

### Config Validation
```python
# Use voluptuous for schema validation
AGENT_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_AGENT_NAME): cv.string,
        vol.Required(CONF_PRIORITY): vol.All(vol.Coerce(int), vol.Range(min=0, max=100)),
        vol.Optional(CONF_TIMEOUT, default=30): cv.positive_int,
    }
)
```

### Entity Lifecycle
```python
class NeuralBridgeAgent(ConversationEntity):
    """Follow proper lifecycle."""

    async def async_added_to_hass(self) -> None:
        """Entity added to HA."""
        # Register listeners, load state

    async def async_will_remove_from_hass(self) -> None:
        """Entity being removed."""
        # Clean up resources, unregister listeners
```

## Internationalisation (i18n)

### CRITICAL: No Hardcoded UI Strings in Python

**Every string displayed to a user MUST live in a language file.**
Never embed user-facing text directly in Python source code.

#### Language File Location

```
custom_components/neuralbridge/languages/
├── en_gb.yaml   ← British English — DEFAULT and source of truth
├── en_us.yaml   ← American English
├── fr.yaml      ← French
├── de.yaml      ← German
└── es.yaml      ← Spanish
```

#### Default Language: British English

All new strings **must be authored in British English first** (`en_gb.yaml`).
British English spelling rules apply — check carefully:

| American | British (correct) |
|----------|-------------------|
| color | colour |
| behavior | behaviour |
| organize | organise |
| authorize | authorise |
| center | centre |
| program (non-computing) | programme |
| -ize suffix | -ise suffix (e.g. recognise, realise) |

#### What Goes in Language Files

✅ **MUST be in a language file:**
- All selector option labels (agent types, guard rail actions, etc.)
- Status labels (`"✓ Enabled"`, `"✗ Disabled"`)
- Action labels (`"Enable Agent"`, `"Delete Agent"`)
- `description_placeholders` values passed to `async_show_form`
- Runtime response messages returned to the user (fallback, guard rail, etc.)
- Any human-readable text shown in the UI or spoken back to the user

❌ **Must NOT go in language files:**
- Log messages (`_LOGGER.warning(...)`) — these are developer-facing
- Error **keys** for `strings.json` (e.g. `"cannot_connect"`) — only the values
- Internal identifiers and constants

#### Using Localised Strings

**In the options flow** — use the `_s()` helper on the flow handler:

```python
# In NeuralBridgeOptionsFlowHandler
label = self._s("agent_types", "ollama")  # → "Ollama (External)"
status = self._s("agent_management", "status_enabled")  # → "✓ Enabled"
```

**In the conversation entity** — use `_localized()`:

```python
# In NeuralBridgeAgent
text = self._localized("responses", "fallback")
```

**Directly** via the loader (e.g. in helper modules):

```python
from .languages_loader import get_string

msg = get_string(language_code, "responses", "guard_rail_blocked")
```

#### Adding New UI Strings — Mandatory Steps

1. Add the string to **`en_gb.yaml` first** (British English, correct spelling)
2. Add the **same key** to **every other language file** (`en_us.yaml`, `fr.yaml`, `de.yaml`, `es.yaml`)
3. If translating is not immediately possible, copy the British English value as a placeholder
4. Access via `_s(...)` or `_localized(...)` — never via a bare string literal
5. Run `pytest tests/unit/test_translations.py` to verify no keys are missing

#### Language File Structure

```yaml
language:
  name: "English (UK)"   # Display name shown in the language selector
  code: "en_GB"          # BCP 47 language code

section_name:
  key: "Translated string value"
```

Sections currently defined (do not rename without updating all files and Python code):
- `language` — metadata
- `agent_types` — agent type selector labels
- `agent_management` — status / action labels and defaults
- `placeholders` — description placeholder text for config flow steps
- `guard_rail_actions` — guard rail action selector labels
- `responses` — runtime responses returned to the user
- `language_settings` — language settings step UI text

## Pre-Commit Checklist

Before committing code, ensure **in this order**:

- [ ] Ruff linting passes (`ruff check custom_components tests`) — **run first, before tests**
- [ ] Black formatted (`black .`)
- [ ] Mypy type checking passes (`mypy custom_components`)
- [ ] All unit tests pass (`pytest`)
- [ ] 100% test coverage (`pytest --cov --cov-fail-under=100`)
- [ ] No security issues (ruff security rules)
- [ ] Line length ≤ 115 characters
- [ ] Function complexity ≤ 15
- [ ] Function length ≤ 50 lines
- [ ] All functions have docstrings
- [ ] No hardcoded secrets
- [ ] No sensitive data in logs
- [ ] Proper error handling
- [ ] Resource cleanup implemented
- [ ] **No hardcoded UI strings in Python** — all user-facing text in language files
- [ ] **New strings authored in British English** (`en_gb.yaml`) with correct spelling
- [ ] **All language files updated** with every new key
- [ ] **Translation test passes** (`pytest tests/unit/test_translations.py`)

## Summary

**The Three Pillars:**
1. **Security First** - Defensive coding, input validation, secure defaults
2. **Quality Matters** - 100% test coverage, low complexity, clean code
3. **Privacy Default** - Local-first, data minimization, user control

**When in Doubt:**
- Security > Performance
- Privacy > Convenience
- Explicit > Implicit
- Simple > Complex
- Tested > Untested
