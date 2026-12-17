# NeuralBridge

> Priority-based AI agent routing for Home Assistant's Assist pipeline

[![HACS Custom](https://img.shields.io/badge/HACS-Custom-orange.svg)](https://github.com/hacs/integration)
[![HA Version](https://img.shields.io/badge/Home%20Assistant-2026.3%2B-blue.svg)](https://www.home-assistant.io/)
[![License](https://img.shields.io/github/license/fregster/NeuralBridge)](LICENSE)
[![CI](https://github.com/fregster/NeuralBridge/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/fregster/NeuralBridge/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/fregster/NeuralBridge?include_prereleases)](https://github.com/fregster/NeuralBridge/releases)

> **Status:** beta. Releases are published on GitHub and install through HACS as a custom
> repository (below) while the listing in the HACS default store is pending. See
> [the release programme](docs/planning/platinum-programme.md).

NeuralBridge turns Home Assistant's Assist pipeline into an intelligent, multi-agent routing system. Configure any number of AI agents — local, cloud, or self-hosted — and NeuralBridge automatically tries them in priority order, failing over gracefully when one is unavailable.

---

## Contents

- [How It Works](#how-it-works)
- [Agent Types](#agent-types)
- [Priority System](#priority-system)
- [Router Agents](#router-agents)
- [Entity Context](#entity-context)
- [Web Search Agent](#web-search-agent)
- [Guard Rails](#guard-rails)
- [Circuit Breaker](#circuit-breaker)
- [Response Cache](#response-cache)
- [Session Memory](#session-memory)
- [Statistics Sensors](#statistics-sensors)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Example Setups](#example-setups)
- [Ollama Setup](#ollama-setup)
- [Troubleshooting](#troubleshooting)
- [How data updates](#how-data-updates)
- [Supported agents and providers](#supported-agents-and-providers)
- [Known limitations](#known-limitations)
- [Actions](#actions)
- [Removing NeuralBridge](#removing-neuralbridge)
- [Development](#development)
- [Contributing](#contributing)

---

## How It Works

Every request to the Assist pipeline flows through NeuralBridge in three stages:

```
User Query
    │
    ▼
┌─────────────────────────────────────────┐
│  Stage 1: Router Agents (Priority 0)    │
│  Small Ollama models classify the       │
│  request. Returns local_ha flag +       │
│  complexity score (0=block, 1-100).     │
│  Optional — skipped if none configured. │
└─────────────────┬───────────────────────┘
                  │ RouterDecision
                  ▼
┌─────────────────────────────────────────┐
│  Stage 2: Processing Agents (1–100)     │
│  Tried in priority order (lowest first) │
│  until one succeeds.  local_ha flag     │
│  pins routing to LOCAL_HA agents when   │
│  set. First success wins.               │
└─────────────────┬───────────────────────┘
                  │ Response
                  ▼
┌─────────────────────────────────────────┐
│  Stage 3: Guard Rails (Optional)        │
│  Output checked for harmful content.    │
│  Action: block / warn / notify_ask      │
└─────────────────────────────────────────┘
                  │
                  ▼
              Response
```

---

## Agent Types

NeuralBridge supports three agent types that can be mixed freely in a single configuration.

### Home Assistant (Built-in)

Uses Home Assistant's native conversation agent for local intent matching.

| Property | Value |
|---|---|
| Latency | < 100 ms |
| Privacy | 100% local |
| Best for | Device control, automations |

**Examples:** *"Turn off the kitchen lights"*, *"Set the thermostat to 20 degrees"*, *"Lock the front door"*

**Assist Mode** (optional): When enabled, only responses where HA successfully matched and executed a device-control intent (`action_done`) are accepted. Unrecognised queries fall through to the next agent. This creates a clean hybrid: HA handles device commands; everything else escalates to Ollama or cloud.

### Existing Integration

Connects to any conversation agent already configured in Home Assistant — Gemini, ChatGPT, Claude, and others.

| Property | Value |
|---|---|
| Latency | 1–3 seconds |
| Privacy | Data sent to cloud provider |
| Best for | Complex reasoning, general knowledge |

Requires the cloud integration to be already set up under Settings → Devices & Services.

### Ollama (Self-Hosted)

Communicates with a locally running [Ollama](https://ollama.com) server via HTTP API.

| Property | Value |
|---|---|
| Latency | 0.5–10 seconds (model dependent) |
| Privacy | 100% local |
| Best for | Privacy-first setups, router agents, cost savings |

NeuralBridge validates the Ollama URL and model name during setup. A per-agent **system prompt** can be configured; when left blank, the global default prompt is used.

**Language passthrough**: Enable `Force Response Language` to make Ollama reply in the same language the user spoke. Enabled by default.

### Web Search

Routes the query to a web search provider instead of an AI model — ideal as a fallback for real-time or current-information queries that no local model can answer accurately.

| Property | Value |
|---|---|
| Latency | 1–5 seconds (network dependent) |
| Privacy | Query sent to search provider |
| Best for | News, live data, recent events, current weather |

Requires a [Brave Search API](https://brave.com/search/api/) key. Three provider modes are available:

| Mode | Description |
|---|---|
| `brave` | Standard web search — returns title, URL, and snippet for each result |
| `brave_answers` | Brave Answers API — returns a direct answer when available |
| `brave_combined` | Tries Answers first; falls back to standard search results |

---

## Priority System

Every agent is assigned a priority from **0 to 100**.

| Priority | Role | Behaviour |
|---|---|---|
| **0** | Router / Filter | Setting priority to 0 automatically enables the **Is Router** flag. Runs before all processing agents to classify the request. |
| **1–20** | High priority | Tried first among processing agents. Ideal for fast local agents. |
| **21–50** | Medium priority | Tried after high-priority agents fail. |
| **51–100** | Low priority / Fallback | Last resort. Cloud agents or expensive models fit here. |

**Rules:**
- Multiple agents can share the same priority — they are tried in the order they were added.
- If an agent times out or returns an error, NeuralBridge automatically tries the next one.
- The first agent to return a successful response wins; remaining agents are skipped.
- If all agents fail, a graceful fallback message is returned.

---

## Router Agents

Router agents run before all processing agents and classify each incoming request into
a JSON routing decision. Any agent type can be a router — Ollama (recommended for
speed), an Existing Integration, or Home Assistant itself. Enable classification mode
by toggling **Is Router** on the agent. Setting **Priority** to `0` enables this flag
automatically for backward compatibility.

```json
{"local_ha": true, "web_search": false, "complexity": 15, "intent_hint": null, "confidence": "high"}
```

| Field | Type | Description |
|---|---|---|
| `local_ha` | boolean | `true` when the request is a home-automation / device-control command — pins routing to LOCAL_HA agents |
| `web_search` | boolean | `true` when the query requires real-time data (news, live scores, current weather). Routes to a Web Search agent when set |
| `complexity` | integer (0–100) | Estimated complexity. `0` = block the request outright. Higher values prefer more capable agents |
| `intent_hint` | string \| null | Optional intent tag: `"timer"`, `"reminder"`, `"todo"`, `"shopping_list"`, `"announce"`, or `null` |
| `confidence` | string | `"high"` (default) or `"low"`. When `"low"`, flag-based routing promotion is skipped and all eligible agents are returned in priority order |

The built-in classification prompt is loaded from `prompts/router_classification.txt` and used automatically. Each router agent can override it with a **custom router prompt**. To customise the built-in prompt for all agents, edit `custom_components/neuralbridge/prompts/router_classification.txt`.

### Router Options

| Option | Default | Description |
|---|---|---|
| Router timeout | 5 s | Separate, shorter timeout for the routing decision |
| Log level | `none` | Controls how much routing detail is logged. Options: `none`, `complexity_only`, `debug_info`, `debug_with_query` (⚠ logs user text / PII) |
| Fallback | `default_complexity` | What to do when the router errors or times out: `default_complexity` (score 50, fail-open), `skip_routing` (pass all agents unchanged), `block` |
| Custom prompt | *(empty)* | Override the built-in classification prompt |

### Recommended Router Models

| Model | Size | Speed | Notes |
|---|---|---|---|
| `qwen2.5:0.5b` | 0.5B | Very fast | Excellent classifier |
| `tinyllama:1.1b` | 1.1B | Extremely fast | Minimal resource use |
| `phi2:2.7b` | 2.7B | Fast | More capable classifier |

---

## Entity Context

NeuralBridge automatically builds a compact summary of all available smart home entities and appends it to the router classification prompt. This allows small local models to correctly identify whether a query targets a device that actually exists in the home (e.g. a `weather` integration or a specific light) rather than treating it as a general knowledge question.

The summary is cached by a hash of the current entity set and rebuilds automatically whenever devices are added or removed. No configuration is required — entity context is always injected into router prompts.

**Domains included in the summary:** `alarm_control_panel`, `automation`, `binary_sensor`, `climate`, `cover`, `fan`, `light`, `lock`, `media_player`, `scene`, `script`, `sensor`, `switch`, `weather`, and more. Up to 20 entities per domain are listed to keep the prompt concise on large installations.

---

## Web Search Agent

A Web Search agent routes the query to a search provider when the router sets `web_search: true` (real-time or current-information queries).

### Configuration

| Field | Description |
|---|---|
| Name | Friendly label (e.g. "Brave Web Search") |
| Provider | `brave`, `brave_answers`, or `brave_combined` |
| API Key | Brave Search subscription token (never logged) |
| Answers API Key | Separate key for the Brave Answers endpoint (required for `brave_answers` / `brave_combined`) |
| Priority | 0–100 set higher than Ollama/HA agents so it is only used when the router flags the query |
| Result Count | Number of search results to return (default: 5) |
| Max Snippet Length | Maximum characters per result snippet (default: 200) |
| Timeout | HTTP timeout in seconds (default: 15) |

Results are formatted into a concise summary (max 2 000 characters) and returned as the conversation response.

### Getting a Brave Search API Key

1. Visit [brave.com/search/api](https://brave.com/search/api/)
2. Sign up for the **Data for AI** plan (free tier available)
3. Copy the subscription token into the **API Key** field

---

## Guard Rails

Guard rails provide content filtering on a per-agent basis. Input is checked before it reaches the agent; output is checked before it is returned to the user. A `neuralbridge_guard_rail_triggered` event is fired in Home Assistant on every flag.

### Configuration

| Setting | Default | Description |
|---|---|---|
| Enabled | `false` | Toggle guard rails on/off for the agent |
| Action | `notify_ask` | What to do when content is flagged |
| AI Threshold | `0.7` | Confidence level (0.5–1.0) required to flag content |
| Use Detoxify | `false` | Opt-in ML model for enhanced toxicity detection |
| Detoxify Threshold | `0.7` | Confidence threshold for the Detoxify model |
| Rules | all enabled | Categories to check: harmful, privacy, security, inappropriate |

### Actions

| Action | Behaviour |
|---|---|
| `block` | Response is suppressed; user receives a blocked-content message |
| `warn` | Response is returned with a warning prefix |
| `notify_ask` | Response is held; user is asked to confirm before it is shown |

---

## Circuit Breaker

Each agent has a circuit breaker that automatically skips it during a cooldown period when it has failed too many times in a row.

| Setting | Default | Description |
|---|---|---|
| Failure threshold | 3 | Consecutive failures before the circuit trips |
| Cooldown | 60 s | Time before the agent is retried |

When a circuit trips, NeuralBridge skips that agent and moves to the next — preventing timeout accumulation when a service is known-down. The circuit resets automatically after the cooldown.

---

## Response Cache

NeuralBridge caches identical queries per agent to avoid redundant backend calls.

| Setting | Default | Description |
|---|---|---|
| Cache enabled (global) | `true` | Toggle the response cache globally |
| Cache TTL | 300 s (5 min) | How long cached responses are kept |
| Cache enabled (per-agent) | `true` | Override cache on/off for a specific agent |

To purge the cache: **Configure → Advanced Settings → Purge Cache Now**

---

## Session Memory

Ollama agents maintain per-conversation message history so multi-turn exchanges work naturally:

> Turn 1: "Who wrote Dune?"
> Turn 2: "What else did they write?"

| Setting | Default | Description |
|---|---|---|
| Max turns per session | 20 pairs | Oldest turns are dropped when exceeded |
| Session TTL | 30 min | Sessions expire after this period of inactivity |
| Max sessions | 100 | Oldest session evicted when the limit is reached |

Session memory resets on Home Assistant restart. To clear a session manually:

```yaml
service: neuralbridge.clear_conversation
data:
  conversation_id: "your-session-id"
```

---

## Statistics Sensors

Each agent exposes a statistics sensor in Home Assistant:

**Entity:** `sensor.neuralbridge_<agent_name>_statistics`

All NeuralBridge sensors are **diagnostic** entities on the *NeuralBridge* service device.
The per-agent sensors are **disabled by default**; enable the ones you want under
**Settings → Devices & services → NeuralBridge → device → entities**.

| Attribute | Description |
|---|---|
| `request_count` | Total requests processed |
| `success_count` | Successful responses |
| `failure_count` | Failures and errors |
| `timeout_count` | Timed-out requests |
| `block_count` | Requests blocked by guard rails |
| `average_latency_ms` | Average latency (successful calls only) |
| `success_rate` | Fraction of requests that succeeded (0.0–1.0) |
| `queries_per_hour` | Estimated request rate since first request |

---

## Requirements

- **Home Assistant** 2026.3 or newer. Every change is tested on 2026.3 (the minimum) and on a
  current release.
- **better-profanity** 0.7.0 (installed automatically by Home Assistant)
- At least one AI agent: the built-in Home Assistant agent, any HA conversation integration (Ollama, OpenAI, Google Gemini, Anthropic …), a direct Ollama server, or a Brave Search API key
- **detoxify** (optional, for the ML toxicity stage of guard rails): about 200 MB including PyTorch. It is not installed automatically and is not supported on Home Assistant OS.

---

## Installation

### HACS (Recommended)

1. Open HACS in Home Assistant
2. Go to **Integrations**
3. Click the three-dot menu → **Custom repositories**
4. Add `https://github.com/fregster/NeuralBridge` with category **Integration**
5. Click **Install** on the NeuralBridge card
6. Restart Home Assistant

### Manual

1. Download the [latest release](https://github.com/fregster/NeuralBridge/releases/latest)
2. Extract and copy the `custom_components/neuralbridge/` folder into your Home Assistant `config/custom_components/` directory
3. Restart Home Assistant

---

## Configuration

### Step 1 — Add the Integration

1. Go to **Settings → Devices & Services**
2. Click **+ Add Integration**
3. Search for **NeuralBridge**
4. Click **Submit** — no initial configuration required

NeuralBridge installs with zero agents. It is fully operational once you add at least one.

### Step 2 — Add an Agent

1. Click **Configure** on the NeuralBridge card
2. Select **Add New Agent**
3. Choose the agent type and fill in the details:

**Home Assistant**

| Field | Description |
|---|---|
| Name | Friendly label (e.g. "Local Intents") |
| Priority | 1–100 (lower = higher priority) |
| Timeout | 5–120 seconds |
| Assist Mode | Fall through on non-intent responses (optional) |

**Existing Integration**

| Field | Description |
|---|---|
| Name | Friendly label |
| Entity | Conversation agent entity selector |
| Priority | 1–100 |
| Timeout | 5–120 seconds |

**Ollama**

| Field | Description |
|---|---|
| Name | Friendly label (e.g. "Llama3 Local") |
| URL | Ollama server URL (default: `http://localhost:11434`) |
| Model | Model name (e.g. `llama3:8b`) — validated live |
| Priority | 0–100 (priority 0 auto-enables Is Router; alternatively set Is Router directly) |
| Timeout | 5–120 seconds |
| System Prompt | Per-agent prompt (falls back to global default if empty) |
| Max Retries | Retry attempts on failure (default: 2) |
| Retry Base Delay | Seconds between retries — exponential back-off (default: 1.0) |
| Is Router | Enable JSON classification mode (set automatically when priority is 0; can also be enabled on any agent type). |
| Force Response Language | Reply in the user's language (default: enabled) |

**Web Search**

| Field | Description |
|---|---|
| Name | Friendly label (e.g. "Brave Web Search") |
| Provider | `brave`, `brave_answers`, or `brave_combined` |
| API Key | Brave Search subscription token |
| Answers API Key | Required for `brave_answers` / `brave_combined` modes |
| Priority | 1–100 |
| Timeout | 5–120 seconds |
| Result Count | Web results to fetch (default: 5) |
| Max Snippet Length | Characters per snippet (default: 200) |

4. Optionally enable **Guard Rails** and configure the action and threshold
5. Click **Submit** — NeuralBridge validates Ollama connections before saving

### Step 3 — Set as Voice Assistant

1. Go to **Settings → Voice Assistants**
2. Create or edit a voice assistant
3. Set the **Conversation agent** to **NeuralBridge**

### Step 4 — Manage Agents

From the **Configure** menu you can:
- View all configured agents
- Enable or disable individual agents without deleting them
- Delete agents that are no longer needed

### Step 5 — Use It

Talk to Home Assistant Assist as normal. NeuralBridge handles routing transparently.

```yaml
# configuration.yaml — enable debug logging
logger:
  default: warning
  logs:
    custom_components.neuralbridge: debug
```

---

## Example Setups

### Beginner: Local + Cloud Fallback

Handles device control locally; falls back to a cloud model for everything else.

```
Priority 10 │ Home Assistant     │ Local intents
Priority 20 │ ChatGPT            │ General queries
```

### Privacy-First: All Local with Ollama

No data ever leaves the home.

```
Priority 10 │ Home Assistant     │ Device control
Priority 20 │ Llama3 8B          │ General queries
Priority 30 │ Mixtral 8x7B       │ Complex queries (fallback)
```

### Smart Router: Classify Before Processing

A tiny router model (< 1 second) classifies requests. `local_ha=true` pins the request to Home Assistant; `web_search=true` routes to the Brave agent; everything else routes by complexity score.

```
Priority  0 │ Qwen2.5 0.5B       │ Router — local_ha + web_search + complexity
Priority 10 │ Home Assistant     │ Device control
Priority 20 │ Brave Web Search   │ Real-time / current-info queries
Priority 30 │ Gemini Flash       │ Cloud AI (general knowledge)
```

### Cost-Optimised: Minimise Cloud API Spend

The router filters requests and scores complexity so cheap local models handle the majority of load.

```
Priority  0 │ Qwen2.5 0.5B       │ Router — classify & filter
Priority 10 │ Home Assistant     │ Free, local
Priority 20 │ Llama3 8B          │ Free, local
Priority 30 │ Brave Web Search   │ Free tier — real-time queries
Priority 40 │ Gemini Flash       │ Paid cloud (fallback only)
```

### Multi-Cloud with Redundancy

Maximum reliability using multiple cloud providers.

```
Priority 10 │ Home Assistant     │ Local intents
Priority 20 │ Gemini Flash       │ Primary cloud (fast, cheap)
Priority 30 │ ChatGPT            │ Secondary cloud
Priority 40 │ Claude             │ Tertiary cloud
```

See [docs/CONFIGURATION_EXAMPLES.md](docs/CONFIGURATION_EXAMPLES.md) for complete annotated configurations.

---

## Ollama Setup

Install Ollama on the same machine as Home Assistant (or any reachable host):

```bash
# Install Ollama (Linux / macOS)
curl -fsSL https://ollama.com/install.sh | sh

# Pull models
ollama pull qwen2.5:0.5b    # Lightweight router
ollama pull llama3:8b       # General processing
ollama pull mixtral:8x7b    # Complex queries (requires more RAM)
```

Then in NeuralBridge:
- **URL**: `http://localhost:11434` (or your server's IP)
- **Model**: the exact model name from `ollama list`

On Home Assistant OS, use the machine's LAN IP instead of `localhost`.

---

## Troubleshooting

### No response / fallback message shown

- Verify at least one agent is configured and enabled: **Configure → Manage Agents**
- Check HA logs for routing errors: `custom_components.neuralbridge`
- Confirm the agent's target service is running (Ollama, cloud integration)

### Router always falls back (`string value is None at 'conversation_id'`)

Versions before 0.2.0 sent an empty conversation ID that Home Assistant 2026.3 and later
reject, so router and integration agents failed and the fallback answer was used. Update to
0.2.0 or later.

### Ollama connection failed during setup

- Confirm Ollama is running: `ollama list`
- Check the URL scheme (`http://` or `https://`)
- On Home Assistant OS, use the LAN IP — not `localhost`
- Verify firewall rules allow port 11434

### Existing integration agent not appearing

- The cloud integration must be fully configured under Settings → Devices & Services first
- The entity must expose a conversation agent

### All agents failing / slow responses

- Lower agent timeouts to fail faster and try the next agent sooner
- Enable debug logging to see which agent is failing and why
- Check the statistics sensors to identify agents with high failure rates
- Cloud API keys / quotas may be exhausted

### Router blocking requests unexpectedly

- Set router log level to `complexity_only` or `debug_info` to see what the router is returning
- Set router fallback to `skip_routing` to bypass the router on error
- Adjust the blocking threshold by customising the router prompt

### Web search returning no results

- Verify your Brave API key is correct and the subscription is active
- For `brave_answers` / `brave_combined`, a separate Answers API key is required
- Check the agent timeout (network round-trips can be slow — default is 15 s)
- Enable debug logging to see the raw API response

### Guard rails blocking expected content

- Raise the AI Threshold closer to 1.0
- Switch the action from `block` to `warn` or `notify_ask`
- Disable the specific rule category triggering false positives

See [docs/user-guide/agent-configuration.md](docs/user-guide/agent-configuration.md) for full configuration options.

---

## How data updates

NeuralBridge does not poll anything. Each Assist request is routed when it arrives, and the
sensors update immediately after each request through Home Assistant's dispatcher. Benchmark
profiles are refreshed in the background when an agent is saved (if enabled) or when you call
`neuralbridge.run_benchmark`. Learned preferences and benchmark profiles are kept in Home
Assistant's storage (`.storage/`) and survive restarts; conversation history is kept in memory
only.

---

## Supported agents and providers

NeuralBridge has no physical devices. It routes to:

| Agent type | Works with |
|---|---|
| Home Assistant (built-in) | `conversation.home_assistant`, the built-in intent engine (device control) |
| Existing integration | Any Home Assistant conversation agent: the Ollama, OpenAI, Google Gemini and Anthropic integrations, and others |
| Ollama (direct) | An Ollama server reached over HTTP, without the Home Assistant Ollama integration |
| Web search | Brave Search, Brave Answers, or both combined (API key required) |

---

## Known limitations

- One NeuralBridge entry per Home Assistant instance (it can hold any number of agents).
- Routing quality depends on the router model. Small models can misclassify; the router's
  fallback setting decides what happens when its reply cannot be parsed.
- A compound command is split into at most three parts.
- Conversation memory is held in memory and is lost on restart.
- The optional `detoxify` guard-rail stage needs PyTorch (about 200 MB) and is not available on
  Home Assistant OS.
- Web search needs a Brave API key and sends the query text to Brave.

---

## Actions

NeuralBridge registers these actions (Developer tools → Actions). They are always available;
calling one with an unknown agent, a missing value or no loaded NeuralBridge entry raises a
clear error instead of doing nothing.

| Action | Fields | What it does |
|---|---|---|
| `neuralbridge.clear_conversation` | `conversation_id` (required) | Clears the session history for one conversation, e.g. when an Alexa skill session ends. |
| `neuralbridge.run_benchmark` | `agent_id` (required) | Runs the capability benchmark now for one agent (Ollama or HA conversation agents). The agent ID is shown in the agent sensor's attributes. |
| `neuralbridge.clear_preferences` | none | Deletes all learned preferences. |
| `neuralbridge.manage_preference` | `action` (`add`/`edit`/`remove`), `key`, `value`, `category` (`source`/`location`/`format`) | Adds, changes or removes one learned preference. |

```yaml
action: neuralbridge.manage_preference
data:
  action: add
  key: news_source
  value: BBC
  category: source
```

---

## Diagnostics

**Settings → Devices & services → NeuralBridge → ⋮ → Download diagnostics** gives a support
file with your agent set-up, statistics, circuit-breaker states and benchmark summaries. API
keys, URLs, prompts and conversation content are removed from it.

---

## Removing NeuralBridge

1. If NeuralBridge is your voice assistant's conversation agent, first pick another agent under
   **Settings → Voice assistants**.
2. Go to **Settings → Devices & services → NeuralBridge**, open the menu (⋮) and choose
   **Delete**. This removes its agents, sensors and stored data (benchmark profiles and learned
   preferences).
3. If you installed through HACS, open **HACS → NeuralBridge → ⋮ → Remove**. For a manual
   install, delete `config/custom_components/neuralbridge/`.
4. Restart Home Assistant.

---

## Development

Contributions are welcome. Start with [.github/CONTRIBUTING.md](.github/CONTRIBUTING.md); the
full rules (for people and AI coding agents) are in [AGENTS.md](AGENTS.md).

```bash
uv sync      # Python 3.14 venv in .venv from uv.lock (pinned HA test harness)
make check   # ruff check, ruff format --check, mypy --strict, pytest with 100 % coverage
```

Architecture: [docs/architecture/README.md](docs/architecture/README.md). Releases:
[docs/RELEASING.md](docs/RELEASING.md). Current work programme:
[docs/planning/platinum-programme.md](docs/planning/platinum-programme.md).

---

## Contributing

See [.github/CONTRIBUTING.md](.github/CONTRIBUTING.md). Security issues: please report them
privately as described in [.github/SECURITY.md](.github/SECURITY.md).

---

## Documentation

| Document | Description |
|---|---|
| [Quick Start](docs/user-guide/quick-start.md) | 5-minute setup guide |
| [Installation Guide](docs/user-guide/installation.md) | Full installation walkthrough |
| [Agent Configuration](docs/user-guide/agent-configuration.md) | Detailed agent setup and all options |
| [Usage Guide](docs/user-guide/usage.md) | Day-to-day usage and tips |
| [Configuration Examples](docs/CONFIGURATION_EXAMPLES.md) | Real-world setup scenarios |
| [Architecture](docs/architecture/README.md) | System design and component map |
| [Contributing](.github/CONTRIBUTING.md) | How to set up, test and submit changes |
| [AGENTS.md](AGENTS.md) | Project rules for contributors and AI coding agents |
| [Releasing](docs/RELEASING.md) | Versioning, release gates and the Marketplace listing |
| [Release programme](docs/planning/platinum-programme.md) | Road to the HA Marketplace and Quality Scale Platinum |
| [Development Guide](docs/DEVELOPMENT_GUIDE.md) | Coding standards and workflow (long form) |
| [Coding Standards](docs/CODING_STANDARDS.md) | Quick reference for code quality rules |

---

## Support

- **Bug reports & feature requests**: [GitHub Issues](https://github.com/fregster/NeuralBridge/issues)

---

## License

Dual-licensed: the Home Assistant integration (`custom_components/neuralbridge/`) and
`hacs.json` are **Apache-2.0**; everything else (tests, tools, docs) is **GPL-3.0-or-later**.
See [docs/LICENSING.md](docs/LICENSING.md).
