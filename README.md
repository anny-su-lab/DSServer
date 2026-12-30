# DSServer

A local, self-hosted **Bridge** that sits between an OpenAI-compatible Client and
DeepSeek. It forwards traffic byte-for-byte, records every chat Exchange to an
append-only JSONL log, and renders human-readable Markdown conversations that
clearly separate app-injected (system) prompts from human input. A built-in web
page lets you name conversations and run an EPUB pipeline for your e-reader.

## Requirements

- Python 3.11+ (managed automatically by `uv`)
- [uv](https://docs.astral.sh/uv/)

## Install

```
uv sync
```

## Configure

Edit `config.toml`:

```toml
upstream_base_url = "https://api.deepseek.com"
bind = "0.0.0.0"            # listen on the LAN; use 127.0.0.1 for local-only
port = 8787                # production port
test_port = 8789           # port used with `--env test`
smart_zone_tokens = 150000 # context budget used for the token display
deep_paths = ["/chat/completions", "/v1/chat/completions"]
store_dir = "data"
keep_raw_sse = true
```

| Field | Meaning |
| --- | --- |
| `upstream_base_url` | Upstream LLM provider; currently DeepSeek |
| `bind` | Listen address; `0.0.0.0` allows LAN access |
| `port` | Production port, default 8787 |
| `test_port` | Test port, default 8789; serve on one or the other |
| `smart_zone_tokens` | Smart-zone context budget for the token display, default 150000 |
| `deep_paths` | Upstream paths to intercept and record |
| `store_dir` | Data directory, default `data` |
| `keep_raw_sse` | Whether to keep the raw SSE of streaming responses |
| `gemini_thinking` | See "Gemini thinking" below; default `false` |

### Gemini thinking

Google's OpenAI-compatible streaming endpoint only returns a thought
*signature*, never the thought text — clients have nothing to render in a
thinking panel. When `gemini_thinking = true` (set in `config-gemini.toml`),
a streaming request **that asks for a specific `reasoning_effort`** is
converted into a non-streaming call with
`extra_body.google.thinking_config.include_thoughts = true` and replayed as
SSE. Thought text is split out of `<thought>` blocks into `reasoning_content`
deltas, which OpenAI-compatible clients understand. Requests with no effort
(the default session) and `reasoning_effort = "none"` stay native streams.

Trade-offs:

- A converted response is **not truly streamed**: the Bridge waits for the
  full completion before replaying it, so time-to-first-token is higher.
  Only clients that picked a thinking strength pay this cost.
- `reasoning_effort` is translated to `thinking_level` (both cannot be sent
  together; Google rejects requests carrying both). `none` is passed through
  unchanged, so the model's own support for disabling thinking decides.
- See `docs/gemini-openai-thinking.md` for the upstream behaviour this works
  around, and ADR 0008 for why the conversion lives in the Bridge.
- Tool-call signatures (`extra_content.google.thought_signature`) are kept in
  the replayed deltas, so multi-turn tool calling still works.

The two Bridge instances use disjoint ports:

| Instance | Config | Production | Test | Facts Store |
| --- | --- | --- | --- | --- |
| DeepSeek | `config.toml` | 8787 | 8789 | `data/` |
| Gemini | `config-gemini.toml` | 8788 | 8790 | `data-gemini/` |

> The API key is carried by the Client and passed through; the Bridge **never
> stores** it.

## Run

```
uv run dsserver
```

By default the Bridge serves on the **production** port (`port`, 8787). To serve
on the **test** port (`test_port`, 8789) instead — for experiments that must not
disturb real traffic — pass `--env test`:

```
uv run dsserver serve --env test
```

Only one port is served per run; both behave identically.

Point your Client's API base URL at the Bridge, for example
`http://192.168.5.7:8787` (or `http://192.168.5.7:8787/v1`). The Client keeps
sending its own API key; the Bridge passes it through and never stores it.

### Save a conversation without calling the model

`POST /save` (also `POST /save/chat/completions`) accepts the same body as a
chat request, but the Bridge **records it and does not forward it upstream**. It
answers with the user's latest message followed by `saved` and the estimated
context token count in the assistant position, so the saved turn shows up like
any model reply — and appears in the rendered Markdown:

```
### Human (user)
最后一轮输入

### Assistant
最后一轮输入
saved · 1,234 tokens
```

The count covers all message content in the request; it is a content-only
estimate, so the API's `usage` remains authoritative. If the tokenizer cannot
be loaded, the reply is just `saved`.
If the request sets `stream: true`, the Bridge answers with an SSE stream
(`text/event-stream`, ending in `data: [DONE]`) just like the Upstream would,
so streaming Clients work unchanged.

### Run in the background (no terminal left open)

Use the detached launcher; it starts the Bridge with logs in
`dsserver-<env>.log` / `dsserver-<env>.err.log` and returns immediately:

```powershell
uv run python scripts/restart.py --env test
```

`--env test` uses `test_port` (8789); `--env prod` uses `port` (8787). Add
`--restart` to replace whatever is already listening on that port; add `--wait`
to poll until the page responds. Stop one or both servers with `--stop --env
test`, `--stop --env prod`, or `--stop --env all` (for example before
`uv sync`).

The test server shares `data/` with production; use it for read-only checks and
keep write tests in pytest temp stores.

Check it is running and stop it when needed:

```powershell
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8789/
Get-Process -Name dsserver
Stop-Process -Name dsserver
```

Do not use `Start-Process` with redirected stdout/stderr together with
`Start-Sleep` — it can hang the calling shell.

For a server that must survive the calling shell (for example, started from an
agent session), use the Task Scheduler launcher instead of `restart.py`:

```powershell
uv run python scripts/start_persistent.py --env prod --config config-gemini.toml
```

If `uv` is not on PATH, use `.venv\Scripts\python.exe scripts/start_persistent.py ...`.
It prints the listening PID, waits until `GET /` answers, and removes its
temporary scheduled task. Stop it with
`scripts/restart.py --stop --env prod --config config-gemini.toml` (omit
`--config` to target the DeepSeek 8787 port).

### Colorized logs

`scripts/log-view.ps1` colors the plain-text console log at display time:
`[failure]` lines are highlighted (429 yellow, 5xx red), successful `[chat]`
lines are green, and uvicorn access lines are dimmed. The log file itself stays
plain text.

```powershell
.\scripts\log-view.ps1 -Config gemini -Follow
.\scripts\log-view.ps1 -Config deepseek -Tail 50 -Follow
```

`-Config` selects `gemini` (8788) or `deepseek` (8787), `-Env test` switches to
the test log, `-Tail N` sets the initial line count (default 40), and `-Follow`
streams new lines until Ctrl+C. On a fresh start uvicorn's startup lines go to
`.err.log`; `.log` only receives business lines once traffic arrives.

## Gemini instance (rate-limited)

A second Bridge instance serves Gemini traffic through `config-gemini.toml`. It
forwards to Google AI Studio, but applies per-model admission control before
forwarding: a rolling 60-second window with an RPM and an estimated-input-TPM
ceiling. It does **not** touch the production DeepSeek Bridge or global
WorkBuddy settings. See `docs/adr/0007-gemini-admission-control.md`.

```
uv run dsserver serve --config config-gemini.toml --env prod
```

The config listens on `127.0.0.1:8788`, stores Records in `data-gemini/`, and
defines limits per model under `[rate_limits."<model>"]`. Defaults are 4 RPM /
230K TPM for Flash models and 12 RPM / 230K TPM for Flash-Lite (provisional;
see `docs/adr/0010-model-pool-routing.md`). A rejected
request is answered locally with an OpenAI-compatible 429 (`retry-after`
header); it never reaches Google. Input tokens are estimated with the DeepSeek
tokenizer over message text and tool definitions, plus a fixed allowance per
image part, so the ceilings leave a deliberate margin. The `retry-after` value
is the real wait until the rolling window can admit the request. Two opt-in
pools are configured: `pool:gemini-3-flash` (3.6 / 3.8 / 3-flash-preview) and
`pool:gemini-3-flash-lite` (3.5 / 3.1 Flash-Lite). Each Pool is also reachable
as **`sticky-pool:<name>`**: the first turn balances normally, then later turns
of the same Conversation reuse the member that last answered — the binding is
derived from the Facts Store, so it survives a restart, and it still yields to
a Cooldown or a local rate wall (ADR 0013). Plain `pool:` keeps balancing on
every Request. Its test port is 8790, so no
port is shared with the DeepSeek instance (8787 / 8789).

To use it, point a Client's Gemini endpoint at
`http://127.0.0.1:8788/v1beta/openai/chat/completions`. To roll back, point the
Client back at `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`.

### Inspect failures

Every local rejection and every non-2xx Upstream response is persisted as a
`failure` Record with the raw response body:

```
uv run dsserver failures --config config-gemini.toml --limit 20
```

`--limit` defaults to 20. Failures are ignored by rendering, so Conversations
are unchanged.

Inspect any Record's token composition (role buckets, tool definitions,
function-call arguments, the echoed `reasoning` field, and the gap against
Google's Usage):

```
uv run dsserver inspect --config config-gemini.toml --ts 2026-11-28T23:46 --limit 1
uv run dsserver inspect --config config-gemini.toml --model flash --kind chat --limit 5
```

`--limit` defaults to 1. To see which ports are live, whether each process
predates the last commit (a common cause of "the fix is in the repo but not in
the running server"), and where its logs go:

```
uv run python scripts/status.py
```

## The web GUI

Open `http://<host>:8787/` in a browser. The same page lets you:

- **Browse and name Conversations.** Every Conversation is listed; give any of
  them a name and it becomes that Conversation's Markdown filename. The name is
  stored as a Record in the log, so it survives a rebuild and a restart, and
  rendering never overwrites it. Derived filenames start with the creation
  time in Beijing time down to the minute (`YYYY-MM-DD_HHMM`, e.g.
  `2026-11-27_1221-...`) and keep non-ASCII (e.g. Chinese) characters, so they
  stay readable and sort chronologically.
- **Preview a Conversation.** Click a Conversation (or its View button) to read
  its rendered content without leaving the page.
- **Count tokens for a file.** Drop or upload a `.md`, `.txt`, `.json`, or
  `.jsonl` file (or paste text) to estimate its token count against the Smart
  Zone. JSON/JSONL chat content is extracted by default; tick `Raw text` to
  count the file verbatim.
- **Convert EPUBs.** Drop EPUBs into `data/epub/inbox/`, or upload one, and
  convert them into e-reader-friendly copies in `data/epub/out/`.
- **Build an EPUB from Conversations.** Tick the Conversations you want and get a
  single EPUB of their contents.
- **Edit a work copy.** Generate an editable copy of selected Conversations, edit
  it as many times as you like, build an EPUB from it, then discard it. Editing a
  copy never touches the log or the rendered Conversations.
- **Download results.** Every EPUB in `data/epub/out/`, and any work copy, can be
  downloaded straight from the page.

Renaming and building only rewrite what they must: the log stays the single
source of truth, and everything on disk is derived and rebuildable.

## Rebuild the reading view

Markdown is derived from the JSONL log and can be regenerated at any time:

```
uv run dsserver render
```

## Token usage at a glance

Each rendered Conversation leads with the **latest turn's** context size, shown
against `smart_zone_tokens`:

```
**Prompt token:  74,000 prompt (49% of 150k)**
> 最新一轮上下文已用 49% 的 smart zone。
Total token: 89,000
```

A `⚠️` appears once the prompt reaches 80% of the budget. Every Turn header also
shows its own `N total tokens · N ms`. The same numbers are printed to the
server console as each Exchange is recorded.

## Count tokens for a file

The GUI's **Tokens** section estimates the DeepSeek token count for a `.md`,
`.txt`, `.json`, or `.jsonl` file, or for pasted text. It reports the token
count, characters, lines, bytes, and the percentage of `smart_zone_tokens`.

- `.md` and `.txt` files are counted verbatim.
- `.json` and `.jsonl` files are scanned for chat content: `messages`,
  `request.messages`, and assistant response content are concatenated and
  counted; records without chat content are skipped. Tick **Raw text** to count
  the whole file instead.
- Unknown extensions are counted as raw text with a warning. Use the
  **Encoding** field for non-UTF-8 files.
- The first run downloads DeepSeek's official offline tokenizer (about 6 MB) to
  `data/tokenizers/deepseek_v4/` and reuses it. Counting is local; file content
  never leaves the machine.
- The result is a content-only estimate; the Upstream's chat template adds a
  small overhead, so the authoritative number remains the API's `usage`.

## Where the data lives

- `data/exchanges.jsonl` — the append-only truth log, one Exchange per line (also
  holds Conversation rename Records)
- `data/exchanges.jsonl.cache.pkl` — derived parse cache that keeps startup fast;
  safe to delete, it is rebuilt on the next start (ADR 0006)
- `data/conversations/*.md` — the Markdown reading view
- `data/index.md` — the list of conversations
- `data/epub/inbox/` — EPUBs to convert (drop files here, or upload)
- `data/epub/work/` — editable work copies (owned by the EPUB pipeline)
- `data/epub/out/` — converted and built EPUBs
- `data/tokenizers/` — cached DeepSeek tokenizer (downloaded on first use)
- `data-gemini/exchanges.jsonl` — the Gemini instance's Facts Store (chat + failure Records)

## Home LAN setup

1. **Fixed LAN IP** — reserve a DHCP lease for the PC in your router, or assign a
   static IP, so the Client's base URL does not change.
2. **Windows firewall** — allow inbound TCP 8787 on the private network:

   ```powershell
   New-NetFirewallRule -DisplayName "DSServer" -Direction Inbound -Protocol TCP -LocalPort 8787 -Action Allow -Profile Private
   ```

3. **Autostart on login** — create a shortcut to
   `uv run dsserver` (working directory = this repo) in `shell:startup`, or
   register it with Task Scheduler.

## Going remote later

To use the Bridge from outside the home, put it behind a free
[Tailscale](https://tailscale.com/) network and expose it with
`tailscale serve`; no server code change is needed. See
`Tailscale 配置指南.md` for the setup steps.

The local Client (opencode on this PC) points straight at the Bridge:
`~/.config/opencode/opencode.json` → `baseURL = "http://127.0.0.1:8787"`.
Remote Clients use the Serve URL, e.g. `https://rog.tail6cd8d6.ts.net/`, with no
port. When a remote Client cannot connect, run
`uv run python scripts/check_remote.py`.

## Quick verification checklist

- [ ] `uv sync` succeeds and `.venv` is created
- [ ] `uv run dsserver` listens on port 8787
- [ ] `uv run dsserver serve --env test` listens on port 8789
- [ ] `POST /save` returns the latest user input + `saved · N tokens`, forwards
      nothing upstream, and appears in the Markdown
- [ ] The Tokens section counts an uploaded Markdown, text, JSON, or JSONL file
- [ ] A rendered Conversation shows the latest turn's `Prompt token` / `Total token`
      and the percentage at the top
- [ ] A phone app on the same Wi-Fi uses the Bridge once its base URL points at it
- [ ] After real phone use, `data/` holds records that render to Markdown
- [ ] `http://<host>:8787/` shows the Conversation list and allows renaming
- [ ] `uv run python scripts/check_remote.py` passes (Tailscale Running,
      Serve → 8787, HTTPS 200)
- [ ] An EPUB in `data/epub/inbox/` converts to a result in `data/epub/out/`
