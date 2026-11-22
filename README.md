# TURBO - free coding assistant

TURBO answers questions, explains code, and fixes bugs right in your files. It's free
and works **straight after `pip install`, with no account or API key**. A free 1-click
login makes it faster, and `/private` keeps everything on your own computer through
[Ollama](https://ollama.com).

```
pip install turbo-eden.xi
turbo
```

Use it from:
- **the terminal**: type `turbo` for an interactive chat (live Markdown, syntax-highlighted
  code, slash commands), or use `turbo ask`, `turbo explain`, `turbo fix` directly
- **VS Code**: *Ask AI*, *Explain Selection*, *Fix Selection* (with a diff you accept or reject)
- **TURBO Manager** (`/manage` in the chat): a built-in agent that checks your setup,
  speeds TURBO up, switches or downloads models and troubleshoots problems, and asks before
  changing anything

```
VS Code extension ──HTTP (127.0.0.1)──▶ turbo serve ─┐
terminal: turbo ask/fix ─────────────────────────────┼─▶ turbo_core ─▶ privacy guard ─▶ free model chain
                                                     │                                  (cloud services,
                                                     │                                   then local Ollama)
                                                     └── conversation memory (this session only)
```

## Install

You need **Python 3.10+** (Windows, macOS or Linux). Then `pip install turbo-eden.xi`
(or `pipx install turbo-eden.xi`, see step 2) and type `turbo`.

The first time, TURBO asks one question (only once, ever):

```
How would you like to use TURBO? You only choose this once.

  1. Start now - no login              free, nothing to set up
     Good for questions, explaining code and everyday fixes.

  2. Log in - faster, for heavy work   free account, one click in your browser
     Faster answers and higher limits for big files, long fixes and building projects.
```

Pick **1** to start right away. If you later do something heavy (a big file, a long
repair, building a project), TURBO suggests `/login` once, and you can log in then.
Pick **2** and your browser opens for a free sign-in; if it doesn't work out, TURBO
simply continues without a login.

More options, any time:
- `turbo login` (or `/login` in the chat): a free OpenRouter account in **one click**. Your
  browser opens, you click *Authorize*, and the key is saved for you. No copying keys.
- `turbo connect groq` (or `/connect`): add a free Groq key. Groq is the fastest
  (about 1-3 seconds an answer) with about 1,000 requests a day per model.
- `turbo connect gemini`: an optional Google Gemini key, used only for very large prompts.
- **Local Ollama** (step 1 below): fully private and offline, but the models need
  1-3 GB of RAM. Used by `/private`, and as the last fallback.

**Never add a credit card or payment method** to any of these accounts. Without one there
is nothing to charge, and TURBO only uses free models.

### The free model chain

TURBO sends each request to the first free service that's available:

| # | Service | Needs | Notes |
|---|---|---|---|
| 1 | Groq | free key (`turbo connect groq`) | fastest |
| 2 | OpenRouter | free 1-click login (`turbo login`) | model `openrouter/free`: free models only |
| 3 | Google Gemini | free key (optional, off by default) | only if you connect it; takes very large prompts |
| 4 | Kilo | nothing | about 200 requests an hour |
| 5 | Ollama on your computer | Ollama installed | private; picks `qwen2.5-coder:1.5b` when under 4 GB RAM is free, else `:3b` (`ollama_model` in config to choose) |

Services you haven't connected are skipped. `/status` shows the chain, which service is
answering, your keys (masked) and free RAM.

**When a service is busy** (free limit reached, a server error or a timeout), TURBO
**asks you first**, with estimated times. It never switches silently:

```
⚠ Groq (qwen/qwen3.8-27b) reached its free limit (resets in about 40s).
  1. Continue now with OpenRouter (openrouter/free)                               ~3s to finish
  2. Continue now with Kilo (kilo-auto/free) - free, no login; may log prompts    ~6s to finish
  3. Continue now with qwen2.5-coder:3b on this computer (...)                    ~25s to finish
  4. Wait for Groq                                                                ~43s to finish
  5. Cancel
Continue? Choose 1-5 [1]:
```

Your choice lasts until the first service is free again. If nothing is left, TURBO
suggests `/login` or `/connect`, which have their own free limits.

### Privacy

- **Secrets and personal details are hidden before anything leaves your computer.**
  API keys (`sk-...`, `sk-or-v1-...`, `gsk_...`, `AIza...`, `AKIA...`, GitHub and Slack
  tokens, private keys), `KEY` / `SECRET` / `TOKEN` / `PASSWORD` values, emails, IP
  addresses, internal host names and your home-folder path are swapped for placeholders
  like `REDACTED_SECRET_1`. The real values stay on your computer and are put back into
  the answer as it arrives, so fixes still contain your real code.
- **`.turboignore`**: files that are never sent to a cloud model, written like
  `.gitignore` (in your project or `~/.turbo/`). `.env`, `*.pem`, `*.key`, `id_rsa*`,
  `credentials.json`, `secrets/` and similar are always blocked.
- **`/private`**: everything runs in local Ollama and nothing is sent anywhere.
  `/private on --save` keeps it on.
- The no-login service (Kilo) may log prompts and use them to improve
  their models. Your code itself (logic, names, comments) is still visible to the service
  answering. Use `/private` for code that must not leave your computer.
- Encryption can't hide code from a model, which has to read it. HTTPS protects the trip.
- Proxies: TURBO uses `HTTPS_PROXY` / `HTTP_PROXY`, or `proxy` in `~/.turbo/config.json`.

Keys from `/login` and `/connect` are saved in `~/.turbo/config.json` (private to your
user; `chmod 600` on macOS/Linux). The environment variables `OPENROUTER_API_KEY`,
`GROQ_API_KEY` and `GEMINI_API_KEY` override the file.

### Free cloud mode with one provider (`turbo setup`)

`turbo setup` is the older way to pick one provider (it goes first in the chain), or to
switch to **local Ollama only**. It walks you through it:
1. Sign up for a free API key (the wizard shows the link, e.g. https://console.groq.com/keys).
   **Don't add a credit card or payment method.** Without one there is nothing to charge.
2. Paste the key. It's checked, saved only on your computer in `~/.turbo/.env`, and never
   shown or sent anywhere except to that provider.
3. TURBO picks free models automatically and runs a test request.

TURBO only ever uses free models (on OpenRouter, only free ones). Nothing
gets billed. Switch back to local any time with `turbo setup` → *Local Ollama*.

**Conversation memory:** TURBO remembers the conversation only while it's running, so
follow-ups work, but it is kept in memory and never saved to disk. Close TURBO (or the
terminal) and it's gone. Set `TURBO_SAVE_HISTORY=1` if you'd rather keep history between
sessions.

1. *(Optional: for `/private` and offline use)* **Install Ollama** from https://ollama.com and start it. Then download the two default
   models (about 4 GB in total, one time only):
   ```
   ollama pull qwen2.5-coder:3b
   ollama pull llama3.2:3b
   ```
   Low on RAM? `ollama pull qwen2.5-coder:1.5b` (1 GB) is used automatically when less than
   4 GB is free.
   `qwen2.5-coder:3b` handles explain/fix and `llama3.2:3b` answers plain questions. Both are
   small and fast enough for a laptop without a GPU. With a good GPU, `qwen2.5-coder:7b`
   finds bugs better: switch with `/model code qwen2.5-coder:7b --save`.

2. **Install TURBO** with [pipx](https://pipx.pypa.io), which puts the `turbo` command
   on your PATH in its own isolated environment:
   ```
   pip install --user pipx
   python -m pipx ensurepath        # then open a new terminal
   pipx install turbo-eden.xi
   ```
   Without pipx: `pip install turbo-eden.xi`. The package is called **turbo-eden.xi**; the command
   it installs is `turbo`. For the very latest version from GitHub:
   `pipx install git+https://github.com/barikajb/turbo-ai`

3. **Check everything is ready**:
   ```
   turbo doctor
   ```
   It shows the free model chain, which keys are set (masked), and whether local Ollama
   is ready. It makes no model requests, so it doesn't use up any free allowance.

4. **Start chatting**: type `turbo`.

To update later: `pipx upgrade turbo-eden.xi`. To remove: `pipx uninstall turbo-eden.xi`.

### Settings

Everything has a default. The easy way to change models is `/model ... --save` in the
chat, or ask `/manage`. To change other settings, create `~/.turbo/.env` (on Windows,
`C:\Users\<you>\.turbo\.env`) using [`.env.example`](.env.example) as a template, for example:
```
TURBO_CODE_MODEL=qwen2.5-coder:7b
TURBO_MAX_TOKENS=2000
```
Real environment variables override the file. `~/.turbo` also holds your conversation
history (`turbo.db`). Set `TURBO_HOME` to use a different folder.

### Developing TURBO (from a clone)

```
git clone https://github.com/barikajb/turbo-ai
cd turbo-ai
python -m venv .venv
.venv\Scripts\python -m pip install -e .        # macOS/Linux: .venv/bin/python
```
`pip install -e .` installs the `turbo` command from your clone, so edits take effect
immediately. On Windows you can instead add the clone to your PATH and use `turbo.cmd`.

## Terminal chat

Type `turbo`. You get a status line (the free services in use, free RAM), then a prompt. Answers
stream in live as formatted Markdown with highlighted code. A spinner shows until the
first word, so you can always tell it's working.

| Command | What it does |
|---|---|
| `/help` | commands and keys |
| `/clear` | forget the conversation and clear the screen |
| `/model` | show models · `/model NAME` switch both · `/model code NAME` or `/model chat NAME` switch one · add `--save` to keep it. Offers to download a model you don't have. |
| `/models` | the free model chain (or, in local-only mode, installed models and CPU/GPU) |
| `/file PATH [LINES]` | share a file (or lines `10-40`) with your next question; TURBO can then edit it |
| `/paste` | paste a block of code, end with `/end` |
| `/status` | which free service is answering, the chain, keys (masked), free limits, RAM |
| `/login` | free 1-click OpenRouter sign-in (opens your browser) |
| `/connect` | add a free Groq key, or an optional Gemini key (hidden input, checked before saving) |
| `/private` | private mode on/off: only local Ollama, nothing sent anywhere (`--save` to keep it) |
| `/undo` | put back the files TURBO last changed, exactly as they were |
| `/manage TASK` | ask TURBO Manager (see below) |
| `/build NAME ...` · `/new NAME ...` | build a project on disk (see *Build mode*) |
| `/auto` | build without `[Y/n]` questions |
| `/exit` | quit |

| Key | |
|---|---|
| Enter / Alt+Enter | send / new line |
| Ctrl+C | stop the answer · clear the line · twice to quit |
| Ctrl+L | clear the screen |
| Up / Down | previous messages (this session only) |
| Tab | complete a `/command` |

`turbo --plain` gives simple text output (also used automatically when output is piped).

## Fixing code in your files

Paste an error, or share a file with `/file`, and ask. TURBO changes the file for you,
precisely and with your OK:

1. **Context first.** When you paste a Python or JavaScript/TypeScript error, TURBO finds
   the files and line numbers in it and attaches the 40 lines around each one (numbered,
   `12 | code`) plus a short project tree, so the model sees the code straight away.
2. **Targeted edits.** The model answers with small `SEARCH` / `REPLACE` blocks (a few
   exact lines and what they become), not whole rewritten files.
3. **Exact matching.** Each `SEARCH` must match exactly one place in the file. If it
   matches nowhere or in several places, the model is shown the real lines and corrects
   itself.
4. **You decide.** You see the diff and answer `[Y/n]`. The file is snapshotted first, so
   `/undo` puts it back exactly.
5. **Checked.** After writing, TURBO runs a quick check (`python -m py_compile`, or
   `npx tsc --noEmit` for TypeScript projects with a `tsconfig.json`). If it fails, the
   error goes back to the model to repair.

To protect your free limits, a repair uses at most **8 model calls** per request and
**3 repair attempts** after a failed check. Files outside the current folder, and files
on the never-send list, are never edited.

## Build mode: describe it, TURBO writes it

Describe an app or script in plain English and TURBO creates the whole project on disk,
checks it runs, and fixes what fails:

```
/build todo-app a Flask to-do list with SQLite and a simple HTML page
/build todo-app add a "delete" button          # keep working on the same project
/new scraper a script that saves a web page's headlines to CSV
```

Or just ask in the chat ("create a new Flask app in ./my-app") and TURBO offers to build
it. From any terminal: `turbo build my-app "what to build"`.

```
◆ TURBO build · ./temp-converter
  ✔ Created convert.py (67 lines)
  ✔ Created convert_cli.py (48 lines)
  ✔ Created test_convert.py (62 lines)
? Run: python -m unittest test_convert.py [Y/n]
  ✔ Ran python -m unittest test_convert.py (exit 0)
```

- **Everything stays in the project folder** (`./todo-app` above). Paths outside it are refused.
- **It asks `[Y/n]`** before running a command or overwriting a file that already existed.
  `/auto` turns that off for hands-free multi-file builds (`/auto` again to turn it back on).
  In `/auto`, if a free limit is reached, TURBO continues on the next free cloud model by
  itself and says so. It never switches to local Ollama on its own.
- **Commands** run inside the project folder and are stopped after 90 seconds, so builds
  check code with tests or quick runs, not servers. Clearly destructive commands (formatting
  drives, deleting outside the project, piping downloads into a shell) are always refused,
  even in `/auto`.
- **Stays within free limits:** once a file is saved, its full text isn't re-sent with every
  step (the model reads it again when needed).
- **Honest summaries:** if the final summary mentions a file that doesn't exist, TURBO
  points that out.
- Uses your code model (Groq `qwen3.8-27b` in cloud mode, `qwen2.5-coder:3b` locally). The
  model writes the code, so **read it before you rely on it**, especially anything that
  deletes files, handles passwords or talks to the internet.

## TURBO Manager

`/manage` in the chat, or `turbo manage "..."` in any terminal:

```
/manage it's too slow
/manage check my setup
/manage download a faster coding model
/manage fix a dependency issue
/manage why does turbo crash when I start it?
```

- It **looks** freely: Ollama status, installed and loaded models (and how much of each is
  on the GPU or spilling to CPU), RAM, CPU, versions, and TURBO's own files.
- It **asks first** for every change: switching, downloading or unloading a model, changing
  a setting, editing a file (you see the diff), or running a command (you see the exact
  command). Nothing happens unless you answer `y`.
- "Too slow" and "check my setup" use built-in playbooks: they take a few seconds and give
  the same correct result every time. Other requests go to the model with tools, which
  takes about a minute on a CPU and, being a small model, can make mistakes. Read what it
  proposes before you say yes.
- File access is limited to TURBO's own folders. `credentials.json`, `token.json` and
  `.git` are off limits.

## Speed

On a computer without a GPU Ollama can use, the model runs on the CPU, so the main levers are:
1. **Small models.** The defaults are 3B. On one CPU-only laptop, a bug fix took 14s with
   `qwen2.5-coder:3b` against 43s with `7b`. `/manage it's too slow` switches for you.
2. **Free RAM.** With less than ~2.5 GB free, loading a model can swap to disk and stall.
   `/status` warns you.
3. **TURBO's defaults already help:** the model stays loaded for 30 minutes
   (`TURBO_KEEP_ALIVE`), the context window starts small (4096) and grows only for big
   files, answers are capped at 1200 tokens (`TURBO_MAX_TOKENS`), and the chat model is
   loaded in the background as soon as `turbo` starts.

## One-off commands

```
turbo ask "What's the difference between a list and a tuple?"
turbo ask "What does this do?" -f app.py -l 10-30
turbo explain app.py -l 10-30
turbo explain app.py -q "Why is this slow?"
turbo fix app.py -l 10-30                       # explanation + colored diff, file untouched
turbo fix app.py -l 10-30 -m "crashes on empty list"
turbo fix app.py -l 10-30 --apply               # asks y/N, then writes
type app.py | turbo fix -                       # from stdin
turbo reset                                     # forget the conversation
turbo doctor                                    # check Ollama, models, port
turbo manage "it's too slow"                    # TURBO Manager without opening the chat
```

Follow-ups remember the conversation: run `turbo fix ...`, then
`turbo ask "why was that wrong?"`. Use `-s NAME` for separate conversations
(the default is `cli`). Diffs can be saved and applied with `git apply`.

Answers stream in word by word as the model writes them. For `fix`, the
explanation streams and the diff is shown when the model finishes. Use
`turbo --no-stream ...` to print answers all at once.

Exit codes: `0` ok, `1` model/Ollama error, `2` bad input.

## VS Code

1. **Start the server** (keep it running):
   ```
   turbo serve
   ```
   Or in VS Code run **TURBO: Start Server**, which runs `turbo serve` in a terminal.

2. **Install the extension**. Build it from a clone of this repo (no Node.js needed):
   ```
   python scripts/build_vsix.py
   code --install-extension dist/turbo-ai-local-0.5.0.vsix --force
   ```
   Then reload VS Code (*Developer: Reload Window*).

3. **Use it**: select code, then right-click, or use the Command Palette or a shortcut:

   | Command | Shortcut | |
   |---|---|---|
   | TURBO: Ask AI | `Ctrl+Alt+A` | Ask anything. A selection is attached as context. |
   | TURBO: Explain Selection | `Ctrl+Alt+E` | Explains the selection (or the whole file). |
   | TURBO: Fix Selection | `Ctrl+Alt+F` | Explains the bug and opens a diff. Click ✓ to accept or ✕ to reject. `Ctrl+Z` undoes. |
   | TURBO: Reset Conversation | | Clears this workspace's history. |

   Answers appear in the **TURBO** side panel. The status bar item shows
   whether the server is reachable.

Settings (`Ctrl+,`, search "turbo"): `turbo.serverUrl`, `turbo.token`,
`turbo.projectPath`, `turbo.contextLines`, `turbo.requestTimeoutSeconds`.

## How fixes work

The model is asked for an explanation plus the **complete corrected code**.
TURBO then builds the unified diff itself with Python's `difflib`, so the
diff is always valid and applies cleanly, even with small models that write
bad diffs by hand. Indentation, CRLF line endings and the trailing newline of
the selection are preserved, and hunk line numbers match the real file. If the
model's answer looks truncated, you get a warning.

Small local models can still be wrong. **Read the diff before accepting.**

## Tests

```
.venv\Scripts\python -m unittest discover -s tests -t .
```

Extension helpers (uses VS Code's bundled Node, no install needed):
```
set ELECTRON_RUN_AS_NODE=1
"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe" --test vscode-extension\test\lib.test.js
```

The `test_*.py` files in the project root are older hands-on scripts (microphone,
voice, Google Drive). They are not part of the test suite.

## Server API

`turbo serve` listens on `127.0.0.1:8765` and only accepts requests from local
programs. Web pages are refused. Set `TURBO_TOKEN` to also require an
`X-Turbo-Token` header.

| Endpoint | Body |
|---|---|
| `GET /health` | - |
| `POST /ask` | `{question, session_id?, context?, language?}` → `{answer}` |
| `POST /explain` | `{code, filename?, language?, question?, context?, session_id?}` → `{answer}` |
| `POST /fix` | `{code, filename?, language?, instruction?, context?, session_id?, start_line?}` → `{explanation, diff, fixed_code, changed, warnings}` |
| `POST /reset` | `{session_id?}` → `{cleared}` |

## Troubleshooting

- **"Local Ollama isn't available"**: start the Ollama app, or run `ollama serve`. Or turn off `/private`, or `/login`.
- **A free service is busy**: pick another one from the list TURBO shows, or `/login` / `/connect` for your own free limits.
- **"free limit was reached"** (cloud): wait for the time shown, or `/model` to another model (limits are per model).
- **"rejected the API key"** (cloud): run `turbo setup` and paste the key again.
- **"Model ... is not installed"**: run the `ollama pull ...` command shown.
- **VS Code says the server isn't running**: run `turbo serve`, or click *Start Server*.
- **Slow answers or a long "Thinking..."**: run `/status` or `/manage it's too slow`.
  The usual causes are a big model on CPU or too little free RAM (see *Speed*).
- **Anything else**: `turbo doctor`, or `/manage check my setup`.
- **Port in use**: set `TURBO_PORT` and the matching `turbo.serverUrl`.

## Project layout

```
turbo_core/cli.py        the `turbo` command (turbo.py / turbo.cmd run it from a clone)
pyproject.toml           packaging (pip/pipx install)
turbo_core/ui.py         interactive chat (rich + prompt_toolkit)
turbo_core/manager.py    TURBO Manager agent, tools and playbooks
turbo_core/builder.py    build mode (write_file, read_file, list_directory, run_shell_command)
turbo_core/router.py     free model chain (ModelRouter): tiers, ask-before-switching, local RAM-aware fallback
turbo_core/privacy.py    secret/personal-detail redaction and .turboignore
turbo_core/coder.py      SEARCH/REPLACE edits, /undo, traceback pre-loading, checks
turbo_core/auth.py       `turbo login` (OpenRouter OAuth PKCE) and `/connect`
turbo_core/fallback.py   the "what next?" question (Decision, Option) and single-provider fallback
turbo_core/system.py     status snapshot and speed tips
turbo_core/cloud.py      free cloud providers (Groq, Gemini, OpenRouter)
turbo_core/setup.py      `turbo setup` wizard
turbo_core/              config, Ollama client, prompts, diffing, history, assistant, server
vscode-extension/        VS Code extension (plain JavaScript)
scripts/build_vsix.py    packages the extension
tests/                   unittest suite (mocked Ollama)
turbo_voice.py etc.      original voice assistant (unchanged)
```

## License

MIT. See [LICENSE](LICENSE).
