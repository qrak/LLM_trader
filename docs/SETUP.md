# Setup

## Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **Python** | 3.13 | 3.13+ |
| **RAM** | 4 GB | 8+ GB |
| **Disk** | 2 GB | 8+ GB (a fresh environment measures ≈1.6 GB with `--no-compile`, the embedding model ≈0.5 GB and the Playwright browser builds ≈0.7 GB; logs and trade data grow with runtime) |
| **CPU** | 2 cores | 4+ cores |
| **GPU** | Not required | Not required — embeddings run on CPU |
| **OS** | Windows 10+, Linux (x86-64 or aarch64), macOS | Linux |
| **Internet** | Required (API calls) | Required |

Python 3.12 or older will fail at import: the code uses 3.13 syntax and `asyncio` APIs.

The StockTwits sentiment source (`[social_sentiment] enabled = true`) fetches through `curl_cffi` with Chrome
impersonation, because Cloudflare answers plain curl and Python TLS stacks with `403 "Just a moment..."` at times.
It is an ordinary `requirements.txt` package with wheels for Windows, Linux (x86-64 and aarch64) and macOS; no
system binary is needed.

## Quick start

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
python -m venv .venv && source .venv/bin/activate  # or .venv\Scripts\Activate.ps1 on Windows
pip install --no-compile -r requirements.txt -r requirements-torch.txt -c constraints.txt
python -m playwright install chromium  # browser for the dashboard chart renderer
for f in config/*.ini.example; do cp "$f" "${f%.example}"; done  # tracked templates; edit provider if needed
cp keys.env.example keys.env  # optional; alternatively set your selected provider key in the OS environment
python start.py               # dashboard at http://localhost:8000
```

`constraints.txt` carries the version floors and compatibility caps for packages that only
arrive as dependencies; always install with `-c constraints.txt` (see `CONTRIBUTING.md`).

`--no-compile` is deliberate: pip skips the eager bytecode pass, so the environment is ~300 MB
smaller at rest, and the modules the bot imports are compiled on the first import instead. Expect a
slower first start after an install; every later start reuses that bytecode. The platform launchers
and `scripts/run_all_tests.sh` pass the same flag.

Development and the optional MCP server install from their own files:
`pip install -r requirements-dev.txt` (pytest, ruff, pyright) and
`pip install -r requirements-mcp.txt` (read-only trade-history MCP server; not needed by the bot).
The chart renderer uses Playwright's Chromium build, which is not a pip package. Every launcher
installs it — the Windows one before the Python dependencies (so its first attempt can fail in a
fresh environment), the Linux and macOS ones after that step — and a failed download warns instead
of aborting the start, so the bot runs with chart images missing until the next start. A hand-started
`python start.py` still needs the explicit `python -m playwright install chromium`.

The first run provisions ChromaDB, the CoinGecko cache and the news database, and downloads the
embedding model — expect a few minutes before the first analysis appears.

## Platform scripts

| Script | Purpose |
|--------|---------|
| `scripts/start_script_main.ps1` | Start the bot (Windows) |
| `scripts/start_script_main_linux.sh` | Start the bot (Linux) |
| `scripts/start_script_main_macos.sh` | Start the bot (macOS) |
| `scripts/run_all_tests.sh` | Run the full test suite in `.venv` |
| `scripts/query_trade_history.py` | CLI utility to inspect the SQLite trade history |
| `scripts/cost_report.py` | Gross vs net P&L after recorded LLM inference cost |
| `scripts/results_report.py` | Full ledger + inference cost + buy-and-hold benchmark (source of the README Results section) |

Unless dependency installation is skipped, each launcher runs `scripts/check_requirements.py`,
which checks `requirements.txt` and — only when `[embedding] backend = torch` — `requirements-torch.txt`.
If that check finds a mismatch or fails, the launcher invokes pip with the same files (it asks the
checker for the extra ones with `--extra-files`), passing `constraints.txt` when present; the
quick-start install above applies the constraints explicitly. The split exists so a host on the onnx
backend installs neither torch nor sentence-transformers: `requirements-torch.txt` is the only place
they appear.

## ARM (aarch64) Linux

No code path reads the CPU architecture: the only platform branches are `sys.platform` in
`src/utils/keyboard_handler.py` and `src/utils/graceful_shutdown_manager.py`, plus the event-loop
policy in `start.py`, and each one falls through to a working POSIX path. The install is the same
command as everywhere else — every native dependency pinned here publishes a `cp313` manylinux
aarch64 wheel (torch, numba and llvmlite, numpy, pandas, chromadb, tokenizers, onnxruntime,
tiktoken, aiohttp, pydantic-core, Pillow, grpcio, protobuf, greenlet, playwright) and Playwright
ships its aarch64 driver wheel beside the arm64 Chromium build, so a 64-bit ARM host needs no
compiler. A 32-bit (armhf) userland has none of those wheels and is not supported.

- **Python 3.13** is the one prerequisite a distribution may not ship. `uv python install 3.13`
  provides an aarch64 build from python-build-standalone.
- **torch from PyPI is the CUDA build, even here** (measured `2.14.1+cu130` on aarch64, where no GPU
  can use it). Install the CPU build first, as CI does, and the resolver then sees `torch` satisfied:
  `pip install --index-url https://download.pytorch.org/whl/cpu "torch~=2.14.0"`. The index publishes
  `torch-2.14.1+cpu-cp313-cp313-manylinux_2_28_aarch64.whl`, and skipping this step is what turns a
  ~1.6 GB environment into a 6.4 GB one.
- **Chromium's system libraries are not a pip package**: run
  `sudo python -m playwright install-deps chromium` once, with root, and the launcher's own browser
  download then works. The launcher never calls it, because a start must not need root.
- **The first analysis cycle compiles the numba kernels**: 116 `@njit(cache=True)` functions under
  `src/indicators/` and `src/analyzer/pattern_engine/` are compiled on first use and cached in
  `__pycache__` after that. A read-only checkout, or `PYTHONDONTWRITEBYTECODE=1`, makes every start
  pay that compile again.
- **Do not point the bot at an embedding model of a different width.** `VectorMemoryService`
  re-creates a collection whose stored vectors do not match the new dimension, so a model swap
  deletes the closed-trade memory instead of migrating it.
- **A weak CPU pays for the imports, not for the model.** On the phone-class host `import torch`
  costs 8.5 s warm (15.1 s right after a reboot) and `import sentence_transformers` 17.8 s warm
  (46.5 s cold), while loading the bge weights takes 4.9 s. Compiling bytecode is not a lever: the
  `uv` install ships no `.pyc` and `compileall` changed the imports by less than a second. The lever
  is `[embedding] backend = onnx` in `config/models.ini`: run `scripts/prepare_embedding_onnx.py`
  once, then the process loads `onnxruntime` + `tokenizers` in about 0.5 s and needs no torch at
  all (the same script refuses a backend whose vectors drift from torch below cosine 0.9999).
- **8 GB is the comfortable size.** On a 4 GB board add a swap file before the first start: the
  minimum in the table above covers the process, not the first Chromium render.
- **24/7**: copy `scripts/systemd/llm-trader.service` into `/etc/systemd/system/`, set its
  `WorkingDirectory`, `ExecStart` and `User`, then `systemctl enable --now llm-trader`. It runs the
  launcher, so the desk's **Restart bot** button and the exit-42 reload keep working, and a stop
  shuts the bot down gracefully without a confirmation prompt: a signal never asks, because the
  question went through `input()` and blocked the event loop whenever stdin was a terminal with
  nobody at it. The console `Ctrl+C` path keeps its dialog.

Measured on an 8-core Snapdragon 888 phone (Android 14, Termux + proot Debian 13, Python 3.13.18
from `uv`): the full install is 6.4 GB and took 5 minutes, `pytest tests -q -m "not integration"`
runs the whole suite in roughly 344 s (3,551 tests at that measurement, 3,601 now), and a pair resolved through `ExchangeManager` returns 999 4h candles
plus 82 indicator series in 32 s with the numba JIT included. Two things that run bites on: the
distribution shipped Python 3.14, so the 3.13 came from `uv`; and pytest has to run as a non-root
user (`proot-distro login -u <user>`), because three tests assert that a read-only file rejects a
write and root ignores file permissions.

## Runtime controls

| Key | Action |
|-----|--------|
| `a` | Force analysis — run an immediate market check |
| `h` | Help — show available commands |
| `q` | Quit — graceful shutdown with state preservation |
| `Shift+R` | In-place reload (relaunches `start.py` through the launcher) |

`Shift+R` only works when the process was started by one of the platform launchers: they export
`LLM_TRADER_RELOAD_SUPPORTED=1` and restart the bot when it exits with code `42`. The settings desk's
**Restart bot** button requests the same reload over HTTP, so it is unavailable when the bot was
started by hand.

A second start while the bot is running exits with code `3` (another instance holds the lock). The
Windows launcher stops on that code instead of counting it as a crash and retrying.

Startup does not require a reachable exchange. When no configured exchange answers (DNS or network
outage), the bot stays up, logs the reason and retries with a growing delay (30 s up to 5 min), then
continues normally once the market is tradable. If the markets load but the configured pair is not
listed on any exchange, that is a configuration error: the bot logs it and does not start trading. Market-data fetches inside a cycle retry 5 times
over ~75 s and then fail that cycle instead of hanging it. A crash (non-zero exit) makes the Windows
launcher relaunch the bot up to 5 consecutive times, 60 s apart; `q` / `Ctrl+C` still exit without a
restart.

## Secrets

Secrets come from **OS / service environment variables (recommended)** or an optional `keys.env`
in the repository root; process variables take precedence, including explicitly empty values.
Both sources are read at startup, so restart after changes (on Windows, reopen the launcher
terminal after editing persistent variables). Environment variables are not encrypted — keep them
out of logs and shell history. `keys.env.example` lists every variable.

Only the selected provider needs its key. OpenRouter-hosted Google or DeepSeek models use **only
`OPENROUTER_API_KEY`**, not the direct-vendor keys. `provider = custom` against a local server
needs no key at all.

The local settings desk (`http://localhost:8000/admin/`) writes `keys.env` without ever displaying a
stored value. It is reachable from the machine itself and from WireGuard peers
(`http://10.0.0.1:8000/admin/`), never from the plain LAN or the tunnel, and every change needs a
restart. Process environment variables still take precedence over the file.

## Local settings desk

While the bot runs, open `http://localhost:8000/admin/` on the same machine:

- **Settings** edits every key present in the four `config/*.ini` files, with the files' own comments as help.
  The candidate is validated with the loader before an atomic write; a stale file returns `409`.
- **API keys** shows only whether a key is set and where it comes from; values never reach the page.
- **Documentation** renders `docs/README.md`, the setup/configuration/features/state-machine pages,
  this project's README and `CONTRIBUTING.md`.

The desk requires a loopback or WireGuard client (`10.0.0.0/24`), a `Host` that is local, in the peer
network or the machine name, and, when present, a same-origin `Origin`; LAN-only, tunnel and foreign
requests get `403`. There is no login or session. Every key is `restart`-scoped: click
**Restart bot** in the desk (it polls until the bot is back), or press `Shift+R` in the bot console,
and check the `Effective configuration: ...` startup line. Full contract and troubleshooting:
[SETTINGS_PANEL.md](SETTINGS_PANEL.md).

| Variable | Required | For |
|----------|----------|-----|
| `GOOGLE_STUDIO_API_KEY` | Only for `googleai` | Google AI Studio provider |
| `OPENROUTER_API_KEY` | Only for `openrouter` | Every model served through OpenRouter |
| `DEEPSEEK_API_KEY` | Only for `deepseek` | DeepSeek official API |
| `OPENCODE_API_KEY` | Only for `opencode` | OpenCode Go subscription (or Console credits — the same key, the endpoint comes from `opencode_base_url`) |
| `COMMANDCODE_API_KEY` | Only for `commandcode` | Command Code GOAT subscription; the same key authenticates the CLI and the Provider API at `commandcode_base_url` |
| `META_AI_API_KEY` | Only for `meta` | Meta Model API key from the dashboard, format `LLM_...`; sent as `Authorization: Bearer` |
| `CUSTOM_API_KEY` | Only for a `custom` endpoint that requires a key | Sent as `Authorization: Bearer` (openai protocol) or `x-api-key` (anthropic protocol) |
| `BOT_TOKEN_DISCORD` | If used | Discord notifications |
| `MAIN_CHANNEL_ID` | If used | Discord notification channel |
| `COINGECKO_API_KEY` | No | Market metrics (rate-limit boost) |
| `HF_TOKEN` | No | HuggingFace model download |

## Running the tests

```bash
python -m pytest tests -q
python -m pytest tests/domain_trading -q  # one area
ruff check src scripts start.py
pyright src start.py
python scripts/check_dead_symbols.py
python scripts/check_comment_policy.py
```

On Windows the default temp directory can deny `tmp_path`; pass `--basetemp=C:\Users\Public\_pytest`
if collection fails on permissions.

## The website

The site (`qrak.org`) is not part of this repository any more. It lives in
[qrak/semantic-signal-site](https://github.com/qrak/semantic-signal-site) and is deployed from there
to Cloudflare Pages (`semantic-signal-landing`, direct upload). The dashboard serves no copy of it:
`/story` answers `301` to `https://qrak.org/story/` (`src/dashboard/server.py`).
