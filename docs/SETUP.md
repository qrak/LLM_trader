# Setup

## Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **Python** | 3.13.x | 3.13.x (other versions are not supported by the installer) |
| **RAM** | 4 GB | 8+ GB |
| **Disk** | 2 GB | 6+ GB (Python environment, Playwright browser builds, logs and trade data) |
| **CPU** | 2 cores | 4+ cores |
| **GPU** | Not required | Not required — trade memory is ranked by declared entry conditions on CPU, with no embedding model |
| **OS** | Windows x64 10/11, Linux glibc x86-64/aarch64, macOS x86-64/arm64 | Linux or Windows; the installer CI matrix also targets Linux ARM64 and both macOS architectures |
| **Internet** | Required (API calls) | Required |

Python 3.12 or older will fail at import: the code uses 3.13 syntax and `asyncio` APIs. Python 3.14 is not the supported runtime either; the installer looks specifically for CPython 3.13.

The installer workflow runs a clean, forced-`uv` bootstrap on Ubuntu x86-64, Ubuntu 24.04 ARM64, Windows x64,
macOS 15 Apple Silicon and macOS 15 Intel. It installs without a browser, checks the generated paper/loopback
settings, proves that `torch` was not pulled in and runs the installer tests. Treat the ARM64/macOS rows as
verified only once that workflow is green on the pushed commit.

The experimental StockTwits sentiment source (disabled in the template; set `[social_sentiment] enabled = true` to opt in) fetches through `curl_cffi` with Chrome
impersonation, because Cloudflare answers plain curl and Python TLS stacks with `403 "Just a moment..."` at times.
It is an ordinary `requirements.txt` package with wheels for Windows, Linux (x86-64 and aarch64) and macOS; no
system binary is needed.

## Quick start

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
sh install.sh         # Linux/macOS; on Windows run install.cmd
```

The installer runs in place, installs only project-local files and does not require Docker or admin rights. It
detects Windows, Linux, WSL, macOS, native Android/Termux and Debian inside proot, shows the CPU, architecture,
cores, instruction-set features and RAM, and stops before writing on unsupported systems. Native Android is not
supported: the message explains how to install Debian with `proot-distro` in Termux, then run the installer inside
that Debian as a normal user. The proot profile skips Chromium; it does not promise chart images.
If a 64-bit CPython 3.13 is already available, the bootstrap reuses it for the new `.venv`; otherwise it downloads
pinned `uv` and installs a private CPython 3.13 under `.installer/`. Set `LLM_TRADER_FORCE_UV=1` to always exercise
that private bootstrap path, or point `LLM_TRADER_PYTHON` at an explicit 3.13 interpreter.

For a new installation the installer asks for the global default AI provider and its model, then edits the market
table row by row: each "Row N" prompt takes a pair, timeframe, exchange (`auto` or an id from `[exchanges] supported`)
and provider (`default` or an `[ai_providers]` name). Enter keeps the shown default, `-` as the pair removes an
existing row, and `y` at "Add another row?" appends one. Rows are paired by index, never a cross product. Every
provider used by the table (the global default plus explicit row providers) gets its own model question and, when
the key is missing, one hidden key question. No embedding model is downloaded or configured: closed trades are
stored in ChromaDB as records and ranked at prompt time by declared entry-condition match, evidence and recency.

Non-interactive flags `--crypto-pairs`, `--timeframes`, `--pair-exchanges` and `--pair-providers` take
comma-separated lists validated by the same `MarketTable` parser as the bot, and all four keys are written together.
A list whose length differs from `crypto_pairs` is rejected; `--yes` never guesses or accepts a partial list, and
nothing is written on error. Omitted flags keep the existing configuration (or the template on a fresh install).
Several rows always stay in paper mode (`executor_api.enabled = false`). The old `--pair` and `--timeframe`
flags are removed.

`--check` prints detection, the market mapping table (row, pair, timeframe, exchange, provider, analyses per day)
with the total analyses per day, and each used provider's API key status (`available` or `missing`) without
writing. `--configure` is explicit reconfiguration with backups of changed config files; it shows the current rows
and keeps every row left unchanged. A running bot is reported, never stopped or restarted. Secrets are read hidden
and written only to gitignored `keys.env` with owner-only permissions; keys are never printed. An existing process
environment variable wins. Default settings are paper trading (`executor_api.enabled = false`) and loopback
dashboard (`127.0.0.1`).

Choosing `provider = custom` requires a full endpoint URL: pass `--custom-base-url http://127.0.0.1:8000/v1`
or enter it in the interactive wizard. An empty or malformed URL stops the installer before it writes config.
`--timezone` takes an IANA name; the configured `timezone` may also be empty to follow the OS zone. The
installer validates the value before any configuration file is written.

The installation plan reports the values that will be in force: a fresh install or `--configure` sets paper
trading and loopback dashboard (`127.0.0.1`), while an existing configuration left unchanged shows its actual
executor mode and dashboard host.

A new or repaired runtime is built in `.venv.installing`, both by the installer and by a launcher that finds
unsatisfied packages. It is swapped into `.venv` only after the dependency check passes; an old invalid environment
is kept under `.installer/replaced/`, never deleted. A healthy `.venv` whose packages already satisfy the
requirements is reused. If pip fails during a repair, the previous `.venv` stays active.

Manual installation (the templates in `config/*.ini.example` are the source of defaults):

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
python -m venv .venv && source .venv/bin/activate  # or .venv\Scripts\Activate.ps1 on Windows
pip install --no-compile -r requirements.txt -c constraints.txt
python -m playwright install chromium  # browser for the dashboard chart renderer
for f in config/*.ini.example; do cp "$f" "${f%.example}"; done  # tracked templates; edit provider if needed
cp keys.env.example keys.env  # optional; alternatively set your selected provider key in the OS environment
python start.py               # dashboard at http://localhost:8000
```

All platform launchers delegate package and browser synchronization to `python -m installer --sync-runtime`, so
they use the same dependency checker as the installer. No embedding weights, torch or ONNX model are installed.

`constraints.txt` carries the version floors and compatibility caps for packages that only arrive as dependencies;
always install with `-c constraints.txt` (see [`CONTRIBUTING.md`](../CONTRIBUTING.md)).

On macOS Intel, `requirements.txt` selects `ccxt==4.5.64` and `constraints.txt` pins `cryptography==48.0.1`, because newer cryptography releases ship no macOS x86_64 wheel and otherwise pip builds from source. Other platforms keep `ccxt==4.5.94`.

`--no-compile` is deliberate: pip skips the eager bytecode pass, so the environment is smaller at rest, and the
modules the bot imports are compiled on the first import instead. Expect a slower first start after an install;
every later start reuses that bytecode. The platform launchers and `scripts/run_all_tests.sh` pass the same flag.

Development and the optional MCP server install from their own files:
`pip install -r requirements-dev.txt` (pytest, ruff, pyright) and `pip install -r requirements-mcp.txt` (read-only
trade-history MCP server; not needed by the bot). The chart renderer uses Playwright's Chromium build, which is not
a pip package. Every launcher checks it after Python dependencies through the shared runtime sync; a failed
download warns instead of aborting the start, so the bot runs with chart images missing until the next start. A
hand-started `python start.py` still needs the explicit `python -m playwright install chromium`.

The first run provisions ChromaDB, the CoinGecko cache and the news database — expect a few minutes before the first
analysis appears.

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

Each launcher calls `python -m installer --sync-runtime` (or `--skip-deps` for its skip-install flag). The shared
code in `installer/runtime.py` checks `requirements.txt` and `constraints.txt`; a mismatch or failed check rebuilds with pip using
`constraints.txt`. The proot profile skips Chromium; a failed Chromium install warns and does not stop the bot.

## ARM (aarch64) Linux

No runtime code path reads the CPU architecture (the installer detects it once for support): platform branches are `sys.platform` in `keyboard_handler.py` and
`graceful_shutdown_manager.py`, plus the event-loop policy in `start.py`. Every native dependency in
`requirements.txt` publishes a `cp313` manylinux aarch64 wheel (numba and llvmlite, numpy, pandas, chromadb,
tiktoken, aiohttp, pydantic-core, Pillow, grpcio, protobuf, greenlet, playwright), and Playwright ships its aarch64
driver wheel beside the arm64 Chromium build. A 32-bit (armhf) userland has none of those wheels and is not
supported.

- **Python 3.13** is the one prerequisite a distribution may not ship. `uv python install 3.13` provides an
  aarch64 build from python-build-standalone.
- **Chromium's system libraries are not a pip package**: run
  `sudo python -m playwright install-deps chromium` once, with root, and the launcher's own browser download then
  works. The launcher never calls it, because a start must not need root.
- **The first analysis cycle compiles the numba kernels**: 116 `@njit(cache=True)` functions under `src/indicators/`
  and `src/analyzer/pattern_engine/` are compiled on first use and cached in `__pycache__` after that. A read-only
  checkout, or `PYTHONDONTWRITEBYTECODE=1`, makes every start pay that compile again.
- **Old brain stores remain readable.** Existing ChromaDB collections created with old 384/768/1024-dimensional
  vectors stay as document records; the bot never queries their vectors and writes new records with a placeholder
  vector matching the collection's stored dimension. Keep a backup of `data/markets/<market_id>/trading/brain_*` (legacy: `data/trading/brain_*`) before upgrades.
- **Phone-class memory:** trade-memory ranking needs no model in RAM; no embedding model is loaded.
- **8 GB is the comfortable size.** On a 4 GB board add a swap file before the first start: the minimum in the table
  above covers the process, not the first Chromium render.
- **24/7**: copy `scripts/systemd/llm-trader.service` into `/etc/systemd/system/`, set its `WorkingDirectory`,
  `ExecStart` and `User`, then `systemctl enable --now llm-trader`. It runs the launcher, so the desk's **Restart
  bot** button and the exit-42 reload keep working.

Run the full suite as a non-root user (`proot-distro login -u <user>` inside proot/Termux): three tests assert that a
read-only file rejects a write, root ignores file permissions, and the installer wizard tests refuse a root user.
