# Local settings panel

`http://localhost:8000/admin/` is the operator's desk for the local configuration files:

- `config/trading.ini`, `config/models.ini`, `config/research.ini` and `config/app.ini` — the keys
  present in the local files, grouped by section, each section headed by the file that owns it, with
  the file's comments as field help. Loader defaults for absent keys are not shown.
- `keys.env` — the optional local secret file. The panel shows whether a key is set and where the
  running process gets it from, **never the value**.

The panel also renders the project documentation from `docs/`, `README.md` and `CONTRIBUTING.md`.
It is not a second console: there are no live logs, approvals, force-analysis or feed controls.

## Access

The desk is **loopback- or trusted-network-only**. Loopback is always allowed; `[dashboard]
trusted_networks` in `config/app.ini` takes a comma-separated list of CIDR networks (for example a
VPN peer subnet or a single LAN host `/32`). The page and the documentation are readable, but every
read of `config/*.ini`/`keys.env` and every write requires one of:

- `http://localhost:8000/admin/` on the machine running the bot, or
- `http://<trusted-address>:8000/admin/` from a client inside a network listed in
  `[dashboard] trusted_networks` when `[dashboard] host` binds a non-loopback interface (the shipped
  template uses `127.0.0.1`; use `0.0.0.0` or the trusted address to make the desk reachable), or
- `http://<machine-name>:8000/admin/` from either of the above,

and each of:

- the request's client address to be loopback or inside `[dashboard] trusted_networks`,
- no nonempty `CF-Connecting-IP`; if `X-Forwarded-For` is nonempty, every hop must also be loopback
  or inside a trusted network,
- a `Host` that is loopback, inside a trusted network, or the machine's own hostname,
- an `Origin`/`Referer` whose hostname equals the `Host` header.

Plain Wi-Fi is **not** trusted unless its address or subnet is listed in `[dashboard] trusted_networks`:
a LAN client gets the documentation view and `403` from the settings API. The panel checks hostnames,
not port equality.

There is no login form, session, cookie or admin password. The trust boundary is the machine, the VPN
key and the configured trusted networks: anyone who can already edit those two files, holds a VPN
peer, or connects from a trusted network can use the desk. A request through
`semanticsignal.qrak.org` gets `403` for the settings API; its documentation view still works.

## Tabs

The left navigation lists **Documentation first**, then Settings, Rynki (markets) and API keys (the
last three appear only for a trusted client), then the section or page list for the active tab.

### Settings

- Lists the sections and keys present in the four `config/*.ini` files, in file order, each section
  carrying the name of the file that owns it. The five market keys (`crypto_pairs`, `timeframes`,
  `pair_exchanges`, `pair_providers`, `strategy_profiles`) are not ordinary text fields here; they
  are edited only in **Rynki**.
- The help text comes from the comment block above the key; inline comments after the value are kept
  and shown separately.
- Values recognized by the editor as booleans are checkboxes, supported enums are selects, and the rest use text fields with
  an appropriate input mode.
- A key whose empty value means "leave it to the provider" carries a `provider default` badge while
  its field is empty: the per-provider `temperature`/`top_p`/`top_k` keys and the
  `opencode`/`commandcode`/`meta`/`custom` reasoning effort. Clearing the field is how you send nothing at
  all; see `CONFIGURATION.md`.
- **Search** filters keys by name and help text. **Restart** marks every key that needs a new process.
- **Jump to a section** is the collapsible section list. Below 900 px it starts collapsed, so the first
  field sits one tap below the search box instead of under sixteen section buttons; the same breakpoint
  turns the three tabs into a row, the section and page lists into two columns, and every control into a
  target at least 40 px tall, which is what a touch session through remote desktop needs.
- `Save` sends only the changed keys. `Discard` restores the last loaded values.

The server validates the whole candidate set with the real loader (`Config(config_paths=...)`) before
replacing anything. If a field check or loader validation fails, the server returns `400` and leaves
the live files untouched. Field checks identify the section/key separately; loader errors return the
loader's message. Attempting to change one of the five market keys through the generic `updates` list
is rejected with `422`; use **Rynki**.

### Rynki (markets)

The **Rynki** tab is a table with one row per independent analysis cycle:
**Para** (pair input), **Interwał** (timeframe select), **Giełda** (exchange select: `auto` or a
supported exchange), **Provider LLM** (provider select showing the configured model and whether its
key is available), **Profil** (strategy-profile select: `default`, `classic`, `current`, `minimal+` or
`minimal`; named options are marked `(paper only)`), **Analizy/dobę** (1440 / timeframe minutes;
`1w` is shown as `1/tydz.`) and **Akcje**. One row is one pair + timeframe + exchange + provider +
strategy profile; rows are never a cross product. The same pair, timeframe and exchange may appear
again under a different profile.

- `+ Dodaj parę` appends a form-only row (empty pair, defaults `4h`, `auto`, `default`, `default`)
  and moves focus to its pair field. `↑`/`↓` move the whole row. `− Usuń` removes the row from the
  form only; the last row cannot be removed and its button is disabled with an explanation.
- Editing the table activates the save bar and the `Zapisz` / `Odrzuć zmiany` buttons under it. The
  table total is the sum of analyses per day. `Odrzuć zmiany` restores the last loaded GET.
- **Zapisane (oczekują na restart)** shows the rows currently written to `config/trading.ini`;
  **Aktywne w działającym bocie** shows `active_markets` reported by the running process. They stay
  separate until the bot restarts; a successful save says
  `Zapisano. Zrestartuj bota, aby zastosować`.
- A `422` response highlights the offending row and field (and shows the row number and field name);
  a `409` conflict offers `Reload` like the Settings tab. On narrow screens each table row becomes a
  card with labelled fields.

The API contract:

- `GET /api/settings/config` keeps `etag` and `sections` (with the five market keys filtered out)
  and adds:
  - `markets`: `[{pair, timeframe, exchange, provider, strategy_profile}]` — rows stored in the INI
    file (missing optional columns resolve to `auto`, `default` and `default`; `strategy_profile`
    is always present);
  - `active_markets`: the list read at call time from the router's `active_markets_provider`
    (`[]` when none is wired), each row carrying `strategy_profile`;
  - `market_options`: `{timeframes, exchanges, strategy_profiles, providers}` where `timeframes` is
    `TimeframeValidator.SUPPORTED_TIMEFRAMES`, `exchanges` is `["auto", *SUPPORTED_EXCHANGES]`,
    `strategy_profiles` is `["default", "classic", "current", "minimal+", "minimal"]` and `providers` starts
    with `{name: "default", label, model, ready}` followed by one entry per provider from
    `src/config/provider_catalog.py`. `model` is read from `[ai_providers]` for the
    provider's `model_key`; `ready` says whether `api_key_env` is set in the environment or
    `keys.env` (for `custom`: whether `custom_base_url` is non-empty). Values are never returned.
- `POST /api/settings/config` accepts
  `{etag, updates: [...], markets?: [{pair, timeframe, exchange, provider, strategy_profile}]}`.
  `strategy_profile` is optional and defaults to `default`. `updates` may be `[]` when `markets` is
  present; omitting `markets` leaves the table unchanged; `markets: []` or an empty request with
  neither field returns `422`. With `markets` present all five keys (`crypto_pairs`, `timeframes`,
  `pair_exchanges`, `pair_providers`, `strategy_profiles`) are serialized together by
  `MarketTable.serialize`, missing optional keys are inserted into `[general]`, and comments, order,
  inline comments and line endings are preserved. The whole candidate set is validated with
  `Config(config_paths=staged)` before any file is replaced; row validation errors return `422`
  with `row` (1-based) and `field` in the JSON error, and loader errors (for example SL/TP interval
  vs timeframe, an unknown strategy profile, a named profile while `executor_api.enabled = true`,
  or `executor_api.enabled = true` with more than one market) return `422` with nothing written. A
  stale `etag` returns `409`. Success returns the new `etag`, normalized `markets` rows and
  `restart_required: true`.
- Before any config write the settings editor validates the whole candidate `Config` and then calls
  the router's `market_guard(candidate: Config)` attribute (read at call time) on every
  `POST /api/settings/config` save (plain settings and markets alike); a returned reason gives `409`
  and no write. `POST /api/settings/reload` also calls `market_guard` first with the config read from
  disk through `Config(config_paths=...)`; a refusal returns `409` and the reload is not requested.

The write is atomic per file and keeps each file's comments, order, indentation, inline comments and line
endings. Each load returns one `etag` for the whole set; a save with a stale etag returns `409` instead of overwriting a
hand edit or another browser tab. Reload the page to get the current files.

### API keys

- Lists the keys from `keys.env.example` (plus any extra keys already present in `keys.env`).
- A badge says `set (keys.env)`, `set (OS env)`, `set (OS env wins)`, `unset (empty OS env)` or
  `not set`.
- The input is always empty: the server never sends a stored value to the browser. `Set` writes a new
  value; `Clear` writes an empty value.
- If the OS environment defines the key, it wins over `keys.env` (including an explicitly empty
  variable). Editing the file will not change what the running bot reads until that environment
  variable is removed.
- If `keys.env` does not exist, `Create keys.env from the template` copies `keys.env.example` once.
  The server attempts to set mode `0600` after creation; a chmod failure does not abort creation.

`keys.env` is gitignored and plain text, exactly like editing it by hand. The server strips
whitespace and rejects newlines/control characters, but only the provider call can tell you whether
a secret is valid. The panel never logs a value; only the key name appears in the bot log.

### Documentation

The allowlisted pages are `docs/README.md`, `docs/SETUP.md`, `docs/CONFIGURATION.md`,
`docs/FEATURES.md`, `docs/STATE_MACHINES.md`, `docs/SETTINGS_PANEL.md`, `README.md` and
`CONTRIBUTING.md`. The same files are the source on GitHub.

Relative links to allowlisted `.md` pages navigate inside the panel. Local images under
`docs/assets/` come from `/docs-assets/`; links to repository files such as `AGENTS.md` or
`CHANGELOG.md` open on GitHub. Raw HTML in the source is
escaped; the rendered page is sanitized before it is inserted. Mermaid blocks show as code in the
panel; GitHub renders them.

## Restart

Nothing in the panel is hot-reloaded. `Config` is read once at import and the services bind their
provider/frame during startup, so every key is `restart`-scoped. After `Save`:

1. Click **Restart bot** (topbar, or the `Restart now` action in the confirmation). The page asks
   `/api/settings/reload`, which requests the same in-place restart as `Shift+R`; the page then polls
   until a new process answers and reloads itself.
2. Check the startup line `Effective configuration: ...` — that confirms the logged subset of the effective configuration was
   read.
3. `keys.env` is read at startup too; an OS environment variable still wins over it.

The button needs a launcher-started process: the platform launchers export
`LLM_TRADER_RELOAD_SUPPORTED=1` and restart the bot when it exits with code `42`. Started by hand, the
endpoint answers `409` and the desk tells you to relaunch through `scripts/start_script_main.ps1`.
A second request while the first restart is running also gets `409`.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `403 Settings are available only from this machine or a trusted network.` | The page was opened from an address outside loopback and `[dashboard] trusted_networks`, through the tunnel, or by a proxy that forwards the visitor | Open `http://localhost:8000/admin/` on the machine, or add the client's CIDR to `[dashboard] trusted_networks` and restart |
| `409 This launch cannot restart in place` | The bot was started by hand, without a launcher | Start it via `scripts/start_script_main.ps1`, then use the button |
| `409 A shutdown is already in progress` | The restart was already requested, or the bot is stopping | Wait for the process to come back; the page reloads itself |
| `409 The configuration changed on disk` | A config file was edited by hand or in another tab after the page loaded | Reload the page; the unsaved form values are discarded on reload |
| `400 Expected one of: ...` or a loader message | A value the loader refuses | Use the field name or loader message to correct the value; the live files were not written |
| `422` with `row` and `field` on Rynki | A market row the table validator refuses (empty or malformed pair, unknown exchange/provider/strategy profile, duplicate row, or a named strategy profile while `executor_api.enabled = true`) | Correct the highlighted row/field; the live files were not written |
| `422` loader message on Rynki | Candidate set fails loader checks (for example SL/TP check interval longer than the row timeframe, or executor enabled with more than one market) | Fix the timeframe/interval or executor setting; the live files were not written |
| `409` with a position/open-intention reason on Settings, Rynki or Restart | A position or unsettled intention belongs to a market being removed or changed | Close/reconcile it first; `Reload` refreshes the desk without writing |
| `Configuration file not found: …` | The bot was started without copying the templates | `for f in config/*.ini.example; do cp "$f" "${f%.example}"; done`, then restart |
| Keys tab says `keys.env does not exist` | Only the OS environment is configured | Use `Create keys.env from the template`, or keep using environment variables |
| A key still has the old value after restart | The OS environment defines it and wins | Remove the environment variable (or change it), then restart |
| `The bot did not come back within three minutes` | The launcher window is gone or the bot crashed on startup | Read the launcher window; the desk cannot revive a dead launcher |

## What this panel does not do

- No hot reload. The restart button relaunches the process, so the running bot keeps the old values
  until it restarts.
- No editing of OS environment variables; only `keys.env`.
- No adding INI keys through the form; edit the owning `config/*.ini` file first. An API key can be added by the
  panel if it is in `keys.env.example`, or edited if it already exists in `keys.env`.
- No editing of documentation from the browser; `docs/` stays in git.
- No syntax highlighting or Mermaid rendering; both degrade to readable code blocks.
- No live logs, approvals, force analysis, feed toggle or human input.
