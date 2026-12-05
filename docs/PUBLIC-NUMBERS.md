# Public numbers: one chain, no retyping

Every public text in this project quotes numbers that come from one place. This page is the contract;
if a command below changes, this page changes in the same commit.

```
data/trading/  (live runtime ledger, never in git)
     │  python scripts/snapshot_results.py
     ▼
results/<date>/ (frozen copy + manifest.json with sha256)
     │  python scripts/claims_report.py --data-dir results/<date> --benchmark
     ↓                                    ↓
claims.json                            python scripts/results_report.py --json <site>/src/data/ledger.json
(README, docs, gate)                       --data-dir results/<date>
                                        │
                                        ▼
                                       semantic-signal-site: src/pages/results.astro
                                       renders the ledger block and the trade table from it
```

The rule: **no number is typed twice.** A number enters through `claims.json` or through
`results_report.py --json`, and a page renders it. The site's own [check-claims.mjs](https://github.com/qrak/semantic-signal-site/blob/master/scripts/check-claims.mjs) runs on
every `npm run build` and fails when a page disagrees with the `public/claims.json` it carries.

## The automated path

```bash
python scripts/publish_public_numbers.py --dry-run   # print the plan, write nothing
python scripts/publish_public_numbers.py             # publish today's numbers
python scripts/publish_public_numbers.py --force     # redo today's publication
```

One run: runs the full suite (a red suite publishes nothing), freezes the ledger into
`results/<date>/`, re-renders the chart, regenerates `claims.json`, rewrites the block between
`<!-- numbers:start -->` and `<!-- numbers:end -->` in `README.md` (plus the badge and the test
count), writes the site's ledger JSON, its claims copy and its project summary, and
runs the bot-side gates before committing and pushing the bot repository. It then copies the site
files, runs the gates including `check_claims --site-root`, builds and deploys the site, and finally
commits and pushes the site repository. This is not an atomic publication across repositories: a site
failure can occur after the bot push. A dirty worktree in either repository aborts before anything is
written. An existing `results/<date>/` makes a same-day run a no-op unless `--force` is used.

It runs from Task Scheduler as `LLM_trader publish numbers` (daily 04:30, hidden, `IgnoreNew`), through
`scripts/publish_public_numbers.ps1`, which loads the Cloudflare credentials from the DPAPI store and
logs to `logs/publish_public_numbers.log`.

The task runs non-elevated while both repositories are owned by `BUILTIN\\Administratorzy`, so git
refuses to touch them until both paths are listed in the user's `safe.directory` (git says exactly
that in its error). Without it the run aborts at the first `git status`.

## The manual path

These commands regenerate the snapshot, claims and site ledger without publishing. They do not
refresh the README block, results chart or site project summary; the publisher handles those.

```bash
# 1. freeze the ledger (once per publication, not per cycle)
python scripts/snapshot_results.py

# 2. regenerate the numbers every public text quotes
python scripts/claims_report.py --data-dir results/<date> --benchmark --suite-seconds <seconds> --snapshot-at <date>

# 3. hand the same ledger to the site
python scripts/results_report.py --json <site>/src/data/ledger.json --data-dir results/<date>
cp claims.json <site>/public/claims.json

# 4. gate both repositories before deploying
python scripts/check_claims.py --pytest
python scripts/check_claims.py --site-root <site>
python scripts/snapshot_results.py --verify results/<date>
```

`--suite-seconds` is the duration of the full run you just measured. `--snapshot-at <date>` keeps
`ledger.snapshot_at` naming the frozen directory: pass it whenever you re-publish an existing
`results/<date>` instead of freezing the live ledger again, otherwise every reproduce link points at
a directory that does not exist.

The frozen copy is the public shape, not the live one. `metrics/cycles.jsonl` is copied without
`confidence` and `confluence_factors` — the model's own scores, which the bot keeps for its private
audits — and every other field is copied verbatim. The live `data/trading/` journal keeps both.

`--site-root` fails when the site still carries the previous `claims.json`, when
its ledger JSON disagrees with `claims.json`, or when a page quotes a stale test count or
commit count. It is a local gate: the site is a separate repository, so it cannot run in this
repository's CI.

## What is gated where

| gate | covers | runs in |
|---|---|---|
| `scripts/check_claims.py --pytest` | README, docs and CONTRIBUTING against `claims.json`; test count against a real collection | CI, every push |
| `scripts/check_claims.py --site-root <site>` | the site's copy of `claims.json`, its ledger JSON, test and commit counts in pages | local, before `wrangler pages deploy` |
| site check-claims.mjs | every site page against the `public/claims.json` it ships | site build |
| `scripts/snapshot_results.py --verify results/<date>` | the frozen ledger itself against its manifest | when a snapshot is quoted |
| `scripts/replay_bench.py --check` | `results/bench/` and the README benchmark block against a rerun | CI, every push |

## The benchmark block

The replay benchmark is a second block in `README.md`, between `<!-- bench:start -->` and
`<!-- bench:end -->`, and it is not part of the publication chain: it moves only when someone runs
`python scripts/replay_bench.py --write`, and CI fails when the committed table differs from a rerun
of that command on the committed snapshot. That is deliberate — the table compares the booked result
against mechanical rules on frozen candles, so it must not change when a new cycle lands.

```
results/<date>/ (frozen ledger)     results/bench/BTCUSDC-4h.json (frozen candles, sha256 in bench.json)
        │                                   │
        └────────► python scripts/replay_bench.py --write ◄──┘
                          │
                          ├──► results/bench/bench.json
                          ├──► results/bench/report.md
                          └──► README.md block between the bench markers
```

`--check` reads the same three outputs, rebuilds them from the snapshot and the candles, and exits 1
on any difference, including a candle file whose sha256 no longer matches `bench.json`. No step in
this chain reaches the network.

How to run it, read the table, refresh a snapshot and repair a failed check:
[results/bench/README.md](../results/bench/README.md).


## What this does not cover

The buy-and-hold figure needs one public Binance klines request. When the network is unavailable the
snapshot still reproduces the ledger, and `benchmark_error` says why the benchmark column is missing.
