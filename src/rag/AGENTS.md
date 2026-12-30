# AGENTS.md — RAG engine

Scope `src/rag/`. Root [`AGENTS.md`](../../AGENTS.md) is canonical.

Deterministic retrieval with optional Jev classification: `rag_engine.py` builds a time-decayed local news/fundamentals index, may label articles through the shared Jev client, and hands the analysis engine a token-limited text block.

| Module | File | Role |
|---|---|---|
| `NewsManager` | `news_manager.py` | fetch → dedupe → persist lifecycle, lock per update interval |
| `ContextBuilder` | `context_builder.py` | keyword search + token-limited block |
| `ArticleScoringPolicy` | `scoring_policy.py` | field-weighted relevance + recency |
| `JevNewsClassifier` | `jev_news_classifier.py` | optional typed news labels (relevance, event type, sentiment, materiality, novelty) |
| `LocalTaxonomyProvider` | `local_taxonomy.py` | crypto category hierarchy |
| `TickerManager` | `ticker_manager.py` | coin ↔ ticker mapping, dynamic symbol detection |
| `ArticleProcessor` | `article_processor.py` | normalize, extract body, strip boilerplate |
| `CategoryProcessor` | `category_processor.py` | news → taxonomy category |
| `IndexManager` | `index_manager.py` | one `coin_index` (coin → article offsets) |
| `CategoryCollisionResolver` | `collision_resolver.py` | category-word priority collisions |
| `RSSNewsProvider` | `news_ingestion/rss_provider.py` | RSS polling over the `[rag] news_source_*_url` feeds |
| `ArticleBodyEnricher` | `news_ingestion/article_body_enricher.py` | page-body enrichment over plain HTTP |
| schema functions | `news_ingestion/schema_mapper.py` | `to_article_schema`, `strip_news_boilerplate`, `make_article_id` |
| `RagFileHandler` | `file_handler.py` | persisted news cache, fallback article loading, ticker map and priorities |
| `MarketDataManager` | `market_data_manager.py` | market-data lifecycle |
| `MarketDataCache` / `MarketDataFetcher` / `MarketOverviewBuilder` | `market_components/` | cache / CoinGecko + DeFiLlama fetch / overview text |

Pipeline: RSS poll → article-body enrichment → schema mapper → `ArticleProcessor` → `CategoryProcessor` → scoring → collision resolver → `RagFileHandler` → `IndexManager` (`coin_index`) → `ContextBuilder`.

## Rules

- Dedupe is URL-first at ingestion (`news_manager.py`, `rss_primitives.py`). At retrieval `RagEngine._dedupe_by_story` collapses one story told by several feeds (published within 2 h, ≥4 shared title words, Jaccard ≥0.4) to its best-scored article.
- `RSSNewsProvider` satisfies the implicit `news_client` protocol `NewsManager` expects: `async fetch_news(session)` and `filter_by_age(articles, max_age_hours)`.
- `NewsBoilerplateCleaner` strips publisher chrome, bylines, share widgets and footer/newsletter blocks; a body that loses all its content comes back empty, `NewsManager` keeps the article stored with an empty body, and `ContextBuilder` skips empty bodies when rendering.
- RSS contract: validate with defusedxml before `feedparser`, keep the RSS-only contract and the first creator, and exclude Dublin Core description aliases from summary selection.
- Scoring: `FIELD_WEIGHTS = {"title": 10, "body": 3, "categories": 5, "tags": 4}`; keyword score scaled by `min(1, sqrt(1000 / len(body)))`; hard recency window `Config.RAG_NEWS_RETENTION_HOURS`; per-source weight from `[rag] news_source_weights`; the query appends a market-state phrase from the ticker's 24 h change. `calculate_article_relevance` returns an `ArticleScore` with every component, so the ranking can be explained, not only sorted. The `news_database` is fetched and stored once for the process, but `retrieve_context` ranks that shared pool per call with the requesting market's `symbol` and query; each market row gets its own `RAG ranking` line tagged with its market label. The dashboard `/api/monitor/news` preview is the shared snapshot cached per panel, not this per-pair ranking.
- Jev labels: when `[jev]` is enabled, `JevNewsClassifier` labels each unclassified article in batches of 25, stores `article["jev"]`, and appends `<data_dir>/jev_news.jsonl`; `ArticleScoringPolicy.calculate_jev_multiplier` folds relevance, novelty, materiality and event type into a 0.25–2.0 multiplier. Classification runs as a background task off the startup and refresh paths; the labelled cache is saved after a batch (partial labels are saved on cancellation). Missing labels leave the score unchanged; a client error stops the batch. The worker retries after 1 and 2 seconds, then resumes outstanding work on refresh. Article updates persist immediately even after a label save.
- With `logger_debug` on, `retrieve_context` logs one `RAG ranking` line (`skip_live_stream`, so `Bot.log` only): stage counts (deduped, pool, shortlist, rendered) and up to 25 articles — ten rendered in order, ten best-scored that did not fit, five at zero — each with stage status (`rendered`, `shortlisted_not_rendered`, `not_shortlisted`, `outside_pool`, `story_duplicate`, `backfill`, `nonpositive`), id, title, publication time, rank and score components. No bodies, no raw URLs, one line, nothing collected when DEBUG is off. A missing story is then a stage, not a guess.
- The coin-index backfill adds only articles the scorer never ranked and that are younger than `Config.RAG_NEWS_RETENTION_HOURS`.
- `symbol_name_map` (`data/known_tickers.json`) carries the **full coin name** used to match headlines: `CoinGeckoAPI.coin_name` reads it from `coins/list` by the canonical id in `CANONICAL_IDS`, because one symbol maps to many coins (12 entries for `BTC`, 49 for `USDC`). A ticker whose stored name equals the ticker is a placeholder and is replaced on the next `save_known_tickers`; a hand-written name is kept. An ambiguous symbol without a canonical id keeps the ticker.
- Enrichment chain: trafilatura → paragraph extractor → raw RSS text. For CoinDesk, both extractors see only the primary `.article-content-wrapper > .document-body` block; if absent, keep the RSS text instead of extracting from related stories.
- Density penalty: `density_penalty_threshold` defaults to 300 and `density_penalty_multiplier` to 0.5 (`src/config/loader.py`). Long contaminated bodies are retried; a URL merge accepts a clean body ≥400 characters over a contaminated cache even when shorter, keeps the stored ID, and never downgrades clean full text to a summary.
- Dependency bounds: `constraints.txt` caps htmldate <1.11; `requirements.txt` pins trafilatura 2.1.0 because newer releases require charset-normalizer/urllib3 versions incompatible with the installed CCXT; launchers pass `-c constraints.txt`. Run `pip check` before touching them.
- Config: `[rag] update_interval_hours = 4`, `news_limit = 5`; `config/rag_priorities.json` carries `important_categories` + `generic_priorities` only, never per-ticker weights.
- State: `data/crypto_news.json` (saved news articles), `data/known_tickers.json` (symbol name map), `data/market_data/` (market-data cache), `data/categories.json` (taxonomy), `data/news_archive/` (archive of updates); `data/news_cache/` is only an empty directory created at startup.

## Degradation

Page unreachable or unreadable → keep the feed text. Feed down → skip the source, warn, continue. Rate-limited → serve stale `data/crypto_news.json` fallback (window `Config.RAG_NEWS_FETCH_MAX_AGE_HOURS`). Empty cycle → empty context, analysis continues. Token budget exceeded → `ContextBuilder` truncates and keeps the highest-scored articles. New ticker → dynamic name→ticker resolution. Schema variants → per-source mapping in `schema_mapper.py`. `MarketDataFetcher` failure → cache fallback with a stale flag.
