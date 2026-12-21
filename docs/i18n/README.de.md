# Semantic Signal — ein LLM-Handelsagent, der den Markt anhand von Text analysiert und sich abgeschlossene Trades merkt

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white)](https://www.python.org)
[![Tests](https://img.shields.io/badge/tests-3%2C816-brightgreen)](../../tests)
[![Lizenz: MIT](https://img.shields.io/badge/license-MIT-green)](../../LICENSE.md)
[![Tests](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml)
[![CodeQL](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml)

**Sprachversionen:** [English](../../README.md) · [Polski](README.pl.md) · [中文](README.zh.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · **Deutsch** · [Português](README.pt.md) · [Русский](README.ru.md)

![Live-Dashboard: Kontogewinn seit dem ersten Trade, aktuelle Entscheidung und Betriebskosten](../assets/dashboard-overview.webp)

**Semantic Signal** ist ein experimenteller Handelsagent. Nach Abschluss jeder Kerze übermittelt er Marktindikatoren, Nachrichten und Informationen aus seinem Gedächtnis für abgeschlossene Trades an ein Textmodell und prüft anschließend die Antwort anhand deterministischer Risikoregeln. Die Charts sind für das Dashboard und Discord bestimmt, nicht für das Modell. Die folgenden öffentlichen Ergebnisse stammen aus einer Simulation; wer Aufträge weiterleiten möchte, benötigt dafür einen separaten Ausführungsdienst.

[Live-Dashboard](https://semanticsignal.qrak.org) · [Handelsjournal](https://qrak.org/results/) · [Ablauf eines Zyklus](https://qrak.org/story/) · [Dokumentation](../README.md)

## Ergebnisse

<!-- numbers:start -->
**Zeitraum:** 2026-09-20 → 2026-12-06 (78 Tage), BTC/USDC, 4h-Kerzen, 10 000 USDC simuliertes Kapital.
**Quelle:** das eigene Handelsjournal des Bots, eingefroren unter [`results/2026-12-08/`](../../results/2026-12-08); `python scripts/results_report.py --data-dir results/2026-12-08` gibt alle folgenden Bot-Zahlen erneut aus; die Spalte „Kaufen und halten“ wird live aus Binance-Kerzen abgerufen.

| Kennzahl | Bot | Kaufen und halten |
|---|---|---|
| Rendite (brutto) | **+0.65%** (+$65.01) | **-42.90%** |
| Abgeschlossene Trades | 25 (25 berücksichtigt) + 8 ausgeschlossen (Ausführung nicht verifiziert oder nie erfolgt) | — |
| Gewinnquote | 52.0% (13 Gewinne / 12 Verluste) | — |
| Profitfaktor | 1.58 | — |
| Sharpe / Sortino (pro Trade, nicht annualisiert) | 0.21 / 0.35 | — |
| Maximaler Drawdown | -0.35% | — |
| Bester / schlechtester Trade | +7.29% / -8.68% | — |
| Inferenzkosten | $8.26 (14.8 Mio. Eingabe- / 5.8 Mio. Ausgabetokens) | — |
| Ergebnis nach Inferenzkosten | +$56.75 | — |
| Analysen | 304 Zyklen, Median 226 s, je $0.0089 | — |

![Bot im Vergleich zu Kaufen und Halten im selben Zeitraum](../assets/results-vs-btc.png)

In diesen 78 Tagen erzielte der Bot +0.65%, während der Basiswert um 42.90% fiel. Das sind
43.5 Prozentpunkte bei 25 berücksichtigten Trades — kein Beleg für einen Handelsvorteil.
Die Rendite zieht keine Handelsgebühren ab. Die Statistik schließt acht Paare aus, deren Ausführung
am tatsächlichen Markt nicht verifiziert werden konnte oder deren Einstieg nie ausgeführt wurde. Die obigen Bot-Zahlen stammen aus diesem eingefrorenen Stand,
nicht aus dem laufenden Handelsjournal, und ändern sich daher nicht mit jedem Zyklus des Bots.
Methode, Tabelle der einzelnen Trades und Befehl zur Reproduktion:
`python scripts/results_report.py --data-dir results/2026-12-08`.
<!-- numbers:end -->

<!-- bench:start -->
## Reproduzierbarer Benchmark

`python scripts/replay_bench.py --data-dir results/2026-12-08` spielt das eingefrorene Handelsjournal gegen 5 mechanische Ausstiegs- und Einstiegsregeln auf denselben 4h-Kerzen ab. Kein Netzwerk, kein API-Schlüssel.

| Variante | Trades | Gewinnquote | Rendite | nach Gebühren | Profitfaktor | maximaler Drawdown |
|---|---|---|---|---|---|---|
| Wie gebucht (Ausstiege durch das Modell) | 25 | 52.00% | +0.65% | +0.38% | 1.58 | -0.34% |
| Anfangs-Stop und Ziel bis zum gebuchten Ausstieg gehalten | 25 | 56.00% | +0.73% | +0.46% | 1.79 | -0.30% |
| Schluss nach 6 Kerzen ohne neues Extrem | 25 | 56.00% | +0.55% | +0.28% | 1.47 | -0.40% |
| Trailing 2 x ATR(14) ab Anfangs-Stop, ohne Ziel | 25 | 56.00% | +1.07% | +0.80% | 2.23 | -0.30% |
| Donchian-20/10-Ausbruch mit 2 x ATR(14)-Stop | 17 | 11.76% | -0.14% | -0.33% | 0.92 | -0.98% |
| Kaufen und halten im selben Zeitraum | 1 | 0.00% | -42.90% | -43.15% | 0.00 | -42.90% |

Zufällige Einstiege mit derselben Geometrie erreichen p5 -0.48%, p50 +0.02%, p95 +0.66%.

Methode, Tabelle der einzelnen Trades und Grenzen: [`results/bench/report.md`](../../results/bench/report.md).
<!-- bench:end -->

## Schnellstart

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
sh install.sh         # Linux/macOS; unter Windows install.cmd ausführen
```

Der Installer benötigt kein Docker und keine Administratorrechte. Er erkennt das System und die CPU, erstellt eine private
Python-3.13-Umgebung und konfiguriert den simulierten Handel auf `127.0.0.1`. Es wird kein Embedding-Modell heruntergeladen oder geladen:
das Trade-Gedächtnis wird deterministisch nach den angegebenen Einstiegsbedingungen, Belegen und Aktualität geordnet.

Eine manuelle Installation wird weiterhin unterstützt:

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install --no-compile -r requirements.txt -c constraints.txt
for f in config/*.ini.example; do cp "$f" "${f%.example}"; done  # Vorlagen aus dem Repository; Anbieter bei Bedarf ändern
cp keys.env.example keys.env  # oder einen Anbieter-Schlüssel exportieren; `provider = custom` auf einem lokalen Server braucht keinen
python start.py               # Dashboard unter http://localhost:8000
```

Nur Python **3.13.x**, ein API-Schlüssel (oder ein beliebiger lokaler OpenAI- oder Anthropic-kompatibler Server).
Plattformunterstützung und die vollständige Tabelle der Zugangsdaten: [docs/SETUP.md](../SETUP.md).

## Weitere Informationen

- [Funktionen und Implementierung](../FEATURES.md) · [Konfiguration](../CONFIGURATION.md) · [Lokales Einstellungsmenü](../SETTINGS_PANEL.md)
- [Mitwirken](../../CONTRIBUTING.md) · [Anweisungen für Agenten](../../AGENTS.md) · [Sicherheit](../../SECURITY.md) · [Änderungsprotokoll](../../CHANGELOG.md)

Testsuite: 3,816 gesammelte Tests.

```bash
python -m pytest tests -q  # 3,816 Tests, ca. 37 s
```

## Lizenz

[MIT](../../LICENSE.md). Experimentelle Software, keine Finanzberatung; Simulationsergebnisse sind kein Nachweis für Rentabilität.
