# Semantic Signal — agent tradingowy oparty na LLM, który analizuje rynek jako tekst i pamięta zamknięte transakcje

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white)](https://www.python.org)
[![Testy](https://img.shields.io/badge/tests-3%2C816-brightgreen)](../../tests)
[![Licencja: MIT](https://img.shields.io/badge/license-MIT-green)](../../LICENSE.md)
[![tests](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml)
[![CodeQL](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml)

**Wersje językowe:** [English](../../README.md) · **Polski** · [中文](README.zh.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · [Deutsch](README.de.md) · [Português](README.pt.md) · [Русский](README.ru.md)

![Panel na żywo: wynik rachunku od pierwszej transakcji, bieżąca decyzja i koszty działania](../assets/dashboard-overview.webp)

**Semantic Signal** to eksperymentalny agent tradingowy. Po każdej zamkniętej świecy wysyła do modelu tekstowego wskaźniki rynkowe, wiadomości i dane z pamięci zamkniętych transakcji, a następnie sprawdza odpowiedź według deterministycznych reguł ryzyka. Wykresy trafiają do panelu i na Discorda, a nie do modelu. Poniższe publiczne wyniki pochodzą z symulacji; opcjonalne przekazywanie zleceń wymaga osobnej usługi wykonawczej.

[Panel na żywo](https://semanticsignal.qrak.org) · [Rejestr transakcji](https://qrak.org/results/) · [Jak działa cykl](https://qrak.org/story/) · [Dokumentacja](../README.md)

## Wyniki

<!-- numbers:start -->
**Okres:** 2026-09-20 → 2026-12-06 (78 dni), BTC/USDC, świece 4h, 10 000 USDC symulowanego kapitału.
**Źródło:** własny rejestr transakcji bota, zamrożony w [`results/2026-12-08/`](../../results/2026-12-08); `python scripts/results_report.py --data-dir results/2026-12-08` ponownie wypisuje każdą poniższą liczbę bota; kolumna „kup i trzymaj” jest pobierana na żywo ze świec Binance.

| miara | bot | kup i trzymaj |
|---|---|---|
| Stopa zwrotu (brutto) | **+0.65%** (+$65.01) | **-42.90%** |
| Zamknięte transakcje | 25 (25 uwzględnionych) + 8 wykluczonych (realizacja niezweryfikowana lub nigdy nie wykonana) | — |
| Odsetek zyskownych transakcji | 52.0% (13 zyskownych / 12 stratnych) | — |
| Współczynnik zysku | 1.58 | — |
| Sharpe / Sortino (na transakcję, bez annualizacji) | 0.21 / 0.35 | — |
| Maksymalne obsunięcie kapitału | -0.35% | — |
| Najlepsza / najgorsza transakcja | +7.29% / -8.68% | — |
| Koszt inferencji | $8.26 (14.8 mln tokenów wejściowych / 5.8 mln wyjściowych) | — |
| Wynik netto po koszcie inferencji | +$56.75 | — |
| Analizy | 304 cykle, mediana 226 s, $0.0089 za cykl | — |

![Wynik bota w porównaniu ze strategią „kup i trzymaj” w tym samym okresie](../assets/results-vs-btc.png)

W ciągu tych 78 dni bot osiągnął +0.65%, a instrument bazowy spadł o 42.90%. To
43.5 punktu procentowego przy 25 uwzględnionych transakcjach — nie dowód przewagi.
Stopa zwrotu nie odlicza prowizji transakcyjnych. Statystyki wykluczają osiem par, których realizacji
nie udało się zweryfikować na rzeczywistym rynku lub których wejście nigdy nie zostało wykonane. Powyższe liczby bota pochodzą z tego zamrożonego zrzutu,
a nie z bieżącego rejestru, więc nie zmieniają się z każdym cyklem bota.
Metodę, tabelę poszczególnych transakcji i polecenie odtwarzające:
`python scripts/results_report.py --data-dir results/2026-12-08`.
<!-- numbers:end -->

<!-- bench:start -->
## Powtarzalny benchmark

`python scripts/replay_bench.py --data-dir results/2026-12-08` odtwarza zamrożony rejestr wobec 5 mechanicznych reguł wyjścia i wejścia na tych samych świecach 4h. Bez sieci, bez klucza API.

| wariant | transakcje | odsetek wygranych | zwrot | po prowizjach | współczynnik zysku | maksymalne obsunięcie |
|---|---|---|---|---|---|---|
| Tak jak zaksięgowano (wyjścia modelu) | 25 | 52.00% | +0.65% | +0.38% | 1.58 | -0.34% |
| Początkowy stop i cel utrzymane do zaksięgowanego wyjścia | 25 | 56.00% | +0.73% | +0.46% | 1.79 | -0.30% |
| Zamknięcie po 6 świecach bez nowego ekstremum | 25 | 56.00% | +0.55% | +0.28% | 1.47 | -0.40% |
| Trailing 2 x ATR(14) od początkowego stopu, bez celu | 25 | 56.00% | +1.07% | +0.80% | 2.23 | -0.30% |
| Wybicie Donchiana 20/10 ze stopem 2 x ATR(14) | 17 | 11.76% | -0.14% | -0.33% | 0.92 | -0.98% |
| Kup i trzymaj w tym samym okresie | 1 | 0.00% | -42.90% | -43.15% | 0.00 | -42.90% |

Losowe wejścia o tej samej geometrii osiągają p5 -0.48%, p50 +0.02%, p95 +0.66%.

Metoda, tabela poszczególnych transakcji i ograniczenia: [`results/bench/report.md`](../../results/bench/report.md).
<!-- bench:end -->

## Szybki start

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
sh install.sh         # Linux/macOS; w systemie Windows uruchom install.cmd
```

Instalator nie wymaga Dockera ani uprawnień administratora. Wykrywa system i procesor, tworzy prywatne środowisko
Pythona 3.13 i konfiguruje handel symulowany na `127.0.0.1`. Żaden model embeddingów nie jest pobierany ani ładowany:
pamięć transakcji jest porządkowana deterministycznie według zadeklarowanych warunków wejścia, dowodów i aktualności.

Instalacja ręczna nadal jest wspierana:

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install --no-compile -r requirements.txt -c constraints.txt
for f in config/*.ini.example; do cp "$f" "${f%.example}"; done  # szablony z repozytorium; w razie potrzeby zmień dostawcę
cp keys.env.example keys.env  # albo ustaw jeden klucz dostawcy; `provider = custom` na lokalnym serwerze nie wymaga klucza
python start.py               # panel pod http://localhost:8000
```

Tylko Python **3.13.x**, jeden klucz API (albo dowolny lokalny serwer zgodny z OpenAI lub Anthropic).
Wsparcie platform i pełna tabela sekretów: [docs/SETUP.md](../SETUP.md).

## Więcej informacji

- [Funkcje i implementacja](../FEATURES.md) · [Konfiguracja](../CONFIGURATION.md) · [Lokalny panel ustawień](../SETTINGS_PANEL.md)
- [Współtworzenie](../../CONTRIBUTING.md) · [Instrukcje dla agentów](../../AGENTS.md) · [Bezpieczeństwo](../../SECURITY.md) · [Historia zmian](../../CHANGELOG.md)

Zestaw testów: 3,816 zebranych.

```bash
python -m pytest tests -q  # 3,816 testów, ok. 37 s
```

## Licencja

[MIT](../../LICENSE.md). Eksperymentalne oprogramowanie, nie porada finansowa; wyniki symulacji nie dowodzą rentowności.
