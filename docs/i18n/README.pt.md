# Semantic Signal — um agente de trading com LLM que lê o mercado como texto e mantém memória de suas operações encerradas

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white)](https://www.python.org)
[![Testes](https://img.shields.io/badge/tests-3%2C816-brightgreen)](../../tests)
[![Licença: MIT](https://img.shields.io/badge/license-MIT-green)](../../LICENSE.md)
[![tests](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml)
[![CodeQL](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml)

**Leia em:** [English](../../README.md) · [Polski](README.pl.md) · [中文](README.zh.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · [Deutsch](README.de.md) · **Português** · [Русский](README.ru.md)

![O painel ao vivo: o ganho da conta desde a primeira operação, a decisão atual e o custo da execução](../assets/dashboard-overview.webp)

**Semantic Signal** é um agente de trading experimental. A cada candle fechado, ele envia indicadores de mercado, notícias e a memória de operações encerradas a um modelo de texto e, em seguida, valida a resposta com regras de risco determinísticas. Os gráficos são para o painel e o Discord, não para a entrada do modelo. Os resultados públicos abaixo são simulados; o encaminhamento opcional de ordens exige um executor separado.

[Painel ao vivo](https://semanticsignal.qrak.org) · [Livro de operações](https://qrak.org/results/) · [Como um ciclo funciona](https://qrak.org/story/) · [Documentação](../README.md)

## Resultados

**Janela:** 2026-09-20 → 2026-12-06 (78 dias), BTC/USDC, candles de 4h, 10 000 USDC de capital simulado.
**Fonte:** o próprio livro do bot, congelado em [`results/2026-12-08/`](../../results/2026-12-08); `python scripts/results_report.py --data-dir results/2026-12-08` reimprime todos os números do bot abaixo; a coluna de comprar e manter é buscada ao vivo nos candles (klines) da Binance.

| métrica | bot | comprar e manter |
|---|---|---|
| Retorno (bruto) | **+0.65%** (+$65.01) | **-42.90%** |
| Operações encerradas | 25 (25 contabilizadas) + 8 excluídas (execução não verificada ou nunca executada) | — |
| Taxa de acerto | 52.0% (13G / 12P) | — |
| Fator de lucro | 1.58 | — |
| Sharpe / Sortino (por operação, não anualizado) | 0.21 / 0.35 | — |
| Drawdown máximo | -0.35% | — |
| Melhor / pior operação | +7.29% / -8.68% | — |
| Custo de inferência | $8.26 (14.8M de tokens de entrada / 5.8M de saída) | — |
| Líquido após a inferência | +$56.75 | — |
| Análises | 304 ciclos, mediana de 226 s, $0.0089 cada | — |

![O bot versus comprar e manter na mesma janela](../assets/results-vs-btc.png)

Nesses 78 dias o bot rendeu +0.65% enquanto o ativo subjacente caiu 42.90%. São
43.5 pontos percentuais em 25 operações contabilizadas — não é prova de vantagem.
O retorno não desconta as taxas de corretagem. As estatísticas excluem oito pares cuja execução não pôde ser
verificada contra o mercado real ou cuja entrada nunca foi executada. Os números do bot acima vêm dessa captura congelada,
não do livro ao vivo, portanto não mudam a cada ciclo que o bot executa.
Método, tabela por operação e o comando de reprodução:
`python scripts/results_report.py --data-dir results/2026-12-08`.

## Benchmark reproduzível

`python scripts/replay_bench.py --data-dir results/2026-12-08` reproduz o registro congelado contra 5 regras mecânicas de saída e entrada nos mesmos candles de 4h. Sem rede, sem chave de API.

| braço | operações | taxa de acerto | retorno | líquido de taxas | fator de lucro | drawdown máximo |
|---|---|---|---|---|---|---|
| Como registrado (saídas do modelo) | 25 | 52.00% | +0.65% | +0.38% | 1.58 | -0.34% |
| Stop e alvo iniciais mantidos até a saída registrada | 25 | 56.00% | +0.73% | +0.46% | 1.79 | -0.30% |
| Fechamento após 6 candles sem nova extremidade | 25 | 56.00% | +0.55% | +0.28% | 1.47 | -0.40% |
| Trailing 2 x ATR(14) a partir do stop inicial, sem alvo | 25 | 56.00% | +1.07% | +0.80% | 2.23 | -0.30% |
| Rompimento Donchian 20/10 com stop de 2 x ATR(14) | 17 | 11.76% | -0.14% | -0.33% | 0.92 | -0.98% |
| Comprar e manter na mesma janela | 1 | 0.00% | -42.90% | -43.15% | 0.00 | -42.90% |

Entradas aleatórias com a mesma geometria alcançam p5 -0.48%, p50 +0.02%, p95 +0.66%.

Método, tabela por operação e limites: [`results/bench/report.md`](../../results/bench/report.md).

## Início rápido

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
sh install.sh         # Linux/macOS; no Windows execute install.cmd
```

O instalador não precisa de Docker nem de direitos de administrador. Detecta o sistema e a CPU, cria um ambiente privado de
Python 3.13 e configura o trading simulado em `127.0.0.1`. Nenhum modelo de embeddings é baixado ou carregado:
a memória de operações é ordenada de forma determinística pelas condições de entrada declaradas, evidências e recência.

A instalação manual continua suportada:

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install --no-compile -r requirements.txt -c constraints.txt
for f in config/*.ini.example; do cp "$f" "${f%.example}"; done  # modelos versionados; edite o provedor se precisar
cp keys.env.example keys.env  # ou exporte a chave de um provedor; `provider = custom` em um servidor local não precisa de nenhuma
python start.py               # painel em http://localhost:8000
```

Apenas Python **3.13.x**, uma chave de API (ou qualquer servidor local compatível com OpenAI ou Anthropic).
Suporte de plataformas e a tabela completa de segredos: [docs/SETUP.md](../SETUP.md).

## Saiba mais

- [Recursos e implementação](../FEATURES.md) · [Configuração](../CONFIGURATION.md) · [Painel de ajustes local](../SETTINGS_PANEL.md)
- [Contribuir](../../CONTRIBUTING.md) · [Instruções para agentes](../../AGENTS.md) · [Segurança](../../SECURITY.md) · [Changelog](../../CHANGELOG.md)

Suíte de testes: 3,816 testes coletados.

```bash
python -m pytest tests -q  # 3,816 testes, ~37 s
```

## Licença

[MIT](../../LICENSE.md). Software experimental, não é aconselhamento financeiro; resultados simulados não comprovam lucratividade.
