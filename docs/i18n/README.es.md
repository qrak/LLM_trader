# Semantic Signal — un agente de trading con LLM que lee el mercado como texto y guarda memoria de sus operaciones cerradas

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white)](https://www.python.org)
[![Pruebas](https://img.shields.io/badge/tests-3%2C816-brightgreen)](../../tests)
[![Licencia: MIT](https://img.shields.io/badge/license-MIT-green)](../../LICENSE.md)
[![tests](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml)
[![CodeQL](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml)

**Léelo en:** [English](../../README.md) · [Polski](README.pl.md) · [中文](README.zh.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · **Español** · [Deutsch](README.de.md) · [Português](README.pt.md) · [Русский](README.ru.md)

![El panel en vivo: la ganancia de la cuenta desde la primera operación, la decisión actual y el coste de la ejecución](../assets/dashboard-overview.webp)

**Semantic Signal** es un agente de trading experimental. En cada vela cerrada envía indicadores de mercado, noticias y la memoria de operaciones cerradas a un modelo de texto, y después valida la respuesta con reglas de riesgo deterministas. Los gráficos son para el panel y Discord, no para la entrada del modelo. Los resultados públicos de abajo son simulados; el reenvío opcional de órdenes requiere un ejecutor aparte.

[Panel en vivo](https://semanticsignal.qrak.org) · [Registro de operaciones](https://qrak.org/results/) · [Cómo funciona un ciclo](https://qrak.org/story/) · [Documentación](../README.md)

## Resultados

**Ventana:** 2026-09-20 → 2026-12-06 (78 días), BTC/USDC, velas de 4h, 10 000 USDC de capital simulado.
**Fuente:** el propio registro del bot, congelado en [`results/2026-12-08/`](../../results/2026-12-08); `python scripts/results_report.py --data-dir results/2026-12-08` reimprime todas las cifras del bot de abajo; la columna de comprar y mantener se obtiene en vivo de las velas (klines) de Binance.

| métrica | bot | comprar y mantener |
|---|---|---|
| Rentabilidad (bruta) | **+0.65%** (+$65.01) | **-42.90%** |
| Operaciones cerradas | 25 (25 contabilizadas) + 8 excluidas (ejecución no verificada o nunca ejecutada) | — |
| Tasa de acierto | 52.0% (13G / 12P) | — |
| Factor de beneficio | 1.58 | — |
| Sharpe / Sortino (por operación, sin anualizar) | 0.21 / 0.35 | — |
| Drawdown máximo | -0.35% | — |
| Mejor / peor operación | +7.29% / -8.68% | — |
| Coste de inferencia | $8.26 (14.8M de tokens de entrada / 5.8M de salida) | — |
| Neto tras la inferencia | +$56.75 | — |
| Análisis | 304 ciclos, mediana 226 s, $0.0089 cada uno | — |

![El bot frente a comprar y mantener en la misma ventana](../assets/results-vs-btc.png)

En esos 78 días el bot rindió +0.65% mientras el activo subyacente cayó 42.90%. Son
43.5 puntos porcentuales en 25 operaciones contabilizadas: no es prueba de una ventaja.
La rentabilidad no descuenta las comisiones de trading. Las estadísticas excluyen ocho pares cuya ejecución no se pudo
verificar contra el mercado real o cuya entrada nunca se ejecutó. Las cifras del bot de arriba proceden de esa instantánea congelada,
no del registro en vivo, así que no se mueven con cada ciclo que ejecuta el bot.
Método, tabla por operación y el comando de reproducción:
`python scripts/results_report.py --data-dir results/2026-12-08`.

## Benchmark reproducible

`python scripts/replay_bench.py --data-dir results/2026-12-08` reproduce el registro congelado frente a 5 reglas mecánicas de salida y entrada sobre las mismas velas de 4h. Sin red, sin clave de API.

| brazo | operaciones | tasa de acierto | rentabilidad | neto de comisiones | factor de beneficio | drawdown máximo |
|---|---|---|---|---|---|---|
| Tal como se registró (salidas del modelo) | 25 | 52.00% | +0.65% | +0.38% | 1.58 | -0.34% |
| Stop y objetivo iniciales mantenidos hasta la salida registrada | 25 | 56.00% | +0.73% | +0.46% | 1.79 | -0.30% |
| Cierre tras 6 velas sin un nuevo extremo | 25 | 56.00% | +0.55% | +0.28% | 1.47 | -0.40% |
| Trailing 2 x ATR(14) desde el stop inicial, sin objetivo | 25 | 56.00% | +1.07% | +0.80% | 2.23 | -0.30% |
| Ruptura Donchian 20/10 con stop de 2 x ATR(14) | 17 | 11.76% | -0.14% | -0.33% | 0.92 | -0.98% |
| Comprar y mantener en la misma ventana | 1 | 0.00% | -42.90% | -43.15% | 0.00 | -42.90% |

Entradas aleatorias con la misma geometría alcanzan p5 -0.48%, p50 +0.02%, p95 +0.66%.

Método, tabla por operación y límites: [`results/bench/report.md`](../../results/bench/report.md).

## Inicio rápido

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
sh install.sh         # Linux/macOS; en Windows ejecuta install.cmd
```

El instalador no necesita Docker ni derechos de administrador. Detecta el sistema y la CPU, crea un entorno privado de
Python 3.13 y configura el trading en papel en `127.0.0.1`. No se descarga ni se carga ningún modelo de embeddings:
la memoria de operaciones se ordena de forma determinista según las condiciones de entrada declaradas, la evidencia y la antigüedad.

La instalación manual sigue funcionando:

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install --no-compile -r requirements.txt -c constraints.txt
for f in config/*.ini.example; do cp "$f" "${f%.example}"; done  # plantillas versionadas; edita el proveedor si hace falta
cp keys.env.example keys.env  # o exporta la clave de un proveedor; `provider = custom` en un servidor local no necesita ninguna
python start.py               # panel en http://localhost:8000
```

Solo Python **3.13.x**, una clave de API (o cualquier servidor local compatible con OpenAI o Anthropic).
Soporte de plataformas y la tabla completa de secretos: [docs/SETUP.md](../SETUP.md).

## Más información

- [Funciones e implementación](../FEATURES.md) · [Configuración](../CONFIGURATION.md) · [Panel de ajustes local](../SETTINGS_PANEL.md)
- [Contribuir](../../CONTRIBUTING.md) · [Instrucciones para agentes](../../AGENTS.md) · [Seguridad](../../SECURITY.md) · [Changelog](../../CHANGELOG.md)

Suite de pruebas: 3,816 pruebas recopiladas.

```bash
python -m pytest tests -q  # 3,816 pruebas, ~37 s
```

## Licencia

[MIT](../../LICENSE.md). Software experimental, no es asesoramiento financiero; los resultados simulados no demuestran rentabilidad.
