# Semantic Signal — 市場をテキストとして読み、決済済み取引を記憶する LLM トレーディングエージェント

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white)](https://www.python.org)
[![テスト](https://img.shields.io/badge/tests-3%2C816-brightgreen)](../../tests)
[![ライセンス: MIT](https://img.shields.io/badge/license-MIT-green)](../../LICENSE.md)
[![tests](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/tests.yml)
[![CodeQL](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml/badge.svg?branch=master)](https://github.com/qrak/LLM_trader/actions/workflows/codeql.yml)

**他の言語で読む:** [English](../../README.md) · [Polski](README.pl.md) · [中文](README.zh.md) · **日本語** · [한국어](README.ko.md) · [Español](README.es.md) · [Deutsch](README.de.md) · [Português](README.pt.md) · [Русский](README.ru.md)

![ライブダッシュボード：最初の取引からの口座損益、現在の判断、今回の実行コスト](../assets/dashboard-overview.webp)

**Semantic Signal** は実験的なトレーディングエージェントです。確定した足が閉じるたびに、市場指標・ニュース・決済済み取引の記憶をテキストモデルへ送り、その回答を決定論的なリスクルールで検証します。チャートはダッシュボードと Discord のためのもので、モデルの入力ではありません。以下の公開結果はすべてシミュレーションです。任意で有効にする注文転送には、別途エグゼキュータが必要です。

[ライブダッシュボード](https://semanticsignal.qrak.org) · [取引台帳](https://qrak.org/results/) · [1 サイクルの流れ](https://qrak.org/story/) · [ドキュメント](../README.md)

## 結果

**対象期間：** 2026-09-20 → 2026-12-06（78 日間）、BTC/USDC、4 時間足、シミュレーション資本 10 000 USDC。
**出典：** ボット自身の台帳を [`results/2026-12-08/`](../../results/2026-12-08) で凍結したもの。`python scripts/results_report.py --data-dir results/2026-12-08` で以下のボットの数値をすべて再出力できます。バイ・アンド・ホールドの列は Binance の klines からライブで取得します。

| 指標 | ボット | バイ・アンド・ホールド |
|---|---|---|
| リターン（グロス） | **+0.65%**（+$65.01） | **-42.90%** |
| 決済済み取引 | 25（有効 25 件）+ 除外 8 件（約定が未検証、または未執行） | — |
| 勝率 | 52.0%（13 勝 / 12 敗） | — |
| プロフィットファクター | 1.58 | — |
| シャープ / ソルティノ（取引単位、年率換算なし） | 0.21 / 0.35 | — |
| 最大ドローダウン | -0.35% | — |
| 最良 / 最悪の取引 | +7.29% / -8.68% | — |
| 推論コスト | $8.26（入力 14.8M / 出力 5.8M トークン） | — |
| 推論コスト控除後の純額 | +$56.75 | — |
| 分析回数 | 304 サイクル、中央値 226 秒、1 回 $0.0089 | — |

![同一期間におけるボットとバイ・アンド・ホールドの比較](../assets/results-vs-btc.png)

この 78 日間でボットのリターンは +0.65%、一方で原資産は 42.90% 下落しました。これは
有効な 25 取引での 43.5 ポイントであり、優位性の証拠にはなりません。
リターンは取引手数料を控除していません。統計では、約定を実際の市場で検証できなかった、
またはエントリーが執行されなかった 8 組を除外しています。上記のボットの数値はその凍結スナップショットに由来し、
ライブ台帳ではないため、ボットがサイクルを回すたびに変動することはありません。
手法・取引ごとの表・再現コマンド：
`python scripts/results_report.py --data-dir results/2026-12-08`。

## 再現可能なベンチマーク

`python scripts/replay_bench.py --data-dir results/2026-12-08` は凍結した台帳を、同じ 4 時間足の上で 5 つの機械的な決済・エントリールールに対して再実行します。ネットワークも API キーも不要です。

| 方式 | 取引数 | 勝率 | リターン | 手数料控除後 | プロフィットファクター | 最大ドローダウン |
|---|---|---|---|---|---|---|
| 記録どおり（モデルの決済） | 25 | 52.00% | +0.65% | +0.38% | 1.58 | -0.34% |
| 初期ストップとターゲットを記録された決済まで維持 | 25 | 56.00% | +0.73% | +0.46% | 1.79 | -0.30% |
| 新しい高安値なしで 6 本後に決済 | 25 | 56.00% | +0.55% | +0.28% | 1.47 | -0.40% |
| 初期ストップから 2 x ATR(14) のトレーリング、ターゲットなし | 25 | 56.00% | +1.07% | +0.80% | 2.23 | -0.30% |
| Donchian 20/10 ブレイクアウトと 2 x ATR(14) ストップ | 17 | 11.76% | -0.14% | -0.33% | 0.92 | -0.98% |
| 同一期間のバイ・アンド・ホールド | 1 | 0.00% | -42.90% | -43.15% | 0.00 | -42.90% |

同じ取引構造を持つランダムエントリーでは p5 -0.48%、p50 +0.02%、p95 +0.66% です。

手法・取引ごとの表・限界：[`results/bench/report.md`](../../results/bench/report.md)。

## クイックスタート

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
sh install.sh         # Linux/macOS。Windows では install.cmd を実行
```

インストーラーは Docker も管理者権限も必要としません。システムと CPU を検出し、専用の
Python 3.13 環境を作成して、`127.0.0.1` 上でペーパートレーディングを設定します。埋め込みモデルは
ダウンロードも読み込みもされません。取引の記憶は、宣言されたエントリー条件・根拠・新しさによって
決定論的に順位付けされます。

手動インストールも引き続きサポートされています：

```bash
git clone https://github.com/qrak/LLM_trader.git && cd LLM_trader
python -m venv .venv && source .venv/bin/activate  # Windows の場合： .venv\Scripts\Activate.ps1
pip install --no-compile -r requirements.txt -c constraints.txt
for f in config/*.ini.example; do cp "$f" "${f%.example}"; done  # 追跡対象のテンプレート。必要なら provider を編集
cp keys.env.example keys.env  # または provider のキーを 1 つ export。ローカルサーバーなら `provider = custom` でキー不要
python start.py               # ダッシュボードは http://localhost:8000
```

Python **3.13.x** のみ、API キー 1 つ（または OpenAI か Anthropic 互換のローカルサーバー）。
対応プラットフォームと鍵の一覧：[docs/SETUP.md](../SETUP.md)。

## さらに詳しく

- [機能と実装](../FEATURES.md) · [設定](../CONFIGURATION.md) · [ローカル設定パネル](../SETTINGS_PANEL.md)
- [コントリビュート](../../CONTRIBUTING.md) · [エージェント向け指示](../../AGENTS.md) · [セキュリティ](../../SECURITY.md) · [変更履歴](../../CHANGELOG.md)

テストスイート：収集済み 3,816 件。

```bash
python -m pytest tests -q  # 3,816 テスト、約 37 秒
```

## ライセンス

[MIT](../../LICENSE.md)。実験的なソフトウェアであり、投資助言ではありません。ペーパー結果は収益性を証明するものではありません。
