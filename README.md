# RLHF と DPO の比較

線形な真の報酬の上で、報酬モデルを挟む更新と、選好へ直接合わせる更新を比べます。言語モデルではありません。方策は入力 8 次元、出力 8 次元の小さいネットワークです。

`complexity_factor` が 1 のとき、選好ラベルは真の報酬の大小そのものです。1 より大きいとき、ラベルを `1 - 1/factor` の確率で反転します。評価は反転前の報酬で行います。

## 構成

```
rlhf/env.py         真の報酬と、ノイズ付き選好
rlhf/models.py      方策、報酬モデル、選好データセット
rlhf/train.py       報酬モデル、RLHF、DPO の更新
rlhf/experiment.py  二つの環境を回して図を書く
rlhf/__main__.py    シードを固定して実行する
```

## 使い方

```bash
pip install -r requirements.txt
python -m rlhf
```

図は `rlhf_vs_dpo_comparison.png` です。標準の反復は 3 回で、報酬モデル 30 epoch、方策 50 epoch です。
