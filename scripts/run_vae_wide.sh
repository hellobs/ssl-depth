#!/usr/bin/env bash
# 把 VAE 那一行换成与其余三行相同的输入（192x108），其余三行不动。
# 输入几何：源图 256x256 方形，四行统一 resize 到 192x108；VAE 的 8 倍下采样
# 要求高度能被 8 整除，108 不能，所以编码前把下缘复制补到 112，网格 24x14。
set -euo pipefail

PY="${PYTHON:-python}"
cd "$(dirname "$0")/.."

echo "== 1/4 训练宽幅 VAE（超参与 r12c 一致：latent 256, width 1, kl 1.0, 20 轮）"
"$PY" scripts/vae12.py train \
  --out "${WM_DATA_ROOT:-../wmdata}/vae_runs/w192" \
  --size 192x108 --epochs 20 --batch 16 --lr 1e-3 --kl 1.0 \
  --latent 256 --width 1 --workers 8 --stride 3 \
  --batches auto \
  --keep-list runs/vae_lists/keep_v7.txt \
  --val-list runs/vae_lists/val_v7.txt

echo "== 2/4 冻结编码器，只训解码头（与其余三行同协议，15 轮）"
"$PY" scripts/diag_backbone.py --backbone vae12w \
  --index cache/kept_all_v7.json --split-file runs/v7_split.json \
  --epochs 15 --out-name v7_vae12w

echo "== 3/4 决策级指标（9 米判据、五档阈值）"
"$PY" scripts/task_metric.py --split held \
  --index cache/kept_all_v7.json --split-file runs/v7_split.json \
  --only vae12w

echo "== 4/4 按距离分档的误差（表 tab:distance 的 VAE 列）"
"$PY" scripts/analyze_error.py --backbone vae12w --run runs/v7_vae12w \
  --index cache/kept_all_v7.json --split-file runs/v7_split.json

echo "== 完成：runs/v7_vae12w 下的 metrics.json / task_metric_held.json / error_analysis.json"
