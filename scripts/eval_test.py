"""在留出评测集（论文口径：测试集）上补算指标：从 run 目录的 head.pt 重建模型，
在 test 划分上跑 evaluate()，把结果写回 metrics.json 的 test 字段。

用法：
  python scripts/eval_test.py --backbone resnet_scratch --run runs/v8_resnet_scratch_ft
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
# 模型定义：优先用包内自带的 src/，否则回落到 WM_CODE_ROOT
_SRC = REPO / "src"
SRC = str(_SRC if _SRC.is_dir()
          else Path(os.environ.get("WM_CODE_ROOT", str(REPO.parent / "microwm"))) / "src")
sys.path.insert(0, SRC)
# 划分文件与帧索引：包内自带的优先
_SPLIT_LOCAL = REPO / "v7_split.json"
SPLIT_FILE = str(_SPLIT_LOCAL if _SPLIT_LOCAL.exists() else REPO / "runs" / "v7_split.json")
_INDEX_LOCAL = REPO / "cache" / "kept_all_v7.json"
INDEX_FILE = str(_INDEX_LOCAL if _INDEX_LOCAL.exists() else REPO / "cache" / "kept_all_v7.json")

import argparse
import json
import tempfile

import torch
from torch.utils.data import DataLoader

from diag_backbone import (DepthHead, Frames, JepaBackbone, ResnetBackbone,
                           Vae12WideBackbone, evaluate, load_split)

CACHE = Path(INDEX_FILE)
SPLIT = Path(SPLIT_FILE)


def build(backbone: str, run_dir: Path, dev: str):
    sd = torch.load(run_dir / "head.pt", map_location="cpu", weights_only=False)
    if backbone in ("resnet_scratch", "imagenet"):
        bb = ResnetBackbone(False, finetune=True).to(dev)
    elif backbone in ("scratch", "jepa_domain_v7"):
        # 用随机初始化的同架构实例即可：权重随后整体从 head.pt 恢复
        bb = JepaBackbone(None, finetune=True).to(dev)
    elif backbone == "vae12w":
        # VAE 的原始 ckpt 可能不在，但编码器权重已存进 head.pt，
        # 用同规格的随机实例拼一个临时 ckpt 出来即可
        from vae12 import VAE12Wide
        full = VAE12Wide(256, h=108, w=192, width=1)
        enc = {k[4:]: v for k, v in sd["backbone"].items() if k.startswith("enc.")}
        full.encoder.load_state_dict(enc)
        p = Path(tempfile.gettempdir()) / "eval_test_vae12w.pt"
        torch.save({"args": {"latent": 256, "h": 108, "w": 192, "width": 1},
                    "model": full.state_dict()}, p)
        bb = Vae12WideBackbone(p, finetune=True).to(dev)
    else:
        raise SystemExit("暂不支持的骨干：" + backbone)
    head = DepthHead(192).to(dev)
    head.load_state_dict(sd["head"])
    bb.load_state_dict(sd["backbone"], strict=False)
    bb.eval()
    head.eval()
    return bb, head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--index", default=str(CACHE))
    ap.add_argument("--split-file", default=str(SPLIT))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.cuda.set_per_process_memory_fraction(0.45, 0)
    run_dir = Path(a.run)
    idx = json.loads(Path(a.index).read_text(encoding="utf-8"))
    tr, te = load_split(idx, Path(a.split_file))
    if not te:
        print("留出评测集为空，检查 --split-file")
        return
    print("测试集 %d 段 / %d 帧" % (len(te), sum(len(idx["kept"][e]) for e in te)))

    bb, head = build(a.backbone, run_dir, dev)
    dl = DataLoader(Frames(idx, te), batch_size=a.batch, num_workers=a.workers,
                    pin_memory=(dev == "cuda"))
    tm = evaluate(bb, head, dl, dev)
    print("TEST d1 %.4f  absrel_med %.4f  rmse %.3f"
          % (tm["d1"], tm["absrel_med"], tm["rmse"]))

    mp = run_dir / "metrics.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["test"] = tm
    m["split"]["test"] = te
    mp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print("已写回", mp)


if __name__ == "__main__":
    main()
