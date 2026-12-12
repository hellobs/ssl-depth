# -*- coding: utf-8 -*-
"""留出评测集（论文口径：测试集）上的误差分层与避障判据评测。

划分只有 train / test 两键：test 即留出评测集（14 段 / 1,641 帧），
论文表 2、表 3 的全部数字都在它上面算，本脚本就产出这个口径的结果。

产出两个文件，结构与 analyze_error.py / task_metric.py 完全一致，便于下游脚本直接读：
  runs/<run>/error_analysis_val.json    分档误差（按真值中位距离分四档）
  runs/<run>/task_metric_val.json       阈值判定（该触发且触发 / 漏判 / 误触发 / 正确放行）

文件名里的 _val 是历史字段名（与 runs/*/metrics.json 的 best_val、val_* 一致），
指的就是现在的留出评测集，不要按文件名去猜它对应哪一批数据。

用法：
  python scripts/eval_val_split.py --backbone resnet_scratch --run runs/v7_resnet_scratch
  python scripts/eval_val_split.py --backbone vae12w --run runs/v9_vae12w_frozen
"""
from __future__ import annotations

# --- 路径解析（不写死本机绝对路径）---
import os as _os
from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[1])
DATA = str(_Path(_os.environ.get("WM_DATA_ROOT", _Path(__file__).resolve().parents[2] / "wmdata")))
MICROW = str(_Path(_os.environ.get("WM_CODE_ROOT", _Path(__file__).resolve().parents[2] / "microwm")))
# 划分文件：包内自带的 v7_split.json 优先，否则用仓库的 runs/v7_split.json
_SPLIT_LOCAL = _Path(__file__).resolve().parents[1] / "v7_split.json"
SPLIT_FILE = str(_SPLIT_LOCAL if _SPLIT_LOCAL.exists()
                  else _Path(__file__).resolve().parents[1] / "runs" / "v7_split.json")
# ---

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.utils.data as tud

sys.path.insert(0, f"{REPO}/scripts")
from diag_backbone import (CACHE, CKPTS, ROOTS, DepthHead, Frames,  # noqa: E402
                           JepaBackbone, ResnetBackbone, load_split)

BINS = [(0, 10), (10, 20), (20, 40), (40, 81)]
THRESHOLDS = [6.0, 9.0, 12.0, 15.0, 20.0]


def build(backbone, run_dir):
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.4, 0)
    # 随机初始化的骨干不存权重，必须用训练时的种子重建，否则指标是噪声
    mp = Path(run_dir) / "metrics.json"
    seed = 0
    if mp.exists():
        seed = int(json.loads(mp.read_text(encoding="utf-8")).get("args", {}).get("seed", 0))
    torch.manual_seed(seed)
    if backbone in ("imagenet", "resnet_scratch"):
        bb = ResnetBackbone(backbone == "imagenet").to(dev)
    elif backbone == "resnet_visdrone":
        from diag_backbone import load_resnet_visdrone
        bb = ResnetBackbone(False).to(dev)
        load_resnet_visdrone(bb)
    elif backbone in ("vae2018", "vae12c", "vae12w"):
        from diag_backbone import Vae12WideBackbone, VaeBackbone, Vae12Backbone
        cls = {"vae2018": VaeBackbone, "vae12c": Vae12Backbone,
               "vae12w": Vae12WideBackbone}[backbone]
        bb = cls(CKPTS[backbone]).to(dev)
    else:
        bb = JepaBackbone(None if backbone == "scratch" else CKPTS[backbone]).to(dev)
    head = DepthHead(192).to(dev)
    sd = torch.load(Path(run_dir) / "head.pt", map_location="cpu", weights_only=False)
    head.load_state_dict(sd["head"])
    if "proj" in sd and hasattr(bb, "proj"):
        bb.load_state_dict(sd["proj"], strict=False)
    if "backbone" in sd:
        # 端到端跑：编码器在训练里变了，必须恢复训练后的权重
        bb.load_state_dict(sd["backbone"], strict=False)
    bb.eval()
    head.eval()
    return bb, head, dev


def front_near(depth):
    """中心区域 5% 分位：横向中心 1/3、纵向中间 1/2。"""
    h, w = depth.shape
    roi = depth[h // 4: 3 * h // 4, w // 3: 2 * w // 3]
    roi = roi[np.isfinite(roi) & (roi > 0)]
    return float(np.percentile(roi, 5)) if roi.size else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--index", default=None)
    ap.add_argument("--split-file", default=None)
    a = ap.parse_args()

    idx = json.loads(Path(a.index or CACHE).read_text(encoding="utf-8"))
    tr, val = load_split(idx, Path(a.split_file) if a.split_file else None)
    # 再按磁盘实际存在的 observations 目录过滤一次：索引里有、盘上没有的段读帧会崩
    val = [e for e in val
           if any((r / e.split("/")[0] / e.split("/")[1] / "observations").is_dir()
                  for r in ROOTS)]
    print("测试集 %d 段 / %d 帧" % (len(val), sum(len(idx["kept"][e]) for e in val)), flush=True)

    bb, head, dev = build(a.backbone, a.run)
    ds = Frames(idx, val)
    dl = tud.DataLoader(ds, batch_size=8, num_workers=0)

    rows, g_near, p_near = [], [], []
    k = 0
    with torch.no_grad():
        for rgb, disp_gt, mask in dl:
            tok, th, tw = bb(rgb.to(dev).unsqueeze(1))
            disp = head(tok, th, tw)
            pd = (1.0 / torch.clamp(disp.squeeze(1), min=1e-3)).cpu().numpy()
            gd = (1.0 / torch.clamp(disp_gt.squeeze(1), min=1e-3)).numpy()
            mm = (mask.squeeze(1) > 0.5).numpy()
            for j in range(pd.shape[0]):
                ep, stem = ds.items[k]
                k += 1
                m = mm[j] & np.isfinite(gd[j])
                if m.sum() < 100:
                    continue
                p, g = pd[j][m], gd[j][m]
                arr = ((rgb[j].permute(1, 2, 0).numpy() * 0.5 + 0.5) * 255
                       ).clip(0, 255).astype(np.uint8)
                gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
                rows.append({"ep": ep, "stem": stem, "n": int(m.sum()),
                             "absrel": float(np.mean(np.abs(p - g) / g)),
                             "d1": float((np.maximum(p / g, g / p) < 1.25).mean()),
                             "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
                             "gt_med": float(np.median(g)),
                             "sky": float((g > 55).mean()),
                             "tex": float(cv2.Laplacian(gray, cv2.CV_32F).var())})
                gn = np.where(mm[j], gd[j], np.nan)
                pn = np.where(mm[j], pd[j], np.nan)
                g_near.append(front_near(gn))
                p_near.append(front_near(pn))

    out = Path(a.run)
    # ---- 分档误差 ----
    ea = {"n": len(rows), "by_bin": {}, "by_ep": {}, "worst": []}
    print("\n=== 按真值中位距离分档 ===")
    print("%-10s %5s %9s %7s %8s %8s" % ("区间", "帧数", "AbsRel", "δ1", "RMSE", "δ1<0.5占比"))
    for lo, hi in BINS:
        sub = [r for r in rows if lo <= r["gt_med"] < hi]
        if not sub:
            continue
        e = np.mean([r["absrel"] for r in sub])
        d = np.mean([r["d1"] for r in sub])
        m = np.mean([r["rmse"] for r in sub])
        bad = np.mean([r["d1"] < 0.5 for r in sub])
        print("%-10s %5d %9.3f %7.3f %8.2f %11.0f%%"
              % ("%d-%d m" % (lo, hi), len(sub), e, d, m, 100 * bad))
        ea["by_bin"]["%d-%d" % (lo, hi)] = {
            "n": len(sub), "absrel": float(e), "d1": float(d),
            "rmse": float(m), "frac_bad": float(bad)}
    by_ep = {}
    for r in rows:
        by_ep.setdefault(r["ep"], []).append(r)
    st = sorted(((e, float(np.mean([x["absrel"] for x in v])),
                  float(np.mean([x["d1"] for x in v])), len(v))
                 for e, v in by_ep.items()), key=lambda z: z[1])
    for e, ab, d1, n in st:
        ea["by_ep"][e] = {"n": n, "absrel": ab, "d1": d1}
    ea["worst"] = sorted(rows, key=lambda z: -z["absrel"])[:8]
    (out / "error_analysis_val.json").write_text(
        json.dumps(ea, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 阈值判定 ----
    g = np.array(g_near)
    p = np.array(p_near)
    ok = np.isfinite(g) & np.isfinite(p)
    g, p = g[ok], p[ok]
    thr = {}
    print("\n=== 阈值判定（%d 帧）===" % g.size)
    print("%5s %8s %8s %8s %8s %10s %8s"
          % ("阈值", "该触发且触发", "漏判", "误触发", "正确放行", "识别率", "精确率"))
    for t in THRESHOLDS:
        dg, dp = g < t, p < t
        tp = int((dg & dp).sum())
        fn = int((dg & ~dp).sum())
        fp = int((~dg & dp).sum())
        tn = int((~dg & ~dp).sum())
        rec = tp / max(1, tp + fn)
        pre = tp / max(1, tp + fp)
        print("%5.0f %8d %8d %8d %8d %9.1f%% %7.1f%%"
              % (t, tp, fn, fp, tn, 100 * rec, 100 * pre))
        thr["%.1f" % t] = {"hit": tp, "miss": fn, "false": fp, "pass": tn,
                           "recall": rec, "precision": pre}
    (out / "task_metric_val.json").write_text(
        json.dumps({"backbone": a.backbone, "n": int(g.size),
                    "gt_median": float(np.median(g)),
                    "pr_median": float(np.median(p)),
                    "by_threshold": thr}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print("\n写入 %s / error_analysis_val.json 与 task_metric_val.json" % out)


if __name__ == "__main__":
    main()
