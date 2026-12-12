"""任务级评估：把深度误差翻译成避障决策。

像素误差（δ1、AbsRel）非技术看不懂，但它有个等价说法：
真值说前面 7 米该刹车，模型看出来是 12 米于是没刹，这就是漏判，也是撞机的直接原因。

前方最近障碍距离取中心区域的低分位数（不是最小值，避免单个噪点）：
  横向中心 1/3、纵向中间 1/2，取 5% 分位。
阈值默认 9 米，与 AvoidController 的硬停距离一致。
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

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, f"{REPO}/scripts")
from diag_backbone import (CACHE, DepthHead, Frames, JepaBackbone,  # noqa: E402
                           ResnetBackbone, split)

THRESHOLDS = [6.0, 9.0, 12.0, 15.0, 20.0]
ROOT = Path(f"{REPO}")


def front_near(depth: np.ndarray) -> float:
    h, w = depth.shape
    roi = depth[h // 4: 3 * h // 4, w // 3: 2 * w // 3]
    roi = roi[np.isfinite(roi) & (roi > 0)]
    return float(np.percentile(roi, 5)) if roi.size else float("nan")


def build(backbone: str, run_dir: str):
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.4, 0)
    # 随机初始化的骨干不存权重（head.pt 只有 head 与 proj），必须用训练时的种子重建，
    # 否则每次跑都是另一份随机权重，指标是噪声。种子记在该目录 metrics.json 的 args.seed。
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
    elif backbone == "vae2018":
        from diag_backbone import CKPTS, VaeBackbone
        bb = VaeBackbone(CKPTS["vae2018"]).to(dev)
    elif backbone == "vae12c":
        from diag_backbone import CKPTS, Vae12Backbone
        bb = Vae12Backbone(CKPTS["vae12c"]).to(dev)
    elif backbone == "vae12w":
        from diag_backbone import CKPTS, Vae12WideBackbone
        bb = Vae12WideBackbone(CKPTS["vae12w"]).to(dev)
    else:
        from diag_backbone import CKPTS
        bb = JepaBackbone(None if backbone == "scratch" else CKPTS[backbone]).to(dev)
    head = DepthHead(192).to(dev)
    sd = torch.load(Path(run_dir) / "head.pt", map_location="cpu", weights_only=False)
    head.load_state_dict(sd["head"])
    if "proj" in sd and hasattr(bb, "proj"):
        bb.load_state_dict(sd["proj"], strict=False)
    if "backbone" in sd:
        # 端到端跑：编码器在训练里变了，head.pt 里存了训练后的骨干权重，
        # 必须恢复，否则重算用的是原始（未微调）编码器，决策指标与本次训练无关
        bb.load_state_dict(sd["backbone"], strict=False)
    bb.eval(); head.eval()
    return bb, head, dev


@torch.no_grad()
def collect(bb, head, dev, idx, eps):
    dl = DataLoader(Frames(idx, eps), batch_size=8, num_workers=0)
    gt_near, pr_near = [], []
    for rgb, disp_gt, mask in dl:
        rgb = rgb.to(dev)
        tok, th, tw = bb(rgb.unsqueeze(1))
        disp = head(tok, th, tw)
        pred_d = 1.0 / torch.clamp(disp.squeeze(1), min=1e-3)
        gt_d = 1.0 / torch.clamp(disp_gt.squeeze(1), min=1e-3)
        m = mask.squeeze(1) > 0.5
        for j in range(pred_d.shape[0]):
            g = gt_d[j].cpu().numpy(); p = pred_d[j].cpu().numpy(); mm = m[j].cpu().numpy()
            g = np.where(mm, g, np.nan); p = np.where(mm, p, np.nan)
            gt_near.append(front_near(g)); pr_near.append(front_near(p))
    return np.array(gt_near), np.array(pr_near)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["all", "held"],
                    help="all=全量（含训练帧）；held=仅验证+测试")
    ap.add_argument("--only", default=None,
                    help="只跑指定骨干（逗号分隔）。随机初始化的骨干不设种子重建会得到"
                         "与训练时不同的权重，全量重跑会覆盖掉正确结果")
    ap.add_argument("--index", default=None,
                    help="帧索引，默认 cache/kept_all.json；v5 用 cache/kept_all_v5.json")
    ap.add_argument("--split-file", default=None,
                    help="划分来源，默认用随包提供的 v7_split.json（train / test 两键）")
    ap.add_argument("--only-run", default=None,
                    help="只跑 run_dir 含该子串的条目，例如 v5_ 或 v4_")
    ap.add_argument("--run", default=None,
                    help="直接指定一个 run 目录（与 --backbone 搭配），"
                         "用于 v8_* 这类不在内置清单里的新跑")
    ap.add_argument("--backbone", default=None,
                    help="骨干名，与 --run 搭配，例如 resnet_scratch / vae12w")
    a = ap.parse_args()
    only = {x.strip() for x in a.only.split(",")} if a.only else None

    idx = json.loads(Path(a.index or CACHE).read_text(encoding="utf-8"))
    # 必须用训练时记录的划分：索引后来重建过（补采 9 段、清理 3 段），
    # 现算 split() 会与训练划分不一致，导致训练帧漏进留出集。
    sp = json.loads(Path(a.split_file or SPLIT_FILE).read_text(encoding="utf-8"))["split"]
    if a.split == "held":
        eps_all = sorted(set(sp["test"]))
    else:
        eps_all = sorted(idx["kept"])
    # 磁盘上确实有帧的航段才留：缺段的 observations 目录不存在，读帧会直接抛错
    from diag_backbone import ROOTS
    avail = [e for e in eps_all
             if any((r / e.split("/")[0] / e.split("/")[1] / "observations").is_dir()
                    for r in ROOTS)]
    if len(avail) != len(eps_all):
        print("  磁盘缺 %d 段，本次跳过：%s"
              % (len(eps_all) - len(avail),
                 ", ".join(e for e in eps_all if e not in avail)[:200]))
        eps_all = avail
    print("%s %d 趟 %d 帧"
          % (a.split, len(eps_all),
             sum(len(idx["kept"][e]) for e in eps_all)), flush=True)

    if a.run:
        if not a.backbone:
            raise SystemExit("--run 需要同时给 --backbone（决定用哪个骨干类重建）")
        jobs = [(a.backbone, a.run)]
    else:
        jobs = [("imagenet", "runs/v4_imagenet"),
                ("resnet_scratch", "runs/v4_resnet_scratch"),
                ("jepa", "runs/v4_jepa"),
                ("jepa_domain", "runs/v4_jepa_domain"),
                ("scratch", "runs/v4_scratch"),
                # v5：训练集扩到全盘的同一批骨干，val/test 不变
                ("imagenet", "runs/v5_imagenet"),
                ("resnet_scratch", "runs/v5_resnet_scratch"),
                ("scratch", "runs/v5_scratch"),
                ("jepa_domain_v5", "runs/v5_jepa_domain"),
                ("jepa_domain_v5_g4", "runs/v5_jepa_g4"),
                # v7：训练集 375 航段 / 43,271 帧，val/test 与 v5 完全一致
                ("imagenet", "runs/v7_imagenet"),
                ("resnet_scratch", "runs/v7_resnet_scratch"),
                ("scratch", "runs/v7_scratch"),
                ("jepa_domain_v7", "runs/v7_jepa_domain_v7"),
                ("vae2018", "runs/v7_vae2018"),
                ("vae12c", "runs/v7_vae12c"),
                ("vae12w", "runs/v7_vae12w")]
        if only:
            jobs = [(b, r) for b, r in jobs if b in only]

    for backbone, run_dir in jobs:
        if a.only_run and a.only_run not in run_dir:
            continue
        if not Path(run_dir).exists():
            print("跳过", backbone, "(缺少", run_dir, ")"); continue
        bb, head, dev = build(backbone, run_dir)
        g, p = collect(bb, head, dev, idx, eps_all)
        ok = np.isfinite(g) & np.isfinite(p)
        g, p = g[ok], p[ok]
        print("\n=== %s (n=%d 帧) ===" % (backbone, g.size))
        print("  真值前方距离：中位 %.1fm  5%%分位 %.1fm  <9m 占 %.0f%%"
              % (np.median(g), np.percentile(g, 5), 100 * (g < 9).mean()))
        print("  预测前方距离：中位 %.1fm  5%%分位 %.1fm  <9m 占 %.0f%%"
              % (np.median(p), np.percentile(p, 5), 100 * (p < 9).mean()))
        print("  绝对误差：中位 %.2fm  均值 %.2fm"
              % (np.median(np.abs(p - g)), np.abs(p - g).mean()))
        print("  %5s %8s %8s %8s %8s %10s" %
              ("阈值", "该刹且刹", "漏判", "误刹", "正确放行", "该刹识别率"))
        rec = {}
        for t in THRESHOLDS:
            dg, dp = g < t, p < t
            tp = int((dg & dp).sum()); fn = int((dg & ~dp).sum())
            fp = int((~dg & dp).sum()); tn = int((~dg & ~dp).sum())
            r = tp / max(1, tp + fn)
            print("  %5.0f %8d %8d %8d %8d %9.1f%%"
                  % (t, tp, fn, fp, tn, 100 * r))
            rec[t] = {"hit": tp, "miss": fn, "false": fp, "pass": tn, "recall": r}
        out = Path(run_dir) / ("task_metric%s.json"
                               % ("" if a.split == "all" else "_" + a.split))
        out.write_text(json.dumps({"backbone": backbone, "n": int(g.size),
                                   "gt_median": float(np.median(g)),
                                   "pr_median": float(np.median(p)),
                                   "by_threshold": rec}, ensure_ascii=False, indent=1),
                       encoding="utf-8")


if __name__ == "__main__":
    main()
