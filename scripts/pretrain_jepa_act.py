"""域内 JEPA 自监督预训练，带逐帧动作条件。

与 pretrain_jepa.py 的差别只有一处：数据集多返回一个 4 维动作
（forward / right / down / yaw_rate，取采集时写下的 normalized_applied），
并把它作为 act_past 送进预测器。样本仍是相邻两帧（gap=1），因此每一帧
对应且只对应一个采集动作。

动作语义与 Predictor 的接口一致：帧 t 的动作，就是把机体从 t 推到 t+1 的
那条指令。预测 t+1 时，预测器看到的是 0..t 帧及其动作，act_future 的第一格
正是 a_t。这里 k=1，act_future[:, :0] 为空，所以只传 act_past 即可，但模型
要求两个参数同时非空才启用动作分支，故两个都传。

用法（先冒烟）：
    python scripts/pretrain_jepa_act.py --smoke
正式：
    python scripts/pretrain_jepa_act.py --steps 4000 --out runs/jepa_action
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_jepa as _pj  # noqa: E402
from pretrain_jepa import (  # noqa: E402
    DOWNSTREAM, REPO, assert_no_leak, find_obs, list_episodes,
    make_cfg, verify_loadable,
)

# 补全数据根目录。pretrain_jepa.ROOTS 是手工维护的清单，b9/b10/b12 等批次
# 不在其中；不补的话，按划分文件取到的 375 个训练航段会有一批定位失败。
_W = Path(_pj.DATA)
if _W.is_dir():
    for _r in sorted(_W.iterdir()):
        if _r.is_dir() and _r not in _pj.ROOTS and any(_r.glob("run_*")):
            _pj.ROOTS.append(_r)

sys.path.insert(0, str(Path(REPO).parents[1] / "microwm" / "src"))
from microwm.models.microwm import MicroJEPA  # noqa: E402

ACT_DIM = 4


def load_actions(path: Path) -> dict[int, list[float]]:
    """observation_id -> 4 维动作。取归一化后的施加值，量纲统一到 [-1,1]。"""
    acts: dict[int, list[float]] = {}
    if not path.exists():
        return acts
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            a = d.get("action") or {}
            v = a.get("normalized_applied") or a.get("applied")
            if not v or len(v) != ACT_DIM:
                continue
            acts[int(d["observation_id"])] = [float(x) for x in v]
    return acts


class ActionPairs(Dataset):
    """相邻两帧 + 前一帧那条指令。跨 episode 不组对。"""

    def __init__(self, eps: list[tuple[str, str]], img_h: int, img_w: int,
                 limit: int = 0):
        self.img_h, self.img_w = img_h, img_w
        self.items: list[tuple[str, str, str, str, list[float]]] = []
        self.n_no_act = 0
        self.n_no_trans = 0
        for run, ep in eps:
            obs = find_obs(run, ep)
            stems = sorted(p.name[:6] for p in obs.glob("*_front_rgb.png"))
            tr = obs.parent / "transitions.jsonl"
            if not tr.exists():
                self.n_no_trans += 1
                continue
            acts = load_actions(tr)
            for a, b in zip(stems, stems[1:]):
                k = int(a)
                if k not in acts:
                    self.n_no_act += 1
                    continue
                self.items.append((run, ep, a, b, acts[k]))
        if limit:
            random.Random(0).shuffle(self.items)
            self.items = self.items[:limit]

    def __len__(self) -> int:
        return len(self.items)

    def _read(self, run, ep, stem) -> torch.Tensor:
        p = find_obs(run, ep) / f"{stem}_front_rgb.png"
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        rgb = cv2.resize(bgr, (self.img_w, self.img_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        return torch.from_numpy(rgb).permute(2, 0, 1)

    def __getitem__(self, i):
        run, ep, a, b, act = self.items[i]
        return (self._read(run, ep, a), self._read(run, ep, b),
                torch.tensor(act, dtype=torch.float32))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="")
    ap.add_argument("--run-list", type=Path, default=None)
    ap.add_argument("--split-file", type=Path, default=None)
    ap.add_argument("--skip-runs", default="")
    ap.add_argument("--img-h", type=int, default=DOWNSTREAM["img_h"])
    ap.add_argument("--img-w", type=int, default=DOWNSTREAM["img_w"])
    ap.add_argument("--patch", type=int, default=DOWNSTREAM["patch"])
    ap.add_argument("--dim", type=int, default=DOWNSTREAM["dim"])
    ap.add_argument("--depth", type=int, default=DOWNSTREAM["depth"])
    ap.add_argument("--heads", type=int, default=DOWNSTREAM["heads"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=f"{REPO}/runs/jepa_action")
    a = ap.parse_args()

    if a.smoke:
        a.img_h, a.img_w, a.patch, a.dim, a.depth, a.heads = 108, 192, 6, 96, 2, 4
        a.epochs, a.steps, a.batch, a.limit = 1, 0, 2, 6
        a.workers = 0
        a.out = f"{REPO}/runs/smoke_jepa_act"
        dev = "cpu"
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"

    tok = (a.img_h // a.patch) * (a.img_w // a.patch)
    runs = [s.strip() for s in a.runs.split(",") if s.strip()]
    if a.run_list is not None:
        runs = [ln.split("#")[0].strip() for ln in a.run_list.read_text(encoding="utf-8").splitlines()]
        runs = [s for s in runs if s]
    skip = [s.strip() for s in a.skip_runs.split(",") if s.strip()]
    eps = list_episodes(runs or None, skip or None)
    if a.split_file is not None:
        # 语料直接取划分文件的 train 列表：与论文的 375 段逐段一致，
        # 不依赖 ROOTS 扫描到哪些批次。再跑一遍自检确认与 val/test 零重叠。
        sp = json.loads(a.split_file.read_text(encoding="utf-8"))["split"]
        eps = [tuple(s.split("/")) for s in sp["train"]]
        print("语料取自划分文件 train 列表：%d 航段" % len(eps), flush=True)
        assert_no_leak(eps, a.split_file)

    ds = ActionPairs(eps, a.img_h, a.img_w, a.limit)
    if len(ds) == 0:
        raise SystemExit("没有可用帧对：检查 --runs 与 transitions.jsonl")
    print("episodes %d | pairs %d | 缺动作 %d | 缺 transitions 的航段 %d | token %d"
          % (len(eps), len(ds), ds.n_no_act, ds.n_no_trans, tok), flush=True)

    cfg = make_cfg(a.img_h, a.img_w, a.patch, a.dim, a.depth, a.heads)
    cfg["model"]["use_actions"] = True
    cfg["model"]["act_dim"] = ACT_DIM
    model = MicroJEPA(cfg).to(dev)
    print("encoder %.2fM | total %.2fM | act_dim %d"
          % (sum(p.numel() for p in model.encoder.parameters()) / 1e6,
             sum(p.numel() for p in model.parameters()) / 1e6, ACT_DIM), flush=True)

    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                    drop_last=True, persistent_workers=a.workers > 0,
                    prefetch_factor=4 if a.workers > 0 else None,
                    pin_memory=(dev == "cuda"))
    if len(dl) == 0:
        raise SystemExit("帧对数（%d）少于 batch（%d）" % (len(ds), a.batch))

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.steps if a.steps else a.epochs * len(dl)
    epochs = max(1, (steps + len(dl) - 1) // len(dl))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    print("steps %d (~%d epoch x %d batch)" % (steps, epochs, len(dl)), flush=True)

    done = 0
    for ep in range(epochs):
        t0, run_loss = time.time(), 0.0
        for i, (past, future, act) in enumerate(dl):
            if done >= steps:
                break
            past = past.unsqueeze(1).to(dev, non_blocking=True)
            future = future.unsqueeze(1).to(dev, non_blocking=True)
            act = act.unsqueeze(1).to(dev, non_blocking=True)     # [B,1,4]
            out = model(past, future, act_past=act, act_future=act)
            loss = out["loss"]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            model.update_teacher()
            done += 1
            run_loss = 0.9 * run_loss + 0.1 * float(loss.detach()) if i else float(loss.detach())
            if a.smoke:
                print("  step %d loss %.4f pred %.4f"
                      % (done, float(loss.detach()), float(out["pred"])), flush=True)
            if done % 100 == 0:
                print("  step %d/%d loss %.4f pred %.4f  %.0fs"
                      % (done, steps, run_loss, float(out["pred"]), time.time() - t0),
                      flush=True)
        print("epoch %d/%d loss %.4f  %.1fs" % (ep + 1, epochs, run_loss, time.time() - t0), flush=True)
        if done >= steps:
            break

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg, "step": done,
                "runs": runs or "all", "actions": "normalized_applied"},
               out / "jepa.pt")
    (out / "meta.json").write_text(json.dumps(
        {"cfg": cfg, "runs": runs or "all", "skip": skip or None, "pairs": len(ds),
         "steps": done, "episodes": len(eps), "act_dim": ACT_DIM},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out / "jepa.pt", flush=True)
    verify_loadable(out / "jepa.pt")


if __name__ == "__main__":
    main()
