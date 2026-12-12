"""12x12 latent 的 VAE：只改空间粒度，其余与 2018 版一致。

原版 4 层 stride-2（96 -> 6x6），这里改成 3 层 stride-2 再补一层 stride-1
（96 -> 12x12），通道数与 latent 维度不变（256）。用于回答「VAE 那一行差
是重建目标的问题，还是 latent 太粗的问题」。

用法：
  python scripts/vae12.py train --out <输出目录> --epochs 30
"""
from __future__ import annotations

import argparse
import math, os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

BATCHES = [
    "runs", "runs_batch2", "runs_batch3", "runs_batch4", "runs_batch5",
    "runs_batch6", "runs_batch7", "runs_b8_newgoal", "runs_b9_alt20",
    "runs_b9_alt40", "runs_b10_alt20", "runs_b10_alt40", "runs_b11_alt20",
    "runs_b11_alt40", "runs_b11_newgoal", "runs_b12_goal", "runs_b12_explore",
]


def scan_episodes(data_root: Path, batches, camera="front_rgb", stride=3, extra_roots=None):
    out = {}
    roots = [data_root / b for b in batches] + [Path(p) for p in (extra_roots or [])]
    for root in roots:
        if not root.is_dir():
            continue
        for run in sorted(root.iterdir()):
            if not run.is_dir():
                continue
            for ep in sorted(run.glob("episode_*")):
                # 不再要求 result.json：near_out 批次里有若干航段只留了观测，
                # 它们同样在 v7 语料与划分里，跳过会让 VAE 少训一截。
                if not (ep / "observations").is_dir():
                    continue
                frames = sorted((ep / "observations").glob("*_%s.png" % camera))
                # 先按原始帧数判断，再抽稀。反过来会把只有 4 帧的航段抽成 1 帧后丢掉，
                # 而这些航段在 others / incoming 批次里是真实存在的。
                if len(frames) >= 4:
                    out[str(ep.relative_to(root.parent))] = frames[::stride]
    return out


class Frames(Dataset):
    """size 既可以是 96 这样的单值（方形），也可以是 (108, 192)。"""

    def __init__(self, episodes, size):
        self.items = [f for frames in episodes.values() for f in frames]
        if isinstance(size, (tuple, list)):
            self.hw = (int(size[0]), int(size[1]))
        else:
            self.hw = (int(size), int(size))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img = Image.open(self.items[i]).convert("RGB")
        if img.size != (self.hw[1], self.hw[0]):
            img = img.resize((self.hw[1], self.hw[0]), Image.BILINEAR)
        return torch.from_numpy(np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0)


class VAE12(nn.Module):
    """96x96 -> 12x12x256 的卷积 VAE，比原版少一次下采样。"""

    def __init__(self, latent=256, in_ch=3, size=96, width=2):
        super().__init__()
        self.size, self.latent = size, latent
        g = size // 8                     # 8 倍下采样 -> 12
        c1, c2, c3, c4 = 32 * width, 64 * width, 128 * width, 256 * width
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, c1, 4, 2, 1), nn.ReLU(True),   # 48
            nn.Conv2d(c1, c2, 4, 2, 1), nn.ReLU(True),      # 24
            nn.Conv2d(c2, c3, 4, 2, 1), nn.ReLU(True),      # 12
            nn.Conv2d(c3, c4, 3, 1, 1), nn.ReLU(True),      # 12
        )
        self.fc_mu = nn.Linear(c4 * g * g, latent)
        self.fc_logvar = nn.Linear(c4 * g * g, latent)
        self.fc_dec = nn.Linear(latent, c4 * g * g)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c4, c3, 4, 2, 1), nn.ReLU(True),   # 24
            nn.ConvTranspose2d(c3, c2, 4, 2, 1), nn.ReLU(True),   # 48
            nn.ConvTranspose2d(c2, c1, 4, 2, 1), nn.ReLU(True),   # 96
            nn.Conv2d(c1, in_ch, 3, 1, 1), nn.Sigmoid(),
        )
        self._g, self._c4 = g, c4

    def encode(self, x):
        h = self.encoder(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z):
        return self.decoder(self.fc_dec(z).view(-1, self._c4, self._g, self._g))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode(z), mu, logvar


class VAE12Wide(nn.Module):
    """非方形版：h x w -> (h/8) x (w/8) 的卷积网格。

    高度不一定是 8 的倍数（108 / 8 = 13.5），所以编码前把下缘与右缘按边缘复制
    补到 8 的倍数，解码后再裁回 h x w。补出来的像素是重复值，不带新信息。
    """

    def __init__(self, latent=256, in_ch=3, h=108, w=192, width=1):
        super().__init__()
        self.h, self.w = int(h), int(w)
        self.gh, self.gw = (self.h + 7) // 8, (self.w + 7) // 8
        c1, c2, c3, c4 = 32 * width, 64 * width, 128 * width, 256 * width
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, c1, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(c1, c2, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(c2, c3, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(c3, c4, 3, 1, 1), nn.ReLU(True),
        )
        self.fc_mu = nn.Linear(c4 * self.gh * self.gw, latent)
        self.fc_logvar = nn.Linear(c4 * self.gh * self.gw, latent)
        self.fc_dec = nn.Linear(latent, c4 * self.gh * self.gw)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c4, c3, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(c3, c2, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(c2, c1, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(c1, in_ch, 3, 1, 1), nn.Sigmoid(),
        )
        self._c4 = c4

    def _pad(self, x):
        dh = self.gh * 8 - self.h
        dw = self.gw * 8 - self.w
        return F.pad(x, (0, dw, 0, dh), mode="replicate") if (dh or dw) else x

    def encode(self, x):
        h = self.encoder(self._pad(x)).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z):
        y = self.decoder(self.fc_dec(z).view(-1, self._c4, self.gh, self.gw))
        return y[:, :, :self.h, :self.w]

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode(z), mu, logvar


def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    batches = args.batches
    if batches == ["auto"]:
        root = Path(args.data)
        batches = [p.name for p in sorted(root.iterdir())
                   if p.is_dir() and any(c.name.startswith("run_") for c in p.iterdir())]
        print("自动发现 %d 个批次目录" % len(batches), flush=True)
    eps = scan_episodes(Path(args.data), batches, "front_rgb", args.stride, args.extra_roots)
    if args.keep_list and args.val_list:
        # 固定划分：与 v7_vae 用同一份航段清单，除潜变量粒度外其余条件保持一致。
        # 清单写成 run/episode，扫描键是 <批次>/run/episode，按末两段对齐。
        by_norm = {"/".join(Path(k).parts[-2:]): v for k, v in eps.items()}
        keep = [s.strip() for s in Path(args.keep_list).read_text(encoding="utf-8").splitlines() if s.strip()]
        vall = [s.strip() for s in Path(args.val_list).read_text(encoding="utf-8").splitlines() if s.strip()]
        miss = [k for k in keep + vall if k not in by_norm]
        tr_eps = {k: by_norm[k] for k in keep if k in by_norm}
        val_eps = {k: by_norm[k] for k in vall if k in by_norm}
        print("按清单取语料：训练 %d 验证 %d（定位失败 %d）"
              % (len(tr_eps), len(val_eps), len(miss)), flush=True)
    else:
        keys = sorted(eps); random.Random(args.seed).shuffle(keys)
        n_val = max(1, int(len(keys) * 0.05))
        val_eps = {k: eps[k] for k in keys[:n_val]}
        tr_eps = {k: eps[k] for k in keys[n_val:]}
    print("航段 训练 %d 验证 %d 设备 %s" % (len(tr_eps), len(val_eps), device), flush=True)

    tl = DataLoader(Frames(tr_eps, args.hw), batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, pin_memory=True, drop_last=True)
    vl = DataLoader(Frames(val_eps, args.hw), batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True, drop_last=True)

    if args.hw[0] == args.hw[1]:
        model = VAE12(args.latent, size=args.hw[0], width=args.width).to(device)
    else:
        model = VAE12Wide(args.latent, h=args.hw[0], w=args.hw[1],
                          width=args.width).to(device)
    print("模型 %s | 输入 %dx%d | 网格 %s"
          % (type(model).__name__, args.hw[1], args.hw[0],
             getattr(model, "_g", None) or (model.gh, model.gw)), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = float("inf")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train(); rec = kld = 0.0; n = 0
        for x in tl:
            x = x.to(device)
            r, mu, lv = model(x)
            bce = F.mse_loss(r, x, reduction="sum")
            kl = -0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp())
            loss = bce + args.kl * kl
            opt.zero_grad(); loss.backward(); opt.step()
            rec += float(bce); kld += float(kl); n += x.shape[0]

        model.eval(); vrec = vn = 0; psnr = 0.0
        with torch.no_grad():
            for x in vl:
                x = x.to(device)
                r, _, _ = model(x)
                vrec += float(F.mse_loss(r, x, reduction="sum")); vn += x.shape[0]
                psnr = 10 * math.log10(1.0 / max(F.mse_loss(r, x).item(), 1e-10))
        val = vrec / max(1, vn)
        mark = ""
        if val < best:
            best = val
            torch.save({"args": {"latent": args.latent, "size": args.size, "width": args.width,
                                 "h": args.hw[0], "w": args.hw[1]},
                        "model": model.state_dict()}, out / "best.pt")
            mark = " *"
        print("epoch %3d  rec %.1f  kl %.1f  val %.1f  psnr %.2f  %ds%s"
              % (epoch, rec / max(1, n), kld / max(1, n), val, psnr, time.time() - t0, mark), flush=True)


def parse_size(s):
    """'96' -> (96, 96)；'192x108' -> (108, 192)。"""
    t = str(s).lower().replace("*", "x")
    if "x" in t:
        w, h = t.split("x")
        return int(h), int(w)
    return int(t), int(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--data", default=os.environ.get("WM_DATA_ROOT", str(Path(__file__).resolve().parents[2] / "wmdata")))
    ap.add_argument("--batches", nargs="*", default=BATCHES)
    ap.add_argument("--extra-roots", nargs="*", default=[str(Path(__file__).resolve().parents[2] / "wmdata" / "near_out")])
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", default="96",
                    help="96 这样的单值为方形；非方形写 192x108（宽x高）")
    ap.add_argument("--latent", type=int, default=256)
    ap.add_argument("--width", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--kl", type=float, default=0.2)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--keep-list", default="", help="固定训练航段清单，每行 run/episode")
    ap.add_argument("--val-list", default="", help="固定验证航段清单，每行 run/episode")
    a = ap.parse_args()
    a.hw = parse_size(a.size)
    train(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
