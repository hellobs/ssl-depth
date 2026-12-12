# -*- coding: utf-8 -*-
"""VisDrone 上预训练 ResNet18（供下游单目深度用）。

与下游严格同规格：输入 192×108、归一化方式与 diag_backbone.ResnetBackbone 一致
（输入 [-1,1] -> (x*0.5+0.5-mean)/std），权重以 body.state_dict() 存盘，
可以直接 load 进 ResnetBackbone.body。

数据：VisDrone 2019-MOT 的 processed/{train,val}，每个序列一个目录，
    images.npy  (N,108,192,3) uint8
    boxes.npz   frame/cls/xywh（xywh 已归一化）
标签：每帧取众数类别（VisDrone MOT 的 10 类：1 人、2 移动车、3 静止车、4 公交、
      5 卡车、6 拖车、7 三轮、8 蓬三轮、9 摩托、10 机动三轮），无标注的帧跳过。

数据目录由环境变量 VD_ROOT 指定，默认取仓库同级目录下的 data/visdrone/processed；
也可以用 --data 直接指定。

用法：
  python scripts/pretrain_resnet_visdrone.py --epochs 20 --out runs/resnet_visdrone
"""
from __future__ import annotations

import os as _os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# VisDrone 根目录：环境变量优先，其次仓库同级的 data/visdrone/processed
VD_DEFAULT = Path(_os.environ.get(
    "VD_ROOT", str(REPO.parent / "data" / "visdrone" / "processed")))

import argparse
import json
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

IMG_H, IMG_W = 108, 192
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
NCLS = 10


class VDSeqDataset(Dataset):
    """把 (images.npy, boxes.npz) 的序列摊平成逐帧样本，标签取帧内众数类别。"""

    def __init__(self, root: Path, split: str, train: bool = True, aug: bool = True):
        self.items = []
        self.train = train
        self.aug = aug
        seqs = sorted([p for p in (root / split).iterdir()
                       if p.is_dir() and (p / "images.npy").exists()])
        for s in seqs:
            imgs = np.load(s / "images.npy", mmap_mode="r")
            boxes = np.load(s / "boxes.npz")
            fr, cl = boxes["frame"], boxes["cls"]
            per_frame = {}
            for f, c in zip(fr.tolist(), cl.tolist()):
                if 1 <= c <= NCLS:
                    per_frame.setdefault(f, []).append(c - 1)
            for f in range(imgs.shape[0]):
                cs = per_frame.get(f)
                if not cs:
                    continue
                cnt = np.bincount(np.asarray(cs, dtype=np.int64), minlength=NCLS)
                self.items.append((str(s), int(f), int(cnt.argmax())))
        self.cache = {}

    def __len__(self):
        return len(self.items)

    def _get(self, seq: str, f: int):
        arr = self.cache.get(seq)
        if arr is None:
            arr = np.load(Path(seq) / "images.npy", mmap_mode="r")
            if len(self.cache) > 8:
                self.cache.clear()
            self.cache[seq] = arr
        return arr[f]

    def __getitem__(self, i):
        seq, f, y = self.items[i]
        img = np.asarray(self._get(seq, f))          # (108,192,3) uint8
        if self.aug:
            if random.random() < 0.5:
                img = img[:, ::-1]
            h, w = img.shape[:2]
            s = random.uniform(0.8, 1.0)
            ch, cw = int(h * s), int(w * s)
            y0 = random.randint(0, h - ch)
            x0 = random.randint(0, w - cw)
            img = img[y0:y0 + ch, x0:x0 + cw]
            img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
            if random.random() < 0.5:               # 轻微亮度对比度抖动
                a = random.uniform(0.85, 1.15)
                b = random.uniform(-12, 12)
                img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        else:
            img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        x = x * 2.0 - 1.0                        # -> [-1,1]，与下游一致
        return x, torch.tensor(y, dtype=torch.long)


class Net(nn.Module):
    """body 的结构与 ResnetBackbone.body 完全相同（Sequential(children[:-2])）。"""

    def __init__(self, ncls: int = NCLS, pretrained: bool = True):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        w = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = resnet18(weights=w)
        self.body = nn.Sequential(*list(r.children())[:-2])   # -> [B,512,h,w]
        self.fc = nn.Linear(512, ncls)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x * 0.5 + 0.5 - self.mean) / self.std   # [-1,1] -> ImageNet 标准化
        f = self.body(x)
        f = torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
        return self.fc(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--out", default="runs/resnet_visdrone")
    ap.add_argument("--scratch", action="store_true", help="不使用 ImageNet 起点")
    ap.add_argument("--data", default=None,
                    help="VisDrone processed 根目录（默认取环境变量 VD_ROOT 或仓库同级的 data/visdrone/processed）")
    a = ap.parse_args()

    vd = Path(a.data) if a.data else VD_DEFAULT
    if not (vd / "train").is_dir():
        raise SystemExit("找不到 VisDrone 数据目录：%s\n"
                         "请用 --data 指定，或设置环境变量 VD_ROOT。" % vd)

    out = Path(REPO) / a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    tr = VDSeqDataset(vd, "train", train=True, aug=True)
    va = VDSeqDataset(vd, "val", train=False, aug=False)
    print("训练帧 %d / 验证帧 %d" % (len(tr), len(va)), flush=True)
    dl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=4,
                    drop_last=True, persistent_workers=True)
    dlv = DataLoader(va, batch_size=a.batch, shuffle=False, num_workers=2)

    dev = "cuda"
    net = Net(pretrained=not a.scratch).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = max(1, len(dl)) * a.epochs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps,
                                              pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    best = 0.0
    hist = []
    for ep in range(a.epochs):
        net.train()
        t0 = time.time()
        tot = n = 0
        correct = 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_ = net(x)
                loss = crit(out_, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            tot += loss.item() * y.size(0)
            n += y.size(0)
            correct += (out_.argmax(1) == y).sum().item()
        # 验证
        net.eval()
        vt = vn = vc = 0
        with torch.no_grad():
            for x, y in dlv:
                x, y = x.to(dev), y.to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = net(x)
                    l = crit(o, y)
                vt += l.item() * y.size(0)
                vn += y.size(0)
                vc += (o.argmax(1) == y).sum().item()
        tr_acc = correct / max(1, n)
        va_acc = vc / max(1, vn)
        hist.append({"epoch": ep + 1, "train_loss": tot / max(1, n), "train_acc": tr_acc,
                     "val_loss": vt / max(1, vn), "val_acc": va_acc})
        print("epoch %2d  train loss %.4f acc %.3f | val loss %.4f acc %.3f  (%.0f s)"
              % (ep + 1, tot / max(1, n), tr_acc, vt / max(1, vn), va_acc, time.time() - t0),
              flush=True)
        if va_acc >= best:
            best = va_acc
            torch.save({"body": net.body.state_dict(), "cls": net.fc.state_dict(),
                        "val_acc": va_acc, "epoch": ep + 1}, out / "resnet18_visdrone.pt")
            (out / "history.json").write_text(json.dumps(hist, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    print("最佳验证准确率 %.4f -> %s" % (best, out / "resnet18_visdrone.pt"), flush=True)


if __name__ == "__main__":
    main()
