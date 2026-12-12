# -*- coding: utf-8 -*-
"""实测单帧推理延迟：v7_jepa_domain_v7 的编码器 + 同一个解码头。

协议：输入 108x192、batch 1、float32、no_grad；两档各自预热 30 次后计时 200 次，
取中位数与 95 分位。GPU 每步 synchronize，否则测到的是入队时间。
结果写到 runs/latency.json，供图和正文引用。

用法：
  python scripts/bench_latency.py
"""
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_backbone as D  # noqa: E402


def bench(bb, head, dev, n=200, warm=30):
    bb.to(dev)
    head.to(dev)
    x = torch.randn(1, 1, 3, D.IMG_H, D.IMG_W, device=dev)
    with torch.no_grad():
        for _ in range(warm):
            tok, th, tw = bb(x)
            head(tok, th, tw)
        if dev == "cuda":
            torch.cuda.synchronize()
        ts = []
        with torch.no_grad():
            for _ in range(n):
                t0 = time.perf_counter()
                tok, th, tw = bb(x)
                head(tok, th, tw)
                if dev == "cuda":
                    torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return {"median_ms": round(statistics.median(ts), 2),
            "p95_ms": round(ts[min(len(ts) - 1, int(0.95 * n))], 2),
            "n": n, "warmup": warm}


def main():
    bb = D.JepaBackbone(D.CKPTS["jepa_domain_v7"])
    head = D.DepthHead(192)
    bb.eval()
    head.eval()

    out = {
        "model": "v7_jepa_domain_v7 encoder + DepthHead(192)",
        "input": "1x1x3x%d x %d" % (D.IMG_H, D.IMG_W),
        "params_encoder": sum(p.numel() for p in bb.enc.parameters()),
        "params_head": sum(p.numel() for p in head.parameters()),
        "gpu": bench(bb, head, "cuda") if torch.cuda.is_available() else None,
        "cpu": bench(bb, head, "cpu"),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
    }
    p = Path(__file__).resolve().parents[1] / "runs/latency.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
