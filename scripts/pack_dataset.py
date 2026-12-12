"""把 ssl-depth 论文用到的 389 个航段打成一个纯数据集 tar。

包内只有 data/，没有任何说明文档、代码或权重。文件名与目录层级保持原始采集的样子，
所以任何按原始路径写的读取器都能直接用，不需要额外约定。

    包内：data/<batch>/<run>/<episode>/observations/NNNNNN_front_rgb.png
                                                   /NNNNNN_front_depth.npy
                                                   /NNNNNN_front_depth_valid.npy
                                      /transitions.jsonl
                                      /result.json
                                      /episode.json
                          /run.json

不带下视相机：所有脚本里都没有读取 down_* 的代码，为省 25 GB 没有打包。

用法：
    python scripts/pack_dataset.py --out <输出 tar 路径>
    python scripts/pack_dataset.py --out <输出 tar 路径> --dry-run
"""
from __future__ import annotations

import argparse
import os
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
WM = Path(os.environ.get("WM_DATA_ROOT", str(HERE.parent / "wmdata")))


def read_lists():
    segs = []
    for name in ("keep_v7.txt", "val_v7.txt"):
        p = HERE / "runs" / "vae_lists" / name
        for ln in p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln:
                segs.append(ln)
    return segs


def build_parent_map(root: Path, max_depth=2):
    m = {}
    for parent in sorted(p for p in root.iterdir() if p.is_dir()):
        for cur, dirs, _ in os.walk(parent):
            if len(Path(cur).relative_to(parent).parts) >= max_depth:
                dirs[:] = []
                continue
            for d in list(dirs):
                if d.startswith("run_"):
                    m.setdefault(d, []).append(parent)
    return m


def resolve(seg, parent_of):
    run, ep = seg.split("/")
    for par in parent_of.get(run, []):
        for cand in (par / run / ep, par / "runs" / run / ep, par / "runs2" / run / ep):
            if (cand / "observations").is_dir():
                return cand
    return None


def add_file(tar, name, path: Path):
    info = tar.gettarinfo(str(path), arcname=name)
    info.mode = 0o644
    with open(path, "rb") as f:
        tar.addfile(info, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "ssl_depth_v7_data.tar"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--segments", default=None,
                    help="只打这个文件里列出的航段（每行 <run>/<episode>）")
    a = ap.parse_args()

    if a.segments:
        segs = [l.strip() for l in Path(a.segments).read_text(encoding="utf-8").splitlines()
                if l.strip()]
    else:
        segs = read_lists()
    parent_of = build_parent_map(WM)
    jobs, missing = [], []
    for seg in segs:
        d = resolve(seg, parent_of)
        if d is None:
            missing.append(seg)
            continue
        jobs.append((seg, d))

    n_frames = 0
    n_bytes = 0
    for seg, d in jobs:
        for p in (d / "observations").glob("*_front_rgb.png"):
            n_frames += 1
            n_bytes += p.stat().st_size
        for p in (d / "observations").glob("*_front_depth*.npy"):
            n_bytes += p.stat().st_size
        for extra in ("transitions.jsonl", "result.json", "episode.json"):
            q = d / extra
            if q.is_file():
                n_bytes += q.stat().st_size

    print("航段 %d（缺 %d），帧 %d" % (len(jobs), len(missing), n_frames))
    print("预计 %0.2f GB" % (n_bytes / 2**30), flush=True)
    for m in missing[:5]:
        print("  缺:", m)
    if a.dry_run:
        return 0

    out = Path(a.out)
    t0 = time.time()
    with tarfile.open(out, "w", format=tarfile.PAX_FORMAT) as tar:
        done = 0
        for seg, d in jobs:
            batch = d.relative_to(WM).parts[0]
            base = "data/%s/%s" % (batch, seg)
            for name in ("transitions.jsonl", "result.json", "episode.json"):
                p = d / name
                if p.is_file():
                    add_file(tar, "%s/%s" % (base, name), p)
            obs = d / "observations"
            for p in sorted(obs.glob("*_front_rgb.png")):
                add_file(tar, "%s/observations/%s" % (base, p.name), p)
            for p in sorted(obs.glob("*_front_depth*.npy")):
                add_file(tar, "%s/observations/%s" % (base, p.name), p)
            done += 1
            if done % 20 == 0:
                print("  %3d/%d  %.1f min  %.2f GB"
                      % (done, len(jobs), (time.time() - t0) / 60, out.stat().st_size / 2**30),
                      flush=True)

    print("完成 %s  %.2f GB  用时 %.1f 分钟"
          % (out, out.stat().st_size / 2**30, (time.time() - t0) / 60))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
