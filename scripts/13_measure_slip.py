# -*- coding: utf-8 -*-
"""滑移长度测量（独立脚本，不并入 02_measure.py）。

    python scripts/13_measure_slip.py <根目录或组目录> [--group a,b]
        [--frames 0,39] [--random 4] [--out slip_length] [--review] [--force]

输出 <组>/<out>/{result.json, per_frame.csv, f<帧号>.png（--review 时）}。
"""
import argparse
import csv
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jetreflect import pipeline, slip  # noqa: E402
from jetreflect.io_utils import imread, read_json, write_json  # noqa: E402


def _px_per_mm(group_dir, cfg):
    base = read_json(os.path.join(group_dir, "baseline.json")) or {}
    for k in ("diameter_px_per_mm", "px_per_mm"):
        v = base.get(k)
        if v:
            return float(v)
    return float(cfg.get("px_per_mm") or 0.0)


def _rows_from_angles(group, out_name="jet_angle"):
    """02 的结果（若存在）按帧号索引，用于复用冲击点。"""
    p = os.path.join(group["dir"], out_name, "result.json")
    js = read_json(p) or {}
    rows = {}
    for r in js.get("frames") or []:
        rows[int(r.get("frame", -1))] = r
    return rows


class _Progress(object):
    """终端进度条（\\r 覆盖同一行）。"""

    def __init__(self, total, label="", width=26, interval=0.12):
        self.total = max(1, int(total))
        self.label = label[:18]
        self.width = int(width)
        self.interval = float(interval)
        self.t0 = time.time()
        self._last = -1e9
        self.stream = sys.stdout
        self.tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        self._last_done = -1

    def _fmt(self, done, elapsed):
        rate = done / elapsed if elapsed > 1e-6 else 0.0
        eta = (self.total - done) / rate if rate > 1e-9 else 0.0
        frac = min(1.0, done / float(self.total))
        if self.tty:
            fill = int(round(frac * self.width))
            bar = "#" * fill + "-" * (self.width - fill)
            return ("  %-18s [%s] %4d/%d %5.1f%% %5.1f f/s ETA %02d:%02d"
                    % (self.label, bar, done, self.total, 100.0 * frac,
                       rate, int(eta) // 60, int(eta) % 60))
        return ("  %-18s %4d/%d %5.1f%% %5.1f f/s ETA %02d:%02d"
                % (self.label, done, self.total, 100.0 * frac,
                   rate, int(eta) // 60, int(eta) % 60))

    def update(self, done, force=False):
        now = time.time()
        if not force and now - self._last < self.interval and done < self.total:
            return
        self._last = now
        self._last_done = int(done)
        text = self._fmt(done, now - self.t0)
        if self.tty:
            self.stream.write("\r" + text)
        else:
            self.stream.write(text + "\n")
        self.stream.flush()

    def finish(self):
        if self._last_done != self.total:
            self.update(self.total, force=True)
        elif self.tty:
            self.stream.write("\n")
            self.stream.flush()


def _measure_one(scene, path, frame, row, params, ppm):
    """进程池里跑的：一帧滑移长度（顶层函数，Windows spawn 需要可 pickle）。"""
    return slip.measure(scene, path, frame=frame, row=row,
                        params=params, px_per_mm=ppm)


def _flag_outliers(rows, k=3, rel=0.35, abs_px=8.0):
    """时间一致性：和前后各 k 帧的中位数差太多的孤立跳变标记出来（outlier=1）。

    只做标记，不改数值；汇总/统计里跳过 outlier 帧。
    """
    ok = [r for r in rows if r.get("status") == "ok"
          and r.get("slip_px") is not None]
    vals = [float(r["slip_px"]) for r in ok]
    for j, r in enumerate(ok):
        nb = [vals[i] for i in range(max(0, j - k), min(len(ok), j + k + 1))
              if i != j]
        r["outlier"] = 0
        if len(nb) < 2:
            continue
        nb.sort()
        med = nb[len(nb) // 2]
        if abs(vals[j] - med) > max(abs_px, rel * abs(med)):
            r["outlier"] = 1


def run(root, group, cfg, frames=None, n_random=None, out_name="slip_length",
        review=False, force=False, seed=0, verbose=True, workers=None):
    scene, why = pipeline.build_scene(group, cfg)
    if scene is None:
        print("  [fail] %-22s %s" % (group["label"], why))
        return None
    images = group["images"]
    if frames:
        idx = [int(i) for i in frames if 0 <= int(i) < len(images)]
    elif n_random:
        rng = random.Random(seed)
        k = min(int(n_random), len(images))
        idx = sorted(rng.sample(range(len(images)), k))
    else:
        idx = list(range(len(images)))
    od = os.path.join(group["dir"], out_name)
    os.makedirs(od, exist_ok=True)
    res_path = os.path.join(od, "result.json")
    if os.path.exists(res_path) and not force and not frames and not n_random:
        old = read_json(res_path) or {}
        if old.get("schema") == "jetreflect/slip-1" and \
                int(old.get("frames_measured", -1)) == len(idx):
            print("  [skip] %-22s already measured" % group["label"])
            return old

    ppm = _px_per_mm(group["dir"], cfg)
    aref = _rows_from_angles(group)
    slip_cfg = cfg.get("slip") or None

    ws = int(workers or 0)
    if ws <= 0:
        ws = max(1, min(8, os.cpu_count() or 4))
    total = len(idx)
    prog = _Progress(total, group["label"]) if verbose else None
    rows = None
    if ws > 1 and total > 8:
        try:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=ws) as ex:
                fut = {}
                for k, i in enumerate(idx):
                    fut[ex.submit(_measure_one, scene, images[i], i,
                                  aref.get(i), slip_cfg, ppm)] = k
                rows = [None] * total
                done = 0
                for f in as_completed(fut):
                    rows[fut[f]] = f.result()
                    done += 1
                    if prog:
                        prog.update(done)
        except Exception:                              # noqa: BLE001
            rows = None
    if rows is None:
        rows = []
        for k, i in enumerate(idx):
            rows.append(_measure_one(scene, images[i], i, aref.get(i),
                                     slip_cfg, ppm))
            if prog:
                prog.update(k + 1)
    if prog:
        prog.finish()
    _flag_outliers(rows)
    for r, i in zip(rows, idx):
        r["file"] = os.path.basename(images[i])
        if review:
            try:
                img = imread(images[i])
                vis = slip.draw(img, scene, r, group=group["label"], frame=i)
                cv2.imwrite(os.path.join(od, "f%05d.png" % i), vis)
            except Exception:
                pass
    cols = ["frame", "file", "status", "slip_px", "slip_mm", "contact_up_px",
            "u_start_px", "u_start_mm",
            "u_end", "u_end_px", "u_end_mm", "bare_px", "dir", "source",
            "x_imp", "y_imp", "why"]
    with open(os.path.join(od, "per_frame.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    js = {"schema": "jetreflect/slip-1", "group": group["label"],
          "dataset": cfg.get("dataset"), "px_per_mm": ppm,
          "image_size": [640, 480], "frames_measured": len(rows),
          "data_dir": "root", "method": "film thickness along the plate",
          "params": cfg.get("slip") or slip.DEFAULT,
          "frames": rows}
    write_json(res_path, js)
    ok = sum(1 for r in rows if r["status"] == "ok")
    if verbose:
        print("  [ok] %-22s n=%d ok=%d none=%d" %
              (group["label"], len(rows), ok, len(rows) - ok))
    return js


def main(argv=None):
    ap = argparse.ArgumentParser(prog="13_measure_slip",
                                 description="滑移长度测量（液膜沿板面长度）")
    ap.add_argument("root")
    ap.add_argument("--group", default="")
    ap.add_argument("--frames", default=None, help="显式帧号，如 0,39")
    ap.add_argument("--random", type=int, default=None, help="随机取 N 帧")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="slip_length")
    ap.add_argument("--review", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=0,
                    help="并行进程数（默认 0=自动，用 CPU 核数；1=单进程）")
    args = ap.parse_args(argv)
    root = os.path.abspath(args.root)
    cfg = pipeline.load_config(root)
    # 单组目录也接受
    if os.path.exists(os.path.join(root, "baseline.json")):
        groups = [{"name": os.path.basename(root),
                   "label": os.path.basename(root),
                   "dir": root,
                   "images": pipeline.list_images(root)}]
    else:
        groups = pipeline.groups_of(root, cfg)
    if args.group:
        names = [s.strip() for s in args.group.split(",") if s.strip()]
        groups = [g for g in groups
                  if any(n in g["name"] or n in g["label"] for n in names)]
    if not groups:
        raise SystemExit("no groups under %s" % root)
    frames = [int(s) for s in args.frames.split(",")] if args.frames else None
    for g in groups:
        run(root, g, cfg, frames=frames, n_random=args.random, out_name=args.out,
            review=args.review, force=args.force, seed=args.seed,
            workers=args.workers)
    return 0


if __name__ == "__main__":
    import cv2  # noqa: F401  (needed when --review is used)
    sys.exit(main())
