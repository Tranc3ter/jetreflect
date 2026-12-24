# -*- coding: utf-8 -*-
"""滑移长度审核 + 结论数据。

    python scripts/14_slip_report.py <根目录> [--group a,b] [--out slip_length]

* 每组的逐帧叠加图 → <组>/<out>/slip_montage.png（审核用）
* 汇总 → <根目录>/slip_summary.csv / slip_summary.json（结论数据）
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jetreflect import slip  # noqa: E402
from jetreflect.io_utils import read_json, write_json  # noqa: E402


def _stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, None
    m = sum(vals) / len(vals)
    if len(vals) > 1:
        sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
    else:
        sd = 0.0
    s = sorted(vals)
    med = s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s) // 2 - 1] + s[len(s) // 2])
    return m, sd, med


def _montage(od, group, cols=2, rows=2, cell=(640, 480)):
    import cv2
    import numpy as np
    fs = sorted(f for f in os.listdir(od) if f.startswith("f") and f.endswith(".png"))
    if not fs:
        return None
    fs = fs[:cols * rows]
    tiles = []
    for f in fs:
        im = cv2.imread(os.path.join(od, f))
        if im is None:
            continue
        im = cv2.resize(im, cell)
        cv2.putText(im, f, (8, cell[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    if not tiles:
        return None
    while len(tiles) < cols * rows:
        tiles.append(np.zeros((cell[1], cell[0], 3), np.uint8))
    rows_img = [np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)]
    vis = np.vstack(rows_img)
    out = os.path.join(od, "slip_montage.png")
    cv2.imwrite(out, vis)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="14_slip_report",
                                 description="滑移长度审核 + 汇总")
    ap.add_argument("root")
    ap.add_argument("--group", default="")
    ap.add_argument("--out", default="slip_length")
    args = ap.parse_args(argv)
    root = os.path.abspath(args.root)
    cfg = read_json(os.path.join(root, "jet_angle_config.json")) or {}
    skip = ["sample", "jet_angle", "results", "_summary"] + \
        list(cfg.get("skip_dirs") or [])
    names = [s.strip() for s in args.group.split(",") if s.strip()]
    groups = []
    if os.path.exists(os.path.join(root, "baseline.json")) and \
            os.path.isdir(os.path.join(root, args.out)):
        groups = [os.path.basename(root)]
        root_is_group = True
    else:
        root_is_group = False
        for n in sorted(os.listdir(root)):
            p = os.path.join(root, n)
            if not os.path.isdir(p) or n.lower() in skip:
                continue
            if os.path.exists(os.path.join(p, "baseline.json")):
                groups.append(n)
    if names:
        groups = [g for g in groups if any(k in g for k in names)]
    rows = []
    for g in groups:
        od = (os.path.join(root, args.out) if root_is_group
              else os.path.join(root, g, args.out))
        res = read_json(os.path.join(od, "result.json"))
        if not res:
            continue
        fr = res.get("frames") or []
        ok = [r for r in fr if r.get("status") == "ok"]
        mpx, spx, mpx_med = _stats([r.get("slip_px") for r in ok])
        mmm, smm, mmm_med = _stats([r.get("slip_mm") for r in ok])
        mcx, scx, mcx_med = _stats([r.get("slip_c_px") for r in ok])
        mcm, scm, mcm_med = _stats([r.get("slip_c_mm") for r in ok])
        rows.append({
            "group": g, "n_frames": len(fr), "n_ok": len(ok),
            "n_none": len(fr) - len(ok),
            "slip_px_mean": mpx, "slip_px_std": spx, "slip_px_median": mpx_med,
            "slip_mm_mean": mmm, "slip_mm_std": smm, "slip_mm_median": mmm_med,
            "slip_c_px_mean": mcx, "slip_c_px_std": scx,
            "slip_c_mm_mean": mcm, "slip_c_mm_std": scm,
            "status": "ok" if len(ok) > 0 else "none",
        })
        if args.out and os.path.isdir(od):
            _montage(od, g)
    if not rows:
        print("no slip results under %s" % root)
        return 1
    csv_p = os.path.join(root, "slip_summary.csv")
    cols = ["group", "n_frames", "n_ok", "n_none", "slip_px_mean",
            "slip_px_std", "slip_px_median", "slip_mm_mean", "slip_mm_std",
            "slip_mm_median", "slip_c_px_mean", "slip_c_px_std",
            "slip_c_mm_mean", "slip_c_mm_std", "status"]
    with open(csv_p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in cols})
    write_json(os.path.join(root, "slip_summary.json"),
               {"schema": "jetreflect/slip-summary-1", "groups": rows})
    print("%-26s %6s %6s %10s %10s %10s %11s %8s" %
          ("group", "n", "ok", "slip_px", "slip_mm", "std_mm",
           "contact_mm", "std_c"))
    for r in rows:
        print("%-26s %6d %6d %10s %10s %10s %11s %8s" % (
            r["group"], r["n_frames"], r["n_ok"],
            "%.1f" % r["slip_px_mean"] if r["slip_px_mean"] is not None else "-",
            "%.3f" % r["slip_mm_mean"] if r["slip_mm_mean"] is not None else "-",
            "%.3f" % r["slip_mm_std"] if r["slip_mm_std"] is not None else "-",
            "%.3f" % r["slip_c_mm_mean"] if r.get("slip_c_mm_mean") is not None else "-",
            "%.3f" % r["slip_c_mm_std"] if r.get("slip_c_mm_std") is not None else "-"))
    print("summary ->", csv_p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
