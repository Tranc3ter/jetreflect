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

import matplotlib  # noqa: E402
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                          "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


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


def _plot_group(od, group, fr):
    """每组：左=逐帧上/下游边界（散点+均值线），右=边界分布。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                              "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import numpy as np
    ok = [r for r in fr if r.get("status") == "ok"]
    if not ok:
        return None
    f = [r["frame"] for r in ok]
    us = [r.get("u_start_mm") for r in ok]
    ue = [r.get("u_end_mm") for r in ok]
    keep = [i for i in range(len(ok))
            if us[i] is not None and ue[i] is not None]
    if not keep:
        return None
    f = [f[i] for i in keep]
    us = np.array([us[i] for i in keep], float)
    ue = np.array([ue[i] for i in keep], float)
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=150)
    ax[0].plot(f, us, ".", ms=3, color="#1f77b4", label="上流边界（接触起点）")
    ax[0].plot(f, ue, ".", ms=3, color="#d62728", label="下流边界（脱离点）")
    ax[0].axhline(us.mean(), ls="--", lw=1, color="#1f77b4")
    ax[0].axhline(ue.mean(), ls="--", lw=1, color="#d62728")
    ax[0].set_xlabel("帧号")
    ax[0].set_ylabel("沿板距离 (mm)")
    ax[0].set_title("%s：逐帧滑移边界" % group)
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    ax[1].hist(us, bins=30, alpha=0.6, color="#1f77b4", label="上流边界")
    ax[1].hist(ue, bins=30, alpha=0.6, color="#d62728", label="下流边界")
    ax[1].set_xlabel("沿板距离 (mm)")
    ax[1].set_ylabel("帧数")
    ax[1].set_title("边界分布")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(od, "fig_slip_series.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def _theta_by_group(root):
    """每组入射角（来自 jet_angle_summary.csv）。"""
    path = os.path.join(root, "jet_angle_summary.csv")
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                out[r["group"]] = float(r["theta_i_mean"])
            except (KeyError, TypeError, ValueError):
                continue
    return out


def _plot_summary(root, rows, theta):
    """汇总图：滑移长度（冲击点起 / 接触起点起）~ 入射角。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pairs = []
    for r in rows:
        ti = theta.get(r["group"])
        if ti is None:
            continue
        pairs.append((ti, r))
    if not pairs:
        return None
    pairs.sort(key=lambda p: p[0])
    x = [p[0] for p in pairs]
    m1 = [p[1]["slip_mm_mean"] for p in pairs]
    s1 = [p[1]["slip_mm_std"] or 0.0 for p in pairs]
    m2 = [p[1]["slip_c_mm_mean"] for p in pairs]
    s2 = [p[1]["slip_c_mm_std"] or 0.0 for p in pairs]
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=220)
    ax.errorbar(x, m1, yerr=s1, fmt="o", ms=6, capsize=3.5, lw=1.2,
                color="#d62728", label="冲击点起")
    ax.errorbar(x, m2, yerr=s2, fmt="s", ms=6, capsize=3.5, lw=1.2,
                color="#9467bd", label="接触起点起")
    ax.set_xlabel("入射角 θi (deg)", fontsize=11)
    ax.set_ylabel("滑移长度 (mm)", fontsize=11)
    ax.set_title("滑移长度 ~ 入射角")
    ax.set_xlim(20, 80)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    out = os.path.join(root, "fig_slip_vs_theta_i.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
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
            _plot_group(od, g, fr)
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
    _plot_summary(root, rows, _theta_by_group(root))
    print("figure ->", os.path.join(root, "fig_slip_vs_theta_i.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
