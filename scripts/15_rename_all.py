# -*- coding: utf-8 -*-
"""把数据集根目录下的每个组文件夹重命名为:
        入射角_反射角_射流速度_备注
角度四舍五入取整；速度写成小数、小数点用 '-' 代替：
    V = 2    -> 2-0
    V = 1.5  -> 1-5
例如： 68_70_2-0_pillar

    python scripts/15_rename_all.py <根目录> [--note 备注] [--notes notes.json] [--apply]

默认只看不改（dry-run）；加 --apply 才真正改名。
改名之前逐个检查（缺一项就跳过该组并说明原因）：
  * 角度：根目录 jet_angle_summary.csv 里有该组、且 theta_i_mean / theta_r_mean 非空
          （没测/没汇总就提示先跑 02/03）；
  * 速度：<组>/baseline.json 里有 velocity_mps（先跑 07_set_velocity.py）；
  * 标定：config 的 px_per_mm 或 baseline 的 diameter_px_per_mm 存在（先跑 05/06）。

改名后同步更新：各 result.json / baseline.json / jet_physics.json 的 group 字段，
根目录 jet_angle_summary.csv/json、slip_summary.csv/json 的 group，以及 sample/*.png 文件名。
重名时自动在备注后加后缀：_1、_2 ……（如 68_70_2-0_pillar / 68_70_2-0_pillar_1）。
"""
import argparse
import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jetreflect import pipeline  # noqa: E402
from jetreflect.io_utils import read_json, write_json  # noqa: E402


def _summary_rows(root):
    p = os.path.join(root, "jet_angle_summary.csv")
    if not os.path.exists(p):
        return {}
    out = {}
    with open(p, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out[r.get("group", "")] = r
    return out


def _notes_map(path):
    if not path:
        return {}
    d = read_json(path) or {}
    if not isinstance(d, dict):
        raise SystemExit("--notes 应该是一个 JSON 对象（旧组名 -> 备注）")
    return {str(k): str(v) for k, v in d.items()}


def _vel_token(v):
    """速度写成 1 位以上小数、小数点换成 '-'：2 -> 2-0，1.5 -> 1-5。"""
    s = ("%.3f" % float(v)).rstrip("0")
    if s.endswith("."):
        s += "0"
    return s.replace(".", "-")


def _new_name(i, r, v, note):
    base = "%d_%d_%s" % (int(math.floor(i + 0.5)), int(math.floor(r + 0.5)),
                         _vel_token(v))
    return base + ("_" + note if note else "")


def _check_group(root, g, cfg, summ):
    """返回 (问题列表, 新名字或 None)。"""
    probs = []
    name = g["name"]
    base = read_json(os.path.join(g["dir"], "baseline.json")) or {}
    res = read_json(os.path.join(g["dir"], "jet_angle", "result.json"))
    if not res:
        probs.append("还没有测量结果（先跑 02_measure.py）")
    elif not res.get("n_valid"):
        probs.append("测量结果里没有有效帧（角度没测出来）")
    row = summ.get(name)
    ti = tr = None
    if row is None:
        probs.append("没有汇总记录（先跑 02_measure.py / 03_review.py 出 jet_angle_summary）")
    else:
        try:
            ti = float(row.get("theta_i_mean") or "")
            tr = float(row.get("theta_r_mean") or "")
        except (TypeError, ValueError):
            probs.append("汇总里 theta_i/theta_r 为空（没有有效帧）")
    v = base.get("velocity_mps")
    if v is None or v == "":
        probs.append("没写速度（先跑 07_set_velocity.py，写 baseline.json.velocity_mps）")
    ppm = cfg.get("px_per_mm") or base.get("diameter_px_per_mm")
    if not ppm:
        probs.append("没标定 px/mm（先跑 05_calibrate.py / 06_mark_diameter.py）")
    if probs:
        return probs, None
    return [], (ti, tr, float(v))


def _update_group_fields(root, old, new):
    """改名后同步各输出文件里的 group 字段和 sample 文件名。"""
    changed = []
    for gdir in [os.path.join(root, new)]:
        for rel in ("baseline.json", "jet_angle/result.json",
                    "slip_length/result.json", "jet_physics.json"):
            p = os.path.join(gdir, rel)
            if not os.path.exists(p):
                continue
            d = read_json(p)
            if isinstance(d, dict) and d.get("group") == old:
                d["group"] = new
                write_json(p, d)
                changed.append(os.path.join(os.path.relpath(gdir, root), rel))
    # 根目录的汇总表
    for name in ("jet_angle_summary.csv", "slip_summary.csv"):
        p = os.path.join(root, name)
        if not os.path.exists(p):
            continue
        with open(p, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        for r in rows:
            if r.get("group") == old:
                r["group"] = new
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        changed.append(name)
    for name in ("jet_angle_summary.json", "slip_summary.json"):
        p = os.path.join(root, name)
        if not os.path.exists(p):
            continue
        d = read_json(p) or {}
        hit = False
        for r in d.get("groups") or []:
            if r.get("group") == old:
                r["group"] = new
                hit = True
        if hit:
            write_json(p, d)
            changed.append(name)
    # sample 叠加图
    sdir = os.path.join(root, "sample")
    p_old = os.path.join(sdir, "%s_overlay.png" % old)
    if os.path.exists(p_old):
        os.replace(p_old, os.path.join(sdir, "%s_overlay.png" % new))
        changed.append("sample/%s_overlay.png" % old)
    return changed


def main(argv=None):
    ap = argparse.ArgumentParser(prog="15_rename_all",
                                 description="按 入射角_反射角_速度_备注 重命名所有组")
    ap.add_argument("root")
    ap.add_argument("--note", default="",
                    help="备注（所有组共用一个，比如 pillar / concave）")
    ap.add_argument("--notes", default=None,
                    help="JSON 文件：旧组名 -> 备注（逐组指定，优先于 --note）")
    ap.add_argument("--apply", action="store_true", help="真正改名（默认只看）")
    args = ap.parse_args(argv)

    root = os.path.abspath(args.root)
    cfg = pipeline.load_config(root)
    groups = pipeline.groups_of(root, cfg)
    if not groups:
        raise SystemExit("no groups under %s" % root)
    summ = _summary_rows(root)
    notes = _notes_map(args.notes)

    todo, bad = [], []
    for g in groups:
        probs, vals = _check_group(root, g, cfg, summ)
        if probs:
            bad.append((g["name"], probs))
            continue
        ti, tr, v = vals
        note = notes.get(g["name"], args.note)
        new = _new_name(ti, tr, v, note)
        if new == g["name"]:
            continue
        todo.append((g, new, (ti, tr, v), note))

    # 重名自动加后缀：_1、_2 …（加在备注后面）
    used = set()
    existing = {d.lower() for d in os.listdir(root)}
    planned = []
    for g, base_new, vals, note in todo:
        cand = base_new
        k = 0
        while (cand.lower() in used) or (
                cand.lower() in existing
                and cand.lower() != g["name"].lower()):
            k += 1
            cand = "%s_%d" % (base_new, k)
        used.add(cand.lower())
        planned.append((g, cand, vals, note))
    todo = planned

    print("组数 %d：可改 %d，跳过 %d" % (len(groups), len(todo), len(bad)))
    for g, new, (ti, tr, v), note in todo:
        base = _new_name(ti, tr, v, note)
        print("  %-30s -> %s%s" % (g["name"], new,
                                    "" if new == base else "  （重名自动加后缀）"))
    for name, probs in bad:
        print("  [skip] %s" % name)
        for p in probs:
            print("         - %s" % p)

    if not args.apply:
        print("（dry-run；加 --apply 才会改）")
        return 0
    for g, new, vals, note in todo:
        old_dir = g["dir"]
        new_dir = os.path.join(root, new)
        os.rename(old_dir, new_dir)
        _update_group_fields(root, g["name"], new)
        print("renamed: %s -> %s" % (g["name"], new))
    print("完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
