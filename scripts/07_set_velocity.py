#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第 0 步：把射流速度、针管内径登记到 baseline.json，并算出流量（测量之前就该填）。

    python scripts/07_set_velocity.py "D:\\data\\20261112_8group" --all --d 0.5
    python scripts/07_set_velocity.py "<组目录>" --v 2.5 --d 0.5
    python scripts/07_set_velocity.py "<根目录>" --group 2.5 --v 2.5 --d 0.5
    python scripts/07_set_velocity.py "<组目录>" --v 2.5      # 没给 --d 会问「针管内径 (mm)」

写进 <组>/baseline.json：
    "velocity_mps": 2.5, "velocity_source": "folder" | "manual",
    "needle_id_mm": 0.5, "needle_id_source": "arg" | "baseline" | "manual",
    "flow_rate_mlmin": 29.452,           # Q = π d²/4 · v（自动算）
    "flow_source": "computed: Q = pi*(d/2)^2*v",
    "velocity_updated": "...", "meta_updated": "..."

针管内径：--needle-id/--d 优先；其次沿用 baseline.json 已有的 needle_id_mm；
都没有就在终端问一次（后面各组沿用）。
--all 时直接拿文件夹名当速度（0.9 / 1 / 1.5 / 2 / ...）；名字不是数字的组会跳过。
之后 08_jet_physics.py 会优先用这里的值算 We / Re。
"""
import argparse
import datetime as _dt
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from jetreflect import pipeline                                     # noqa: E402


def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def as_float(s):
    try:
        return float(str(s).replace(",", "."))
    except (TypeError, ValueError):
        return None


def flow_mlmin(v_mps, d_mm):
    """流量 Q = A·v；A = π d²/4（d 针管内径 mm，v 速度 m/s）→ mL/min。"""
    area = 3.141592653589793 * (float(d_mm) / 2.0) ** 2      # mm²
    return float(v_mps) * 1000.0 * area / 1000.0 * 60.0


def ask_needle_id():
    """终端里问针管内径（mm）；非交互（EOF）返回 None。"""
    while True:
        try:
            s = input("针管内径 (mm): ").strip()
        except EOFError:
            return None
        d = as_float(s)
        if d is not None and d > 0:
            return d
        print("  请输入大于 0 的数字（mm）")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="00_set_velocity",
                                 description="把射流速度写进 baseline.json")
    ap.add_argument("root", help="数据集根目录，或单个组目录")
    ap.add_argument("--all", action="store_true",
                    help="所有子组都用文件夹名当速度")
    ap.add_argument("--group", default="", help="只处理名字包含这些词的组（逗号分隔）")
    ap.add_argument("--v", type=float, default=None,
                    help="指定速度 (m/s)，写入选中的组")
    ap.add_argument("--needle-id", "--d", dest="needle_id", type=float,
                    default=None,
                    help="针管内径 (mm)；不给会沿用已有登记值，缺的会在终端里询问")
    ap.add_argument("--dry-run", action="store_true", help="只打印，不写")
    args = ap.parse_args(argv)

    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        raise SystemExit("不是文件夹：%s" % root)

    # 单组目录（自身就有 baseline.json / 图片）
    if os.path.exists(os.path.join(root, "baseline.json")) and not args.all:
        groups = [dict(name=os.path.basename(root), dir=root,
                       label=os.path.basename(root))]
    else:
        cfg = pipeline.load_config(root)
        groups = pipeline.groups_of(root, cfg)
        if args.group:
            keys = [s.strip() for s in args.group.split(",") if s.strip()]
            groups = [g for g in groups if any(k in g["name"] for k in keys)]

    if not groups:
        raise SystemExit("没有找到组")

    n_ok = 0
    ask_cache = None           # 终端里问到的针管内径（后面几组沿用）
    for g in groups:
        path = os.path.join(g["dir"], "baseline.json")
        base = read_json(path)
        if base is None:
            print("  [skip] %-22s 没有 baseline.json（先跑 01_mark_baseline.py）"
                  % g["label"])
            continue
        v = args.v
        src = "manual"
        if v is None:
            v = as_float(g["name"])
            src = "folder"
        if v is None:
            print("  [skip] %-22s 组名不是数字，请用 --v 指定" % g["label"])
            continue
        # 针管内径：--needle-id > baseline 里已有的 > 现场问
        d = args.needle_id
        dsrc = "arg"
        if d is None:
            d = as_float(base.get("needle_id_mm"))
            dsrc = "baseline"
        if d is None or d <= 0:
            if ask_cache is None:
                print("  %s 需要针管内径才能算流量" % g["label"])
                ask_cache = ask_needle_id()
            d = ask_cache
            dsrc = "manual"
        if d is None or d <= 0:
            print("  [skip] %-22s 没有针管内径，无法算流量" % g["label"])
            continue
        q = flow_mlmin(v, d)
        base["velocity_mps"] = round(float(v), 4)
        base["velocity_source"] = src
        base["needle_id_mm"] = round(float(d), 4)
        base["needle_id_source"] = dsrc
        base["flow_rate_mlmin"] = round(float(q), 4)
        base["flow_source"] = "computed: Q = pi*(d/2)^2*v"
        stamp = _dt.datetime.now().isoformat(timespec="seconds")
        base["velocity_updated"] = stamp
        base["meta_updated"] = stamp
        if args.dry_run:
            print("  [dry ] %-22s V = %.3f m/s  d = %.3f mm  Q = %.3f mL/min (%s)"
                  % (g["label"], v, d, q, src))
            continue
        write_json(path, base)
        n_ok += 1
        print("  [ ok ] %-22s V = %.3f m/s  d = %.3f mm  Q = %.3f mL/min  -> baseline.json"
              % (g["label"], v, d, q))

    print("\n登记完成：%d 组%s" % (n_ok, "（dry-run，未写入）" if args.dry_run else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
