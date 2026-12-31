#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把组的元数据登记到 baseline.json（供 03 的 summary 用），并顺手刷新汇总表。

    python scripts/16_set_meta.py "<根目录或组目录>" --contact-angle 60 --flow-rate 12.5 --needle-id 0.5
    python scripts/16_set_meta.py "<根目录>" --group M001 --needle-id 0.5

写进 <组>/baseline.json：
    "contact_angle_deg": 60.0,    # 接触角（度）
    "flow_rate_mlmin": 12.5,      # 流量（mL/min）
    "needle_id_mm": 0.5,          # 针管内径（mm）
    "meta_source": "manual",
    "meta_updated": "2026-..."
只给哪一项就写哪一项，其它项不动。
写完后自动调用 pipeline.write_summary / write_summary_figure，刷新根目录的
 jet_angle_summary.csv/json 和 fig_summary.png（等价于再跑一次 03 的汇总 + 04 的汇总图），
不需要另跑汇总；--dry-run 只打印不写也不刷新。
"""
import argparse
import datetime as _dt
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from jetreflect import pipeline                                     # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(prog="16_set_meta",
                                 description="把接触角/流量/针管内径写进 baseline.json")
    ap.add_argument("root", help="数据集根目录，或单个组目录")
    ap.add_argument("--group", default="", help="只处理名字包含这些词的组（逗号分隔）")
    ap.add_argument("--contact-angle", type=float, default=None,
                    help="接触角（度）")
    ap.add_argument("--flow-rate", type=float, default=None,
                    help="流量（mL/min）")
    ap.add_argument("--needle-id", type=float, default=None,
                    help="针管内径（mm）")
    ap.add_argument("--dry-run", action="store_true", help="只打印，不写")
    args = ap.parse_args(argv)

    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        raise SystemExit("不是文件夹：%s" % root)
    if os.path.exists(os.path.join(root, "baseline.json")):
        groups = [dict(name=os.path.basename(root), dir=root,
                       label=os.path.basename(root))]
    else:
        cfg = pipeline.load_config(root)
        groups = pipeline.groups_of(root, cfg)
        if args.group:
            keys = [s.strip() for s in args.group.split(",") if s.strip()]
            groups = [g for g in groups
                      if any(k in g["name"] or k in g["label"] for k in keys)]
    if not groups:
        raise SystemExit("没有找到组")

    fields = [("contact_angle_deg", args.contact_angle),
              ("flow_rate_mlmin", args.flow_rate),
              ("needle_id_mm", args.needle_id)]
    give = [(k, v) for k, v in fields if v is not None]
    now = _dt.datetime.now().isoformat(timespec="seconds")
    for g in groups:
        p = os.path.join(g["dir"], "baseline.json")
        with open(p, encoding="utf-8") as f:
            base = json.load(f)
        if not give:
            print("  %-24s contact=%s flow=%s needle=%s"
                  % (g["name"], base.get("contact_angle_deg"),
                     base.get("flow_rate_mlmin"), base.get("needle_id_mm")))
            continue
        for k, v in give:
            base[k] = float(v)
        base["meta_source"] = "manual"
        base["meta_updated"] = now
        if args.dry_run:
            print("  [dry] %-22s %s" % (g["name"], ", ".join(
                "%s=%s" % (k, v) for k, v in give)))
            continue
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(base, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, p)
        print("  [ok]  %-22s %s" % (g["name"], ", ".join(
            "%s=%s" % (k, v) for k, v in give)))
    if args.dry_run:
        return 0
    # 顺手刷新汇总（= 03 的 write_summary + 04 的汇总图），不用再另外跑汇总
    cfg = pipeline.load_config(root)
    print("刷新汇总 ...")
    js = pipeline.write_summary(root, None, cfg)
    if js:
        pipeline.write_summary_figure(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
