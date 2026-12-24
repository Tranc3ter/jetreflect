# -*- coding: utf-8 -*-
"""滑移长度（slip length）：液体沿板面接触 / 滑移的那一段长度。

定义：
    起点 = 冲击点（slip_*）或液体与板面的接触起点（slip_c_*）；
    终点 = 射流脱离板面（射流内暗边与板面液膜之间出现持续亮隙）。
做法：
    把画面转到"反射面竖直"（与 v2 同一个 View），沿板面方向逐行扫描：
    * 脱离判据与 02 的出流检测一致（暗边—亮核—暗边，ref_v 取窗，bg-cmin 阈值）；
    * 找不到脱离时退回"贴板液膜厚度"法；
    * 再不行记 none。
"""
import cv2
import numpy as np

from . import v2
from .io_utils import imread

DEFAULT = {
    "v_min": 2.0,         # 扫描起点（离板面 px）
    "v_max": 70.0,        # 最远扫描距离
    "dark_margin": 60.0,  # 比背景暗这么多才算液体
    "thick_margin": 3.0,  # 比裸板厚度多这么多才算"有液膜"
    "gap_rows": 60,       # 允许的断口（行）
    "smooth": 21,         # h(u) 中值滤波窗口
    "max_run": 700,       # 最远搜索距离（沿板 px）
    "gap_min": 8.0,       # 射流与板面间亮隙至少这么宽才算脱离
    "gap_run": 10,        # 亮隙要连续这么多行才算脱离
}


def _params(over=None):
    d = dict(DEFAULT)
    if over:
        d.update(over)
    return d


def _view(scene, img):
    return v2.View(img, scene.base.tilt_deg(), scene.base, scene.sign)


def _impact(scene, img, row=None):
    """入射轴 ∩ 板面；有上一轮结果就用结果里的坐标。"""
    if row and row.get("x_imp") is not None and row.get("y_imp") is not None:
        return np.array([row["x_imp"], row["y_imp"]], float)
    inc, why = v2._incident(scene, img)
    if inc is None:
        return None
    imp = inc["line"].intersect(scene.base)
    return None if imp is None else np.asarray(imp, float)


def _thickness(V, xs, vs, y, thr):
    """从板面向外连续暗区的厚度（px）；没有液体返回 0。"""
    vals = V.img[y, xs].astype(np.float32)
    dark = vals < thr
    if not dark.any():
        return 0.0
    i0 = int(np.argmax(dark))
    last = i0
    miss = 0
    for i in range(i0 + 1, dark.size):
        if dark[i]:
            last = i
            miss = 0
        else:
            miss += 1
            if miss > 2:
                break
    return float(vs[last])


def _detach_gap(V, xs, vs, y, bg, p):
    """射流（亮核夹在两暗边之间，与 v2._bright_axis 同一判据）与板面之间亮隙宽。

    返回亮隙宽度（px）；该行识别不到"暗边—亮核—暗边"的射流时返回 None。
    """
    thr = bg - float(p["cmin"])
    wmin = float(p.get("bright_min_width", 2.0))
    wmax = float(p.get("bright_max_width", 26.0))
    cmin_core = float(p.get("bright_contrast", 12.0))
    vals = V.img[y, xs].astype(np.float32)
    idx = np.nonzero(vals < thr)[0]
    if idx.size == 0:
        return None
    cut = np.nonzero(np.diff(idx) > 1)[0]
    runs = []
    st = 0
    for c in cut:
        runs.append((int(idx[st]), int(idx[c])))
        st = c + 1
    runs.append((int(idx[st]), int(idx[-1])))
    if len(runs) < 2:
        return None
    in0, in1 = runs[-2]                    # 射流的内暗边（靠板一侧）
    out0, out1 = runs[-1]                  # 射流的外暗边
    if in0 < 3 or out1 > vals.size - 4:
        return None                        # 贴着窗口 / 被窗口截断
    c0, c1 = in1 + 1, out0 - 1             # 两暗边之间的亮核
    if c1 - c0 < wmin or c1 - c0 > wmax:
        return None
    core = vals[c0:c1 + 1]
    peak = float(core.max())
    if peak < bg - cmin_core:              # 没有亮核 → 不是射流
        return None
    if len(runs) >= 3:                     # 板面一侧还有液膜暗带
        return float(vs[in0] - vs[runs[-3][1]])
    return float(vs[in0])                  # 从板面算起


def _inside(V, x0, y, w, h):
    p = V.minv[:, :2].dot([x0, y]) + V.minv[:, 2]
    return -0.5 <= p[0] <= w - 0.5 and -0.5 <= p[1] <= h - 0.5


def measure(scene, path, frame=None, row=None, params=None, px_per_mm=None):
    """One frame -> slip-length dict (or ``status='none'``)."""
    prm = _params(params)
    out = {"frame": frame, "status": "none", "slip_px": None, "slip_mm": None,
           "u_start": 0.0, "u_end": None, "why": "", "x_imp": None,
           "y_imp": None, "p_start": None, "p_end": None, "dir": None}
    try:
        img = imread(path)
    except Exception as e:                                # noqa: BLE001
        out["why"] = "read: %s" % e
        return out
    imp = _impact(scene, img, row)
    if imp is None:
        out["why"] = "no impact"
        return out
    out["x_imp"], out["y_imp"] = float(imp[0]), float(imp[1])
    h0, w0 = img.shape[:2]
    V = _view(scene, img)
    x0 = float(V.p0[0])
    sgn = float(V.sign)
    y_imp = float((V.m[:, :2].dot(imp) + V.m[:, 2])[1])
    out["u_imp"] = y_imp
    bg = float(np.percentile(V.img[::4, ::4], 80))
    thr = bg - float(prm["dark_margin"])
    vs = np.arange(prm["v_min"], prm["v_max"] + 0.01, 1.0)
    xs = np.round(x0 + sgn * vs).astype(int)
    ok = (xs >= 0) & (xs < V.size[0])
    vs, xs = vs[ok], xs[ok]
    hv = V.img.shape[0]

    # 上下游：取入射射流方向（往下的射流）在板面上的投影
    d = 1.0
    inc, _why = v2._incident(scene, img)
    if inc is not None:
        dv = V.m[:2, :2].dot(inc["line"].d)
        if abs(dv[1]) > 1e-6:
            d = 1.0 if dv[1] > 0 else -1.0
        elif abs(dv[0]) > 1e-6:
            d = 1.0 if dv[0] > 0 else -1.0
    out["dir"] = d

    # 裸板厚度：先看上游（远离射流）的行，样本不够就用整段的低分位
    us, hs = [], []
    for du in range(0, int(prm["max_run"]) + 1):
        yy = int(round(y_imp + d * du))
        if yy < 2 or yy >= hv - 2 or not _inside(V, x0, yy, w0, h0):
            break
        us.append(float(du))
        hs.append(_thickness(V, xs, vs, yy, thr))
    if len(us) < 5:
        out["why"] = "plate too short in view"
        return out
    hs = np.asarray(hs, np.float32)
    us = np.asarray(us, np.float32)
    bare = []
    for du in range(30, 140, 9):
        yy = int(round(y_imp - d * du))
        if 2 <= yy < hv - 2 and _inside(V, x0, yy, w0, h0):
            bare.append(_thickness(V, xs, vs, yy, thr))
    if len(bare) >= 3:
        bare_px = float(np.median(bare))
    else:
        bare_px = float(np.percentile(hs, 10))
    bare_px = max(0.0, bare_px)
    out["bare_px"] = bare_px
    k = max(1, int(prm["smooth"]))
    if k > 2 and hs.size >= k:
        pad = np.pad(hs, (k // 2, k // 2), mode="edge")
        sm = np.array([np.median(pad[i:i + k]) for i in range(hs.size)])
    else:
        sm = hs
    # 阈值用相对量：取液膜最厚处与裸板的中点，末段薄到一半以下就算结束
    peak = float(np.max(sm[:min(80, sm.size)])) if sm.size else 0.0
    thr_alive = bare_px + max(float(prm["thick_margin"]),
                              0.5 * (peak - bare_px))
    out["thr_px"] = thr_alive
    alive = sm > thr_alive
    gap = int(prm["gap_rows"])
    end_i, last_ok = None, None
    for i in range(alive.size):
        if alive[i]:
            last_ok = i
            end_i = i
        elif last_ok is not None and i - last_ok > gap:
            break
    if end_i is None:
        out["why"] = "no film above bare plate"
        return out
    # 扫描是被图像边缘截断、而液膜还在 → 量不到完整长度
    if len(us) <= int(prm["max_run"]) and end_i >= alive.size - max(2, gap):
        out["why"] = "film reaches frame edge"
        return out
    u_end = float(us[end_i])
    out["source"] = "film"

    # 主判据：射流脱离板面。判据与 02 的出流检测一致（暗边—亮核—暗边，取窗 ref_v）
    p2 = scene.params
    vv0, vv1 = p2.get("ref_v", (3.0, 140.0))
    vd = np.arange(float(vv0), float(vv1) + 0.01, 1.0)
    xd = np.round(x0 + sgn * vd).astype(int)
    okd = (xd >= 0) & (xd < V.size[0])
    vd, xd = vd[okd], xd[okd]
    gmin = float(prm.get("gap_min", 8.0))
    gspan = int(prm.get("gap_run", 10))
    run, u_det = 0, None
    for i, du in enumerate(us):
        yy = int(round(y_imp + d * float(du)))
        gp = _detach_gap(V, xd, vd, yy, bg, p2)
        if gp is not None and gp >= gmin:
            run += 1
            if run >= gspan and u_det is None:
                u_det = float(us[max(0, i - gspan + 1)])
        else:
            run = 0
    if u_det is not None:
        u_end = u_det
        out["source"] = "detach"
    out["u_end"] = u_end
    out["slip_px"] = u_end
    scale = float(px_per_mm or 0.0)
    out["slip_mm"] = (u_end / scale) if scale > 0 else None
    p_start = V.minv[:, :2].dot([x0, y_imp]) + V.minv[:, 2]
    y_end = y_imp + d * u_end
    p_end = V.minv[:, :2].dot([x0, y_end]) + V.minv[:, 2]
    out["p_start"] = [float(p_start[0]), float(p_start[1])]
    out["p_end"] = [float(p_end[0]), float(p_end[1])]

    # 另一个起点：液膜与板面接触的最上游端（相对冲击点，负 u）
    thr_c = bare_px + float(prm["thick_margin"])
    up_last, up_miss = 0, 0
    for du in range(1, int(prm.get("max_up", 120)) + 1):
        yy = int(round(y_imp - d * du))
        if yy < 2 or yy >= hv - 2 or not _inside(V, x0, yy, w0, h0):
            break
        if _thickness(V, xs, vs, yy, thr) > thr_c:
            up_last = du
            up_miss = 0
        else:
            up_miss += 1
            if up_miss > 5:
                break
    out["contact_up_px"] = float(up_last)
    y_c = y_imp - d * up_last
    p_c = V.minv[:, :2].dot([x0, y_c]) + V.minv[:, 2]
    out["p_contact"] = [float(p_c[0]), float(p_c[1])]
    out["slip_c_px"] = float(u_end + up_last)
    out["slip_c_mm"] = ((u_end + up_last) / scale) if scale > 0 else None
    out["u_start_px"] = -float(up_last)
    out["u_end_px"] = float(u_end)
    out["u_start_mm"] = (-float(up_last) / scale) if scale > 0 else None
    out["u_end_mm"] = (float(u_end) / scale) if scale > 0 else None
    out["status"] = "ok"
    return out


def draw(img, scene, res, group="", frame=None, scale=1.0):
    """Overlay: plate, calipers at impact / film end, the length."""
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    seg = scene.base.clip(w, h)
    if seg is not None:
        cv2.line(vis, tuple(np.int32(seg[0])), tuple(np.int32(seg[1])),
                 (255, 255, 0), 1, cv2.LINE_AA)
    ps, pe = res.get("p_start"), res.get("p_end")
    pc = res.get("p_contact")
    if ps and pe:
        n = scene.base.n / (np.hypot(*scene.base.n) or 1.0)

        def caliper(p, col):
            p = np.asarray(p, float)
            q1 = np.clip(p + n * 28.0, [0, 0], [w - 1, h - 1])
            q2 = np.clip(p - n * 28.0, [0, 0], [w - 1, h - 1])
            cv2.line(vis, tuple(np.int32(q1)), tuple(np.int32(q2)), col, 1,
                     cv2.LINE_AA)
            cv2.circle(vis, tuple(np.int32(p)), 3, col, -1, cv2.LINE_AA)

        if pc:
            caliper(pc, (255, 0, 255))      # 接触起点（品红）
            cv2.line(vis, tuple(np.int32(pc)), tuple(np.int32(pe)),
                     (255, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(vis, tuple(np.int32(ps)), 3, (0, 200, 255), -1, cv2.LINE_AA)
        caliper(pe, (0, 0, 255))
    if res.get("slip_px") is not None:
        txt = "slip(impact) = %.1f px" % res["slip_px"]
        if res.get("slip_mm") is not None:
            txt += " = %.3f mm" % res["slip_mm"]
        if res.get("slip_c_px") is not None:
            txt2 = "slip(contact) = %.1f px" % res["slip_c_px"]
            if res.get("slip_c_mm") is not None:
                txt2 += " = %.3f mm" % res["slip_c_mm"]
            cv2.putText(vis, txt2, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 0, 255), 1, cv2.LINE_AA)
    else:
        txt = "slip: %s" % (res.get("why") or "none")
    if group:
        txt = "%s f%s  %s" % (group, frame, txt)
    cv2.putText(vis, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 255), 1, cv2.LINE_AA)
    if scale != 1.0:
        vis = cv2.resize(vis, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_LINEAR)
    return vis
