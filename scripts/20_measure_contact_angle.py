#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""接触角测量：框选液珠 → 逐帧测量 → 拖动选取有效范围 → 结果写到 <文件夹>/result/。

    python scripts/20_measure_contact_angle.py "<图片文件夹>"
    python scripts/20_measure_contact_angle.py "<文件夹>" --roi 360,370,500,470
    python scripts/20_measure_contact_angle.py "<文件夹>" --range 100,1787

流程：
  1. 打开**第一张图**，用 OpenCV 窗口**拖动框选液珠**（回车确认 / c 取消）；
     之后所有帧都沿用这个框和第一帧定出的接触线（液珠位置视为不变）；
  2. 自动找接触线（镜像线，第一帧定一次）并逐帧测左右接触角（切线法）+ 圆拟合交叉验证；
  3. 弹出一张「接触角 ~ 帧号」散点图，**拖动选取有效帧范围**（回车/关闭窗口确认）；
  4. 结果写到 ``<文件夹>/result/``：
     per_frame.csv、summary.csv、result.json、fig_theta.png、fig_fit_montage.png。

参数：
  * 轨迹追踪的 x 搜索窗由 ROI 推出：左半框找左边缘、右半框找右边缘；
  * 接触线 y0（镜像线）= 轮廓宽度转折点，用镜像对称性在候选极值里挑；
  * 切线窗口 ``--win``（默认 15 px）、从接触线上方 ``--skip`` px 起（默认 2 px）；
  * 每次运行都重新在第一帧框选 ROI（给 ``--roi x0,y0,x1,y1`` 可跳过框选）；
  接触线 y0 也每次从第一帧重找；想固定接触线加 ``--y0``。

可选：``--no-review`` 不做交互审核（直接用全部有效帧）。
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from jetreflect.io_utils import imread, list_images  # noqa: E402

IMG_EXT = (".tif", ".tiff", ".bmp", ".png", ".jpg", ".jpeg")


# ------------------------------------------------------------------ utils
def gray_of(img):
    if img.ndim == 3:
        return img[:, :, 0].astype(np.float32)
    return img.astype(np.float32)


def subpix_extreme(v, i):
    """抛物线亚像素极值位置。"""
    if i <= 0 or i >= len(v) - 1:
        return float(i)
    a, b, c = v[i - 1], v[i], v[i + 1]
    den = a - 2.0 * b + c
    if abs(den) < 1e-12:
        return float(i)
    return i + 0.5 * (a - c) / den


def _cross_edge(prof, seed, rising):
    """1-D 剖面上 seed 附近的亚像素 50% 过零点。"""
    n = len(prof)
    lo = max(0, int(seed) - 7)
    hi = min(n - 1, int(seed) + 8)
    if hi - lo < 6:
        return None
    seg = prof[lo:hi + 1]
    dark = np.percentile(seg, 15)
    bright = np.percentile(seg, 85)
    if bright - dark < 25:
        return None
    mid = 0.5 * (dark + bright)
    for i in range(len(seg) - 1):
        a, b = seg[i], seg[i + 1]
        if rising and a <= mid < b:
            return lo + i + (mid - a) / (b - a)
        if (not rising) and a >= mid > b:
            return lo + i + (a - mid) / (a - b)
    return None


def trace_edges(g, y_from, y_to, x_left, x_right, thr=1.5, max_jump=8.0):
    """逐行跟踪液珠左右轮廓（亚像素）；返回 (Y, XL, XR)。"""
    gs = cv2.GaussianBlur(g.astype(np.float32), (0, 0), sigmaX=0.6, sigmaY=0)
    ys, xls, xrs = [], [], []
    prevL = prevR = None
    for y in range(int(round(y_from)), int(round(y_to)) + 1):
        if y < 1 or y >= g.shape[0] - 1:
            continue
        row = gs[y]
        segL = row[x_left[0]:x_left[1]]
        segR = row[x_right[0]:x_right[1]]
        if segL.size < 6 or segR.size < 6:
            continue
        dL = np.gradient(segL)
        dR = np.gradient(segR)
        xgL = x_left[0] + subpix_extreme(dL, int(np.argmin(dL)))
        xgR = x_right[0] + subpix_extreme(dR, int(np.argmax(dR)))
        xL = _cross_edge(row, xgL, rising=False)
        xR = _cross_edge(row, xgR, rising=True)
        if xL is None or xR is None:
            continue
        if prevL is not None and abs(xL - prevL) > max_jump:
            continue
        if prevR is not None and abs(xR - prevR) > max_jump:
            continue
        prevL, prevR = xL, xR
        ys.append(y)
        xls.append(xL)
        xrs.append(xR)
    return (np.asarray(ys, float), np.asarray(xls, float),
            np.asarray(xrs, float))


def tangent_angle(Y, X, deg=2, win=22, edge_skip=2.0):
    """接触点处的局部多项式切线；返回 (poly, dx/dY, n, rms) 或 None。"""
    m = (Y >= edge_skip) & (Y <= win)
    if m.sum() < 6:
        return None
    p = np.polyfit(Y[m], X[m], deg)
    rms = float(np.sqrt(np.mean((np.polyval(p, Y[m]) - X[m]) ** 2)))
    dxdY = float(np.polyval(np.polyder(p), 0.0))
    return p, dxdY, int(m.sum()), rms


def angle_from_slope(dxdY, side):
    """由接触点切线的 dx/dY 求液内接触角（度）；side=+1 右、-1 左。"""
    return 180.0 - np.degrees(np.arctan2(1.0, side * dxdY))


# ------------------------------------------------------------------- ROI
def select_roi(img):
    """OpenCV 窗口里框选液珠，返回 (x0, y0, x1, y1)。"""
    win = "ROI: drag a box around the droplet (Enter=OK, c=Cancel)"
    r = cv2.selectROI(win, img, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(win)
    cv2.waitKey(1)
    x, y, w, h = [int(v) for v in r]
    if w <= 5 or h <= 5:
        raise SystemExit("没有选中液珠（框太小或被取消）")
    return x, y, x + w, y + h


# ---------------------------------------------------------------- measure
def find_baseline(Y, XL, XR, ext_rows=3):
    """接触线 y0（液珠与其镜像的分界）：

    * 轮廓宽度出现极小值、且之后宽度又变大（描到了镜像）→ 用镜像对称性在候选里挑；
    * 暗衬底上镜像描不到（轮廓进入衬底就断）→ 取轮廓结束行 +0.5 px。
    """
    w = XR - XL
    if w.size < 15:
        return None, None
    k = 5
    ws = np.convolve(np.pad(w, (k // 2, k // 2), mode="edge"),
                     np.ones(k) / k, mode="valid")
    d = np.diff(ws)
    cands = []
    mirror_cands = []
    for i in range(2, len(ws) - 2):
        if d[i - 1] * d[i] < 0:                    # 符号变化 → 极值
            # 用抛物线在 (i-1, i, i+1) 上细化
            a, b, c = ws[i - 1], ws[i], ws[i + 1]
            den = a - 2.0 * b + c
            off = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
            yc = Y[i] + off
            if not (Y.min() + 2 <= yc <= Y.max() - 2):
                continue
            is_min = b <= a and b <= c
            if not is_min:
                continue
            # 液珠下半部分：极小值之前宽度得是"从大变小"（排除针管-液珠交界处
            # 那种近似等宽的假极小值）
            if i < 8 or ws[i - 8] <= b + 1.5:
                continue
            cands.append(float(yc))
            # 极小值、且之后宽度又变大 → 下面还描到了镜像 → 这就是接触线
            if i + 3 < len(ws) and ws[i + 3] > b + 0.5:
                mirror_cands.append(float(yc))
    if not mirror_cands:
        # 下面没描到镜像（暗衬底上轮廓一进衬底就断了），或者极小值后没再回升：
        # 接触线就是最后一个候选极小值；连候选都没有就取轮廓结束处。
        if cands:
            return float(cands[-1]), None
        return float(Y.max()) + 0.5, None

    def sym_score(y0):
        s = 0.0
        n = 0
        kk = 1.0
        while True:
            ya, yb = y0 - kk, y0 + kk
            if ya < Y.min() or yb > Y.max():
                break
            wa = float(np.interp(ya, Y, ws))
            wb = float(np.interp(yb, Y, ws))
            s += (wa - wb) ** 2
            n += 1
            kk += 1.0
        return (s / n) if n >= 3 else 1e9

    best = min(mirror_cands, key=sym_score)
    return best, sym_score(best)


def _circle_check(Y, XL, XR, y0, w, h):
    """全局圆拟合交叉验证（角度，度）。只用液珠主体（宽度 ≥ 0.4×最大宽度，
    排除针管那段细的轮廓）。"""
    H = y0 - Y
    ww = XR - XL
    wmax = float(ww.max()) if ww.size else 0.0
    m = (H >= max(8.0, 0.08 * h)) & (H <= min(85.0, 0.9 * h))
    if wmax > 0:
        m = m & (ww >= 0.4 * wmax)
    if m.sum() > 12:
        xs = np.r_[XL[m], XR[m]]
        ys = np.r_[Y[m], Y[m]]
        Yh = y0 - ys
        A = np.c_[2 * xs, 2 * Yh, np.ones(len(xs))]
        b = xs * xs + Yh * Yh
        (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
        r = np.sqrt(c + cx * cx + cy * cy)
        d = cy          # 圆心在基线上方的高度（Yh 坐标，向上为正）
        if r > 1e-6:
            return 180.0 - np.degrees(np.arccos(np.clip(d / r, -1.0, 1.0)))
    return np.nan


def measure_image(path, roi, win=15.0, skip=2.0, y0_fixed=None):
    """一帧 → 接触角 dict。"""
    out = dict(theta=np.nan, theta_L=np.nan, theta_R=np.nan,
               theta_circle=np.nan, y0=np.nan, width=np.nan, height=np.nan,
               rms_fit=np.nan, qc=2)
    try:
        g = gray_of(imread(path))
    except Exception:                                   # noqa: BLE001
        return out
    x0, y0r, x1, y1r = roi
    cx = int(round(0.5 * (x0 + x1)))
    xl = (int(x0), int(cx))
    xr = (int(cx), int(x1))
    # 追踪范围：框内 + 往下多留一段（要看到镜像线以下的对称部分）
    ext = max(25, int(0.35 * (y1r - y0r)))
    y_from = int(y0r)
    y_to = min(g.shape[0] - 1, int(y1r + ext))
    Y, XL, XR = trace_edges(g, y_from, y_to, xl, xr)
    if len(Y) < 15:
        return out
    if y0_fixed is not None:
        y0 = float(y0_fixed)
    else:
        y0, _score = find_baseline(Y, XL, XR)
        if y0 is None:
            return out
    Hh = y0 - Y
    if (Hh > 0).sum() < 10:
        return out
    oR = tangent_angle(Hh, XR, deg=2, win=win, edge_skip=skip)
    oL = tangent_angle(Hh, XL, deg=2, win=win, edge_skip=skip)
    tR = angle_from_slope(oR[1], +1) if oR else np.nan
    tL = angle_from_slope(oL[1], -1) if oL else np.nan
    rms = max(oR[3] if oR else 9.0, oL[3] if oL else 9.0)
    ww = XR - XL
    wmax = float(ww.max()) if ww.size else 0.0
    ds = ww >= 0.4 * wmax if wmax > 0 else np.zeros(ww.size, bool)
    y_top = float(Y[ds].min()) if ds.any() else float(Y.min())
    h = float(y0 - y_top)                    # 液珠高度（不含上面那段针管）
    th_c = _circle_check(Y, XL, XR, y0, win, h)
    w_at = float(np.interp(y0, Y, XR - XL))
    out.update(theta=float(np.nanmean([tL, tR])),
               theta_L=float(tL), theta_R=float(tR),
               theta_circle=float(th_c), y0=float(y0), width=w_at,
               height=h, rms_fit=float(rms),
               trace_from=float(Y.min()), trace_to=float(Y.max()))
    if np.isfinite(tL) and np.isfinite(tR):
        out["qc"] = 1 if (abs(tL - tR) > 4 or rms > 1.5) else 0
    else:
        out["qc"] = 1
    return out


# ------------------------------------------------------------- review GUI
def select_range_gui(frames, theta, qc, title="contact angle"):
    """散点图上拖动选取有效帧范围；返回 (lo, hi) 或 None。"""
    import matplotlib
    try:
        matplotlib.use("TkAgg")
    except Exception:                                   # noqa: BLE001
        pass
    import matplotlib.pyplot as plt
    from matplotlib.widgets import SpanSelector
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                              "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    frames = np.asarray(frames, float)
    theta = np.asarray(theta, float)
    qc = np.asarray(qc)
    good = (qc < 2) & np.isfinite(theta)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.scatter(frames[good & (qc == 0)], theta[good & (qc == 0)], s=6,
               c="#1f77b4", label="qc=0")
    ax.scatter(frames[good & (qc == 1)], theta[good & (qc == 1)], s=8,
               c="#ff7f0e", label="qc=1")
    ax.set_xlabel("frame")
    ax.set_ylabel("theta (deg)")
    ax.set_title("drag to select the valid frame range  "
                 "(close window = accept)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    sel = {"r": None}

    def onselect(xmin, xmax):
        lo, hi = min(xmin, xmax), max(xmin, xmax)
        lo = max(lo, float(frames.min()))
        hi = min(hi, float(frames.max()))
        sel["r"] = (lo, hi)
        m = good & (frames >= lo) & (frames <= hi)
        if m.sum():
            t = theta[m]
            med = float(np.median(t))
            keep = np.abs(t - med) <= 7.0
            nkeep = int(keep.sum())
            mu = float(t[keep].mean()) if nkeep else float("nan")
            sd = float(t[keep].std(ddof=1)) if nkeep > 1 else 0.0
            ax.set_title("valid: %.0f..%.0f  n=%d (剔除 %d, >7° from median)  "
                         "mean=%.2f  sd=%.2f  (drag again / close = accept)"
                         % (lo, hi, nkeep, int((~keep).sum()), mu, sd))
        fig.canvas.draw_idle()

    span = SpanSelector(ax, onselect, "horizontal", useblit=True,
                        props=dict(alpha=0.25, facecolor="#d62728"))

    def onkey(event):
        if event.key in ("enter", "q", "escape"):
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", onkey)
    plt.show()
    del span
    return sel["r"]


# ------------------------------------------------------------------ plot
def _save_figs(folder, out_dir, frames, rows, valid, roi, y0_med, win, skip):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                              "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    th = np.array([r["theta"] for r in rows], float)
    thl = np.array([r["theta_L"] for r in rows], float)
    thr_ = np.array([r["theta_R"] for r in rows], float)
    qc = np.array([r["qc"] for r in rows], int)
    used = np.array([r.get("used", 1) for r in rows], int)
    fr = np.array(frames, float)
    n_used = int(used.sum())
    if n_used == 0:
        return None
    mu = float(th[used == 1].mean())
    sd = float(th[used == 1].std(ddof=1)) if n_used > 1 else 0.0
    valid_mask = None
    if valid:
        lo, hi = valid
        valid_mask = (fr >= lo) & (fr <= hi)
    base_ok = np.isfinite(th) & (qc < 2) & (valid_mask if valid_mask is not None
                                            else True)
    excl = base_ok & (used == 0)
    fig, ax = plt.subplots(2, 1, figsize=(11.0, 6.2), sharex=True,
                           gridspec_kw={"height_ratios": [2.4, 1.0]})
    ax[0].scatter(fr[qc == 0], th[qc == 0], s=8, c="#1f77b4", label="qc=0")
    ax[0].scatter(fr[qc == 1], th[qc == 1], s=10, c="#ff7f0e", label="qc=1")
    ax[0].scatter(fr[qc >= 2], th[qc >= 2], s=10, c="#d62728", label="qc=2")
    if excl.any():
        ax[0].scatter(fr[excl], th[excl], s=22, marker="x", c="#7f7f7f",
                      label="excluded (>7° from median)")
    ax[0].plot(fr, thl, lw=0.4, color="#2ca02c", alpha=0.6, label="left")
    ax[0].plot(fr, thr_, lw=0.4, color="#9467bd", alpha=0.6, label="right")
    if valid:
        ax[0].axvspan(valid[0], valid[1], color="#d62728", alpha=0.08)
    ax[0].axhline(mu, color="crimson", ls="--", lw=1,
                  label="mean %.2f° (n=%d)" % (mu, n_used))
    ax[0].set_ylabel("contact angle (deg)")
    ax[0].set_title("contact angle per frame  (valid range shaded; "
                    "|theta - median| > 7° excluded)")
    ax[0].grid(alpha=0.25)
    ax[0].legend(fontsize=8, loc="best", ncol=3)
    ax[1].scatter(fr, np.array([r["rms_fit"] for r in rows], float), s=6,
                  c="#7f7f7f")
    ax[1].set_ylabel("fit rms (px)")
    ax[1].set_xlabel("frame")
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig_theta.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)

    # 6 帧叠加示意（在有效范围内均匀取）
    ok_idx = np.nonzero(used == 1)[0]
    if ok_idx.size:
        pick = ok_idx[np.linspace(0, ok_idx.size - 1, min(6, ok_idx.size)).astype(int)]
        tiles = []
        for i in pick:
            r = rows[i]
            img = _overlay_for(folder, frames[i], roi, r, y0_med, win, skip)
            if img is not None:
                tiles.append(img)
        if tiles:
            h = min(t.shape[0] for t in tiles)
            tiles = [t[:h] for t in tiles]
            cols = min(3, len(tiles))
            rowsimgs = [np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]
            wmax = max(im.shape[1] for im in rowsimgs)
            rowsimgs = [np.pad(im, ((0, 0), (0, wmax - im.shape[1]), (0, 0)),
                               constant_values=255) for im in rowsimgs]
            mont = np.vstack(rowsimgs)
            cv2.imwrite(os.path.join(out_dir, "fig_fit_montage.png"), mont)
    return p


def _overlay_for(folder, frame, roi, r, y0_med, win, skip):
    try:
        g = gray_of(imread(_image_path(folder, frame)))
    except Exception:                                   # noqa: BLE001
        return None
    img = cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    y0 = r.get("y0") or y0_med
    x0, y0r, x1, y1r = roi
    cx = int(round(0.5 * (x0 + x1)))
    ext = max(25, int(0.35 * (y1r - y0r)))
    Y, XL, XR = trace_edges(g, int(y0r), min(g.shape[0] - 1, int(y1r + ext)),
                            (int(x0), cx), (cx, int(x1)))
    for yy, xl, xr_ in zip(Y, XL, XR):
        if abs(yy - y0) <= max(win + 10, 25):
            cv2.circle(img, (int(round(xl)), int(yy)), 1, (0, 220, 0), -1)
            cv2.circle(img, (int(round(xr_)), int(yy)), 1, (0, 220, 0), -1)
    cv2.line(img, (int(x0), int(y0)), (int(x1), int(y0)), (0, 255, 0), 1)
    # tangents
    Hh = y0 - Y
    oR = tangent_angle(Hh, XR, deg=2, win=win, edge_skip=skip)
    oL = tangent_angle(Hh, XL, deg=2, win=win, edge_skip=skip)
    for o, side, th in ((oR, +1, r.get("theta_R")), (oL, -1, r.get("theta_L"))):
        if o is None or not np.isfinite(th or np.nan):
            continue
        xc = float(np.polyval(o[0], 0.0))
        L = max(18.0, win * 1.4)
        cv2.line(img, (int(xc), int(y0)),
                 (int(xc - side * np.cos(np.radians(th)) * L),
                  int(y0 - np.sin(np.radians(th)) * L)), (255, 90, 0), 2)
        cv2.circle(img, (int(xc), int(y0)), 3, (0, 0, 255), -1)
    # crop around the drop
    gy0 = int(max(0, y0r - 20))
    gy1 = int(min(g.shape[0], y0 + 30))
    gx0 = int(max(0, x0 - 20))
    gx1 = int(min(g.shape[1], x1 + 20))
    crop = img[gy0:gy1, gx0:gx1]
    crop = cv2.resize(crop, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    txt = "f%d  theta=%.2f (L%.2f R%.2f)" % (
        frame, r.get("theta", np.nan) or np.nan,
        r.get("theta_L", np.nan) or np.nan, r.get("theta_R", np.nan) or np.nan)
    crop = cv2.copyMakeBorder(crop, 26, 4, 4, 4, cv2.BORDER_CONSTANT,
                              value=(255, 255, 255))
    cv2.putText(crop, txt, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0), 1, cv2.LINE_AA)
    return crop


_IMG_INDEX = {}


def _image_path(folder, frame):
    return _IMG_INDEX.get(int(frame), "")


# ------------------------------------------------------------------- main
def run_folder(folder, out_name="result", roi=None, valid_range=None,
               win=15.0, skip=2.0, workers=0,
               no_review=False, y0_fixed=None):
    folder = os.path.abspath(folder)
    images = sorted(f for f in os.listdir(folder)
                    if os.path.splitext(f)[1].lower() in IMG_EXT)
    if not images:
        raise SystemExit("文件夹里没有图片：%s" % folder)
    images = [os.path.join(folder, f) for f in images]
    _IMG_INDEX.clear()
    for i, p in enumerate(images):
        _IMG_INDEX[i] = p
    out_dir = os.path.join(folder, out_name)
    os.makedirs(out_dir, exist_ok=True)
    res_path = os.path.join(out_dir, "result.json")
    if roi is None:
        # 每次运行都重新框选第一帧（不给 --roi 就一定会弹出 OpenCV 窗口）
        img0 = imread(images[0])                        # 只框第一帧
        g0 = gray_of(img0)
        vis = cv2.cvtColor(np.clip(g0, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        roi = select_roi(vis)
    roi = tuple(int(v) for v in roi)
    print("ROI = x [%d, %d]  y [%d, %d]"
          % (roi[0], roi[2], roi[1], roi[3]))
    if y0_fixed is None:
        # 接触线只在第一帧找一次，后面所有帧都用它（液珠位置视为不变）；
        # 每次运行都重新找，不沿用上次 result.json 里的 y0（旧版本可能算错过）
        r0 = measure_image(images[0], roi, win=win, skip=skip)
        if np.isfinite(r0["y0"]):
            y0_fixed = float(r0["y0"])
            print("接触线 y0 = %.2f （第一帧自动）" % y0_fixed)
            if r0.get("trace_from") is not None:
                print("  第一帧轮廓行 %.0f..%.0f（ROI 下沿 %.0f）"
                      % (r0["trace_from"], r0["trace_to"], roi[3]))
                if r0["trace_from"] is not None and \
                        y0_fixed - r0["trace_from"] < 20:
                    print("  [warn] 接触线离液珠顶部 <20 px：ROI 可能没框到"
                          "液珠底部/衬底，或者这张图不是液珠")
        else:
            print("[warn] 第一帧没找到接触线，后面逐帧找")
    else:
        print("接触线 y0 = %.2f （手动 --y0）" % float(y0_fixed))

    n = len(images)
    rows = [None] * n

    def one(i):
        r = measure_image(images[i], roi, win=win, skip=skip,
                          y0_fixed=y0_fixed)
        r["frame"] = i
        r["file"] = os.path.basename(images[i])
        return r

    ws = int(workers or 0)
    if ws <= 0:
        ws = max(1, min(8, os.cpu_count() or 4))
    print("measuring %d frames ..." % n)
    if ws > 1:
        with ThreadPoolExecutor(max_workers=ws) as ex:
            for k, r in enumerate(ex.map(one, range(n))):
                rows[k] = r
                if (k + 1) % 100 == 0 or k + 1 == n:
                    print("  %d/%d" % (k + 1, n), flush=True)
    else:
        for k in range(n):
            rows[k] = one(k)
            if (k + 1) % 100 == 0 or k + 1 == n:
                print("  %d/%d" % (k + 1, n), flush=True)

    y0s = [r["y0"] for r in rows if np.isfinite(r["y0"])]
    y0_med = float(np.median(y0s)) if y0s else float("nan")
    frames = np.arange(n)

    # 人工审核：拖动选有效帧范围
    if valid_range is not None:
        valid = tuple(valid_range)
    elif not no_review:
        valid = select_range_gui(frames, [r["theta"] for r in rows],
                                 [r["qc"] for r in rows])
        if valid is None:
            valid = (0, n - 1)
    else:
        valid = (0, n - 1)
    valid = (float(min(valid)), float(max(valid)))
    valid = (max(0.0, valid[0]), min(float(n - 1), valid[1]))
    print("valid range: %.0f .. %.0f" % valid)

    # 统计（只统计 qc<2 且在有效范围内）；再剔除与中位数相差 > 7° 的值
    sel0 = [r for r in rows
            if r["qc"] < 2 and np.isfinite(r["theta"])
            and valid[0] <= r["frame"] <= valid[1]]
    th0 = np.array([r["theta"] for r in sel0], float)
    med0 = float(np.median(th0)) if th0.size else float("nan")
    if th0.size:
        keep = np.abs(th0 - med0) <= 7.0
    else:
        keep = np.zeros(0, bool)
    sel = [sel0[i] for i in range(len(sel0)) if keep[i]]
    n_excl = int((~keep).sum()) if th0.size else 0
    used_ids = set(r["frame"] for r in sel)
    for r in rows:
        r["used"] = 1 if r["frame"] in used_ids else 0
    if n_excl:
        print("剔除 %d 帧（与中位数 %.2f° 相差 > 7°）" % (n_excl, med0))
    ths = np.array([r["theta"] for r in sel], float)
    if ths.size:
        mean = float(ths.mean())
        std = float(ths.std(ddof=1)) if ths.size > 1 else 0.0
        sem = std / np.sqrt(ths.size)
    else:
        mean = std = sem = float("nan")

    def _nanmean(vals):
        a = np.asarray([v for v in vals if v is not None], float)
        a = a[np.isfinite(a)]
        return float(a.mean()) if a.size else float("nan")

    stat = dict(mean=mean, std=std, sem=sem, n=int(ths.size),
                median=med0, n_excluded=n_excl, outlier_deg=7.0,
                theta_L_mean=_nanmean([r["theta_L"] for r in sel]),
                theta_R_mean=_nanmean([r["theta_R"] for r in sel]),
                theta_circle_mean=_nanmean([r["theta_circle"] for r in sel]),
                width_mean=_nanmean([r["width"] for r in sel]))

    cols = ["frame", "file", "theta", "theta_L", "theta_R", "theta_circle",
            "y0", "width", "height", "rms_fit", "qc", "used"]
    with open(os.path.join(out_dir, "per_frame.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "n", "mean", "std", "sem", "median", "n_excluded", "outlier_deg",
            "theta_L_mean", "theta_R_mean",
            "theta_circle_mean", "width_mean", "valid_from", "valid_to",
            "roi_x0", "roi_y0", "roi_x1", "roi_y1", "y0"])
        w.writeheader()
        w.writerow(dict(stat, valid_from=valid[0], valid_to=valid[1],
                        roi_x0=roi[0], roi_y0=roi[1], roi_x1=roi[2],
                        roi_y1=roi[3], y0=y0_med))
    js = dict(schema="jetreflect/contact-angle-1", folder=folder,
              roi=list(roi), win=win, skip=skip, y0=y0_med,
              n_frames=n, valid_range=list(valid), stats=stat)
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(js, f, ensure_ascii=False, indent=2)
    p = _save_figs(folder, out_dir, frames, rows, valid, roi, y0_med,
                   win, skip)
    print("summary ->", os.path.join(out_dir, "summary.csv"))
    if p:
        print("figure  ->", p)
    if ths.size:
        print("theta = %.2f +- %.2f  (n=%d, valid %.0f..%.0f, 剔除 %d)"
              % (mean, std, ths.size, valid[0], valid[1], n_excl))
    return js


def main(argv=None):
    ap = argparse.ArgumentParser(prog="20_measure_contact_angle",
                                 description="接触角测量（框选液珠 + 拖动选有效范围）")
    ap.add_argument("folder", help="图片文件夹")
    ap.add_argument("--out", default="result", help="子文件夹名（默认 result）")
    ap.add_argument("--roi", default=None,
                    help="ROI：x0,y0,x1,y1（不给就用 OpenCV 窗口框选第一帧）")
    ap.add_argument("--range", default=None,
                    help="有效帧范围 a,b（不给就弹出散点图拖动选择）")
    ap.add_argument("--win", type=float, default=15.0,
                    help="切线拟合窗口高度 (px，默认 15)")
    ap.add_argument("--skip", type=float, default=2.0,
                    help="接触线上方跳过多少 px (默认 2)")
    ap.add_argument("--workers", type=int, default=0,
                    help="并行线程数（默认 0=自动）")
    ap.add_argument("--no-review", action="store_true",
                    help="不做交互审核，用全部有效帧")
    ap.add_argument("--y0", type=float, default=None,
                    help="固定接触线 y0（px）；不给就逐帧自动找")
    args = ap.parse_args(argv)
    roi = None
    if args.roi:
        roi = tuple(float(v) for v in args.roi.split(","))
    valid = None
    if args.range:
        a, b = args.range.split(",")
        valid = (float(a), float(b))
    def _has_img(d):
        try:
            return any(os.path.splitext(f)[1].lower() in IMG_EXT
                       for f in os.listdir(d)
                       if os.path.isfile(os.path.join(d, f)))
        except OSError:
            return False

    folder = os.path.abspath(args.folder)
    if _has_img(folder):
        targets = [folder]
    else:
        targets = [os.path.join(folder, d) for d in sorted(os.listdir(folder))
                   if os.path.isdir(os.path.join(folder, d))
                   and _has_img(os.path.join(folder, d))]
        if not targets:
            raise SystemExit("文件夹里没有图片：%s" % folder)
        print("子文件夹：", ", ".join(os.path.basename(t) for t in targets))
    for t in targets:
        print("\n== %s" % t)
        run_folder(t, out_name=args.out, roi=roi, valid_range=valid,
                   win=args.win, skip=args.skip, workers=args.workers,
                   no_review=args.no_review, y0_fixed=args.y0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
