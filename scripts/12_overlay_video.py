# -*- coding: utf-8 -*-
"""把一组测量结果渲染成带标注的 MP4（基准面 + 入射轴 + 出流轴 + 数值）。

    python 12_overlay_video.py <组目录> [--out 输出.mp4] [--fps 30] [--scale 1.5]
        [--overlay jet|slip|both|none] [--slip-dir slip_length] [--workers N]

组目录里需要有 jet_angle/result.json（02_measure.py 的产物）和原始 tif。

性能：TIFF 用 tifffile 读（没有 libtiff 标签警告，比 cv2 快 2 倍以上），
缩放/画线/画点用 OpenCV，只有中文文字用 PIL（画成小补丁再贴上去），
读图+缩放+标注放在线程池里并行。
"""
import argparse
import json
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2

try:
    cv2.setLogLevel(0)
except Exception:
    pass
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import tifffile
except Exception:                                        # pragma: no cover
    tifffile = None

C_BASE = (0, 190, 255)        # 基准面（青色，RGB）
C_INC = (255, 210, 0)         # 入射轴（琥珀）
C_REF = (60, 235, 110)        # 出流轴（绿）
C_NRM = (215, 215, 215)       # 法线（灰）
C_IMP = (255, 120, 20)        # 冲击点（橙）
C_OK = (60, 235, 110)
C_NONE = (255, 190, 60)
C_BAD = (255, 90, 90)
C_SLIP = (80, 170, 255)       # 滑移长度（橙）

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
]
_FONTS = {}
_FONT_LOCK = threading.Lock()


def font(size, bold=True):
    key = (threading.get_ident(), int(size), bool(bold))
    f = _FONTS.get(key)
    if f is not None:
        return f
    f = None
    for p in ([FONT_CANDIDATES[0], FONT_CANDIDATES[1]] if bold
              else [FONT_CANDIDATES[1], FONT_CANDIDATES[2]]):
        if os.path.exists(p):
            try:
                f = ImageFont.truetype(p, int(size))
                break
            except OSError:
                continue
    if f is None:
        f = ImageFont.load_default()
    with _FONT_LOCK:
        _FONTS[key] = f
    return f


def bgr(col):
    """RGB 三元组 -> OpenCV 的 BGR."""
    return (int(col[2]), int(col[1]), int(col[0]))


def read_frame(path):
    """读一帧 -> BGR uint8。优先 tifffile（无 libtiff 警告、快），失败退回 cv2."""
    img = None
    if tifffile is not None:
        try:
            img = tifffile.imread(path)
        except Exception:
            img = None
    if img is None:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    else:
        img = np.ascontiguousarray(img[:, :, ::-1])       # RGB -> BGR
    return img


def line_pts(a, b, c, w, h):
    """直线 a*x+b*y+c=0 与图像边框的交点（返回两点或 None）。"""
    if abs(b) < 1e-9:
        x = -c / a
        if 0 <= x <= w:
            return (x, 0.0), (x, float(h))
        return None
    pts = []
    for x in (0.0, float(w)):
        y = -(a * x + c) / b
        if 0 <= y <= h:
            pts.append((x, y))
    for y in (0.0, float(h)):
        x = -(b * y + c) / a
        if 0 <= x <= w:
            pts.append((x, y))
    if len(pts) < 2:
        return None
    pts.sort()
    return pts[0], pts[-1]


def unit(a, b):
    n = math.hypot(a, b) or 1.0
    return a / n, b / n


def dashed_cv(img, p0, p1, color, width=2, dash=9, gap=7):
    x0, y0 = p0
    x1, y1 = p1
    L = math.hypot(x1 - x0, y1 - y0)
    if L < 1e-6:
        return
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    t = 0.0
    col = bgr(color)
    while t < L:
        t2 = min(t + dash, L)
        cv2.line(img, (int(round(x0 + ux * t)), int(round(y0 + uy * t))),
                 (int(round(x0 + ux * t2)), int(round(y0 + uy * t2))),
                 col, width, cv2.LINE_AA)
        t += dash + gap


def _text_patch(text, fs, color):
    """把一行文字画成 RGBA 小图（PIL，支持中文）。"""
    f = font(fs)
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1), (0, 0, 0, 0)))
    w = int(math.ceil(probe.textlength(text, font=f))) + 2
    h = int(math.ceil(fs * 1.45))
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((0, 0), text, font=f, fill=color)
    return np.asarray(im)


def _panel_patch(lines, fs, pad=10, gap=6, alpha=150):
    """左上角半透明信息面板（RGBA 小图）。lines: [(text, rgba)]"""
    f = font(fs)
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1), (0, 0, 0, 0)))
    wmax = max(probe.textlength(t, font=f) for t, _ in lines)
    htot = len(lines) * (fs + gap)
    w = int(math.ceil(wmax)) + 2 * pad
    h = int(math.ceil(htot)) + 2 * pad - gap
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=8,
                        fill=(0, 0, 0, alpha),
                        outline=(255, 255, 255, 60), width=1)
    y = pad
    for t, col in lines:
        d.text((pad, y), t, font=f, fill=col)
        y += fs + gap
    return np.asarray(im)


def _paste(dst, rgba, xy):
    """把 RGBA 小图贴到 BGR 帧上（带 alpha 混合）。"""
    x, y = int(xy[0]), int(xy[1])
    h, w = rgba.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    a = sub[..., 3:4].astype(np.float32) / 255.0
    rgb = sub[..., :3].astype(np.float32)[:, :, ::-1]      # RGB -> BGR
    reg = dst[y0:y1, x0:x1].astype(np.float32)
    dst[y0:y1, x0:x1] = (reg * (1 - a) + rgb * a).astype(np.uint8)


def _legend_patch(items, fs, scale):
    """左下角图例（RGBA 小图），整个视频只画一次。"""
    f = font(fs, bold=False)
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1), (0, 0, 0, 0)))
    widths = [28 + probe.textlength(name, font=f) + 20 for _, name in items]
    w = int(math.ceil(sum(widths))) + 8
    h = int(math.ceil(fs * 1.5)) + 6
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x = 0
    y = 3
    for col, name in items:
        d.line([(x, y + fs // 2 + 2), (x + 22, y + fs // 2 + 2)],
               fill=col + (255,), width=3)
        d.text((x + 28, y), name, font=f, fill=(255, 255, 255, 235))
        x += 28 + probe.textlength(name, font=f) + 20
    return np.asarray(im)


def _resolve_out(out, root):
    """解析 --out：

    * 不给       -> <组目录>/overlay.mp4（默认）；
    * 给目录（存在，或以 / \\ 结尾，或没有 .mp4 后缀）-> <目录>/overlay.mp4（会自动建目录）；
    * 给纯文件名 -> <组目录>/<文件名>（也是原目录下）；
    * 给其它路径 -> 按给定路径（会自动建父目录）。
    """
    if not out:
        return os.path.join(root, "overlay.mp4")
    out = os.path.expanduser(str(out))
    if os.path.isdir(out) or out.endswith(("/", "\\")) or \
            not out.lower().endswith(".mp4"):
        os.makedirs(out, exist_ok=True)
        return os.path.join(out, "overlay.mp4")
    parent = os.path.dirname(out)
    if not parent:
        return os.path.join(root, out)          # 纯文件名 -> 组目录
    os.makedirs(parent, exist_ok=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="12_overlay_video",
                                 description="测量结果叠加视频")
    ap.add_argument("group", help="组目录（含 jet_angle/result.json）")
    ap.add_argument("--out", default=None,
                    help="输出 mp4 路径，或输出目录（默认 <组目录>/overlay.mp4）")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--no-panel", action="store_true",
                    help="不画左上角的帧号/角度信息框")
    ap.add_argument("--overlay", choices=["jet", "slip", "both", "none"],
                    default="jet",
                    help="叠加内容：jet=射流（默认）/ slip=滑移长度 / both / none")
    ap.add_argument("--slip-dir", default="slip_length",
                    help="滑移长度结果目录（默认 <组>/slip_length）")
    ap.add_argument("--workers", type=int, default=0,
                    help="并行线程数（默认 0=自动，用 CPU 核数）")
    args = ap.parse_args(argv)

    mode = args.overlay
    draw_jet = mode in ("jet", "both")
    draw_slip = mode in ("slip", "both")

    root = os.path.abspath(args.group)
    res_path = os.path.join(root, "jet_angle", "result.json")
    if not os.path.exists(res_path):
        raise SystemExit("找不到 %s" % res_path)
    with open(res_path, encoding="utf-8") as f:
        res = json.load(f)
    frames = res["frames"]
    W, H = res["image_size"]
    bl = res["baseline"]["line"]
    _n = math.hypot(bl["a"], bl["b"]) or 1.0
    a_b, b_b, c_b = bl["a"] / _n, bl["b"] / _n, bl["c"] / _n

    # 滑移长度结果（可选，按帧号索引）
    slip_by = {}
    if draw_slip:
        sp = os.path.join(root, args.slip_dir, "result.json")
        if os.path.exists(sp):
            with open(sp, encoding="utf-8") as f:
                sj = json.load(f)
            for r in sj.get("frames") or []:
                slip_by[int(r.get("frame", -1))] = r
        else:
            print("  [warn] 没有 %s，只画射流" % sp)

    out = _resolve_out(args.out, root)
    s = args.scale
    vw, vh = int(round(W * s)), int(round(H * s))
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (vw, vh))
    if not writer.isOpened():
        raise SystemExit("无法创建视频：%s" % out)

    end = len(frames) if args.end < 0 else min(args.end, len(frames))
    idx = list(range(args.start, end, max(1, args.stride)))

    seg_base = line_pts(a_b, b_b, c_b, W, H)
    legend_items = []
    if draw_jet:
        legend_items += [(C_BASE, "基准面"), (C_INC, "入射轴"),
                         (C_REF, "出流轴"), (C_NRM, "法线")]
    if draw_slip:
        legend_items += [(C_SLIP, "滑移长度")]
    legend = (_legend_patch(legend_items, int(14 * s / 1.5), s)
              if legend_items else None)
    legend_xy = (8, vh - (legend.shape[0] if legend is not None else 0) - 12)
    fs_panel = int(17 * s / 1.5)
    fs_slip = int(15 * s / 1.5)

    def render_one(i):
        fr = frames[i]
        img = read_frame(os.path.join(root, fr["file"]))
        if img is None:
            return None
        if s != 1.0:
            interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
            img = cv2.resize(img, (vw, vh), interpolation=interp)

        def S(p):
            return (int(round(p[0] * s)), int(round(p[1] * s)))

        # ---- 基准面 / 射流叠加 ----
        if draw_jet and seg_base:
            cv2.line(img, S(seg_base[0]), S(seg_base[1]), bgr(C_BASE), 2,
                     cv2.LINE_AA)
        x_imp, y_imp = fr.get("x_imp"), fr.get("y_imp")
        ok = fr.get("status") == "ok" and x_imp is not None
        if draw_jet and x_imp is not None:
            nx, ny = -a_b, -b_b
            if ny > 0:
                nx, ny = -nx, -ny
            dashed_cv(img, S((x_imp, y_imp)),
                      S((x_imp + nx * 118, y_imp + ny * 118)),
                      C_NRM, width=2, dash=int(11 * s), gap=int(7 * s))
            inc = fr.get("inc_line")
            if inc:
                ia, ib = unit(inc["a"], inc["b"])
                dx, dy = ib, -ia
                if dy > 0:
                    dx, dy = -dx, -dy
                cv2.line(img, S((x_imp + dx * 30, y_imp + dy * 30)),
                         S((x_imp + dx * 330, y_imp + dy * 330)),
                         bgr(C_INC), 2, cv2.LINE_AA)
            if ok and fr.get("ref_seg"):
                (x0, y0), (x1, y1) = fr["ref_seg"]
                cv2.line(img, S((x0, y0)), S((x1, y1)), bgr(C_REF), 3,
                         cv2.LINE_AA)
                for xx, yy in ((x0, y0), (x1, y1)):
                    cv2.circle(img, S((xx, yy)), max(1, int(round(3 * s))),
                               bgr(C_REF), 2, cv2.LINE_AA)
            cv2.circle(img, S((x_imp, y_imp)), max(1, int(round(5 * s))),
                       bgr(C_IMP), -1, cv2.LINE_AA)
            cv2.circle(img, S((x_imp, y_imp)), max(1, int(round(5 * s))),
                       (20, 20, 20), 1, cv2.LINE_AA)

        # ---- 滑移长度 ----
        sr = slip_by.get(int(fr.get("frame", i))) if draw_slip else None
        if draw_slip and sr and sr.get("status") == "ok" \
                and sr.get("p_start") and sr.get("p_end"):
            ps = sr["p_start"]
            pe = sr["p_end"]
            pc = sr.get("p_contact")
            nx, ny = -a_b, -b_b

            def _cal(q, col):
                cv2.line(img, S((q[0] + nx * 28, q[1] + ny * 28)),
                         S((q[0] - nx * 28, q[1] - ny * 28)), bgr(col), 2,
                         cv2.LINE_AA)
                cv2.circle(img, S(q), max(1, int(round(3 * s))), bgr(col), -1,
                           cv2.LINE_AA)

            _cal(pe, C_SLIP)
            if pc:
                _cal(pc, (255, 0, 255))
                cv2.line(img, S(pc), S(pe), bgr((255, 0, 255)), 2, cv2.LINE_AA)
            else:
                _cal(ps, C_SLIP)
                cv2.line(img, S(ps), S(pe), bgr(C_SLIP), 2, cv2.LINE_AA)
            txt = "L = %.1f px" % sr["slip_px"]
            if sr.get("slip_mm") is not None:
                txt += " = %.3f mm" % sr["slip_mm"]
            if sr.get("slip_c_px") is not None:
                txt += "  (contact %.1f px)" % sr["slip_c_px"]
            patch = _text_patch(txt, fs_slip, C_SLIP)
            _paste(img, patch, S((pe[0] + 8, pe[1] - 22)))

        # ---- 信息面板 ----
        if not args.no_panel:
            st = fr.get("status", "?")
            st_txt, st_col = {"ok": ("有效", C_OK), "none": ("无出流", C_NONE),
                              "invalid": ("无效", C_BAD)}.get(st, (st, C_NRM))
            lines = [("帧 %d / %d" % (i + 1, len(frames)),
                      (255, 255, 255, 255))]
            if ok:
                lines.append(("θi = %.2f°    θr = %.2f°"
                              % (fr["theta_i"], fr["theta_r"]),
                              (255, 255, 255, 255)))
                rho_txt = ("%.2f" % fr["rho"]) if fr.get("rho") is not None \
                    else "—"
                lines.append(("ρ = %s     %s" % (rho_txt, st_txt), st_col))
            else:
                lines.append(("θi = %.2f°" % fr["theta_i"]
                              if fr.get("theta_i") is not None else "θi = —",
                              (255, 255, 255, 255)))
                lines.append(("θr = —", (200, 200, 200, 255)))
                lines.append((st_txt, st_col))
            if draw_slip:
                if sr and sr.get("status") == "ok":
                    lines.append(("L = %.1f px  %.3f mm"
                                  % (sr["slip_px"], sr.get("slip_mm") or 0.0),
                                  C_SLIP + (255,)))
                else:
                    lines.append(("L = —", (200, 200, 200, 255)))
            _paste(img, _panel_patch(lines, fs_panel), (14, 14))

        # ---- 底部图例 ----
        if legend is not None:
            _paste(img, legend, legend_xy)
        return img

    workers = args.workers or max(1, min(8, os.cpu_count() or 4))
    n_frames = len(idx)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {}

        def submit(k):
            futs[k] = ex.submit(render_one, idx[k])

        look = max(4, workers * 2)
        nxt = 0
        while nxt < min(look, n_frames):
            submit(nxt)
            nxt += 1
        for k in range(n_frames):
            img = futs.pop(k).result()
            if img is not None:
                writer.write(img)
            if nxt < n_frames:
                submit(nxt)
                nxt += 1
            if k % 200 == 0:
                print("  %d/%d" % (k + 1, n_frames), flush=True)

    writer.release()
    print("video ->", out)


if __name__ == "__main__":
    sys.exit(main())
