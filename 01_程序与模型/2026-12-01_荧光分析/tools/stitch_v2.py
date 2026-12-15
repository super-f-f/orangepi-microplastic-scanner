# -*- coding: utf-8 -*-
"""网格扫描拼接 v2 —— 平场 + 图优化的全局对齐 + Voronoi 缝合成。

与板端 stitch_grid.py（按格号平铺）和第一组的 SIFT 顺序串接不同，本脚本：

1. 用 SIFT 精修每条相邻边，但**不信任单条边**：先稳健估计 px/mm，
   偏离先验超过 TOL_PX 的边判为疑似误匹配，退回机械步距。
2. 把 30 帧当成图上的节点，49 条边（水平 24 + 垂直 25）做**加权最小二乘**，
   机械先验作为低权重约束兜底 —— 单条边失败不会断链，误差全局均摊。
3. 合成用 **Voronoi（离帧中心最近的像素取该帧）**：帧边缘的暗角天然被弃用，
   同一颗粒只落在一帧里，不产生半透明稀释；重叠再大也不会重复计数。

用法：
    python tools/stitch_v2.py --dir "1121第二组" [--pitch 3.0] [--flat] [--out panorama_v2.jpg]

输出：panorama_v2.jpg / panorama_v2_report.txt（格式对齐第一组报告）
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

# 第一组实测（5.00mm 步距）：648.2px / 650.7px → 每个 mm 的像素数
PRIOR_PX_PER_MM_X = 648.2 / 5.0
PRIOR_PX_PER_MM_Y = 650.7 / 5.0
TOL_PX = 25.0                 # 与机械先验偏离超过这个像素数，视为误匹配
MIN_INLIERS = 10              # 少于这么多内点，边判为失败
FEATHER_PX = 0                 # 0 = 纯 Voronoi 硬缝（不稀释颗粒）


def imread_u(path):
    """读图，支持中文路径。"""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_u(path, img, quality=95):
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return False
    buf.tofile(path)
    return True


FLAT_SIGMA = 110.0            # 平场背景的尺度（远大于颗粒 ~10px，远小于帧幅 1280px）
COMPOSE_P = 6.0               # 融合权重指数：帧中心权重 1、边缘趋 0。越大越接近硬切


def flat_ref(frames, sigma=FLAT_SIGMA):
    """求全局参考背景：各帧自身低频背景的逐通道中位数。

    把每帧拉向同一个目标，而不是拉向自己 —— 这是消除「帧间色差/亮度台阶」
    （Voronoi 硬缝下表现为棋盘格）的关键。
    """
    means = []
    for img in frames.values():
        bg = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)
        means.append(bg.reshape(-1, 3).mean(axis=0))
    if not means:
        return np.array([128.0, 128.0, 128.0], np.float32)
    return np.median(np.array(means, np.float32), axis=0)


def flat_field(img, sigma=FLAT_SIGMA, ref=None):
    """平场校正：除以自身低频背景再乘全局参考，逐通道增益。

    消除暗角与帧间亮度/色温差；颗粒是高频，不受影响。
    """
    f = img.astype(np.float32)
    bg = cv2.GaussianBlur(f, (0, 0), sigma)
    bg = np.maximum(bg, 8.0)
    target = ref if ref is not None else bg.reshape(-1, 3).mean(axis=0)
    gain = np.clip(target / bg, 0.55, 1.8)
    return np.clip(f * gain, 0, 255).astype(np.uint8)


class GridStitcher:
    """按 (row, col) 组织的一批帧，负责配准 / 全局对齐 / 合成。"""

    def __init__(self, frames, pitch_mm, cols, rows):
        self.frames = frames          # {(r, c): BGR}
        self.pitch = float(pitch_mm)
        self.cols = cols
        self.rows = rows
        self.keys = sorted(frames)
        self.sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.008, edgeThreshold=12)
        self._feat = {}
        self.edges = []               # [kind, (r1,c1), (r2,c2), dx, dy, inl, src]

    # ---------- 特征 ----------
    def _features(self, key):
        if key in self._feat:
            return self._feat[key]
        gray = cv2.cvtColor(self.frames[key], cv2.COLOR_BGR2GRAY)
        kp, des = self.sift.detectAndCompute(gray, None)
        self._feat[key] = (kp, des)
        return kp, des

    def _match_pair(self, ka, kb):
        """返回 (dx, dy, inliers) 或 None。dx,dy 是 kb 相对 ka 的平移。"""
        kp1, d1 = self._features(ka)
        kp2, d2 = self._features(kb)
        if d1 is None or d2 is None or len(kp1) < 8 or len(kp2) < 8:
            return None
        bf = cv2.BFMatcher(cv2.NORM_L2)
        knn = bf.knnMatch(d1, d2, k=2)
        good = [m for pair in knn if len(pair) == 2 for m, n in [pair]
                if m.distance < 0.78 * n.distance]
        if len(good) < MIN_INLIERS:
            return None
        p1 = np.array([kp1[m.queryIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)
        p2 = np.array([kp2[m.trainIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)
        M, inl = cv2.estimateAffinePartial2D(
            p1, p2, method=cv2.RANSAC, ransacReprojThreshold=2.0,
            maxIters=8000, confidence=0.9995)
        if M is None or inl is None:
            return None
        n_in = int(inl.sum())
        if n_in < MIN_INLIERS:
            return None
        return float(M[0, 2]), float(M[1, 2]), n_in

    # ---------- 边 ----------
    def build_edges(self):
        """枚举相邻边并配准，用机械先验做守卫。"""
        raw = []
        for r in range(1, self.rows + 1):
            for c in range(1, self.cols):
                raw.append(["h", (r, c), (r, c + 1)])
        for r in range(1, self.rows):
            for c in range(1, self.cols + 1):
                raw.append(["v", (r, c), (r + 1, c)])

        # 先用成功的 SIFT 结果稳健估计 px/mm（中位数，抗离群）
        meas_x, meas_y = [], []
        for e in raw:
            res = self._match_pair(e[1], e[2])
            e.append(res)
            if res:
                (meas_x if e[0] == "h" else meas_y).append(res)
        px_x = PRIOR_PX_PER_MM_X
        px_y = PRIOR_PX_PER_MM_Y
        if len(meas_x) >= 3:
            px_x = float(np.median([m[0] / self.pitch for m in meas_x]))
        if len(meas_y) >= 3:
            px_y = float(np.median([m[1] / self.pitch for m in meas_y]))

        self.px_per_mm = (px_x, px_y)
        self.scale_sources = ["匹配位移估计" if len(m) >= 3 else "机械先验" for m in (meas_x, meas_y)]
        prior_x = px_x * self.pitch
        prior_y = px_y * self.pitch

        for e in raw:
            kind, ka, kb, res = e[0], e[1], e[2], e[3]
            ex, ey = (prior_x, 0.0) if kind == "h" else (0.0, prior_y)
            if res and abs(res[0] - ex) <= TOL_PX and abs(res[1] - ey) <= TOL_PX:
                self.edges.append([kind, ka, kb, res[0], res[1], res[2], "SIFT"])
            else:
                src = "先验(拒SIFT)" if res else "先验(无匹配)"
                self.edges.append([kind, ka, kb, ex, ey, 0, src])

    # ---------- 全局对齐 ----------
    def solve(self):
        """加权最小二乘解每帧的绝对位置（X/Y 解耦）。"""
        idx = {k: i for i, k in enumerate(self.keys)}
        n = len(self.keys)
        A = np.zeros((len(self.edges), n), dtype=np.float64)
        bx = np.zeros(len(self.edges))
        by = np.zeros(len(self.edges))
        w = np.zeros(len(self.edges))
        for i, (kind, ka, kb, dx, dy, inl, src) in enumerate(self.edges):
            ia, ib = idx[ka], idx[kb]
            A[i, ib] = 1.0
            A[i, ia] = -1.0
            bx[i], by[i] = dx, dy
            w[i] = float(min(inl, 100)) if src == "SIFT" else 1.0
        # 锚定第一帧到原点（大权重，避免整体漂移）
        anchor = np.zeros((1, n))
        anchor[0, 0] = 1.0
        A = np.vstack([A, anchor])
        bx = np.append(bx, 0.0)
        by = np.append(by, 0.0)
        w = np.append(w, 1.0e6)

        sw = np.sqrt(w)
        Aw = A * sw[:, None]
        x, *_ = np.linalg.lstsq(Aw, bx * sw, rcond=None)
        y, *_ = np.linalg.lstsq(Aw, by * sw, rcond=None)

        # 残差（只看 SIFT 边）
        res = []
        for i, e in enumerate(self.edges):
            if e[6] != "SIFT":
                continue
            ia, ib = idx[e[1]], idx[e[2]]
            res.append((e[1], e[2], (x[ib] - x[ia]) - e[3], (y[ib] - y[ia]) - e[4]))
        rms = float(np.sqrt(np.mean([r[2] ** 2 + r[3] ** 2 for r in res]))) if res else float("nan")
        self.pos = {k: (float(x[i]), float(y[i])) for k, i in idx.items()}
        self.rms = rms
        self.residuals = res
        return self.pos

    # ---------- 全局光照场归一化 ----------
    def global_flat(self, sigma=FLAT_SIGMA):
        """空间光场归一化：让所有帧共享同一个光照场。

        先搞清楚问题是什么：实测缝线亮度跳变只有 0.2~0.4 灰阶（肉眼绝看不到台阶），
        但人眼能清楚看出“棋格” —— 那是对**梯度突变**敏感，不是灰度跳变。
        每帧自己的暗角+光场梯度方向不同，拼起来就在缝线处形成 V 形折転。

        做法：
          1) 每帧求自身低频背景 bg_k(x,y)（含暗角与光场梯度）；
          2) 把各帧 bg_k 在画布上简单平均得全局光场 R(x,y) ——
             关键：R 来自多帧平均，所以不会被单帧的块状亮度带偏，是平滑的；
          3) 每帧除以自己的 bg_k 再乘 R，即 gain_k = R/bg_k（逐像素）。
             归一化后所有帧的光照场都等于 R，拼出来光照全局连续，
             而且不动多帧图像（不做平均），所以不会出幽灵颗。
        """
        h, w = self.frames[self.keys[0]].shape[:2]
        xs = [self.pos[k][0] for k in self.keys]
        ys = [self.pos[k][1] for k in self.keys]
        x0, y0 = min(xs), min(ys)
        cw = int(math.ceil(max(xs) - x0 + w)) + 2
        ch = int(math.ceil(max(ys) - y0 + h)) + 2

        bgs = {}
        acc = np.zeros((ch, cw, 3), np.float64)
        wsum = np.zeros((ch, cw), np.float64)
        for k in self.keys:
            bgs[k] = cv2.GaussianBlur(self.frames[k].astype(np.float32), (0, 0), sigma)
            px, py = self._place(k, x0, y0, cw, ch, w, h)
            acc[py:py + h, px:px + w] += bgs[k]
            wsum[py:py + h, px:px + w] += 1.0

        rfield = acc / np.maximum(wsum, 1.0)[..., None]
        rfield = cv2.GaussianBlur(rfield, (0, 0), sigma * 0.5)
        ref = np.median(rfield.reshape(-1, 3), axis=0)

        for k in self.keys:
            px, py = self._place(k, x0, y0, cw, ch, w, h)
            rk = rfield[py:py + h, px:px + w]
            if rk.shape[:2] != (h, w):
                continue
            gain = np.clip(ref / np.maximum(rk, 8.0), 0.5, 2.0)
            self.frames[k] = np.clip(
                self.frames[k].astype(np.float32) * gain, 0, 255).astype(np.uint8)

        self.canvas_bounds = (x0, y0, cw, ch)
        self.flat_ref = ref
        return ref

    # ---------- 全局光度标定 ----------
    def _grid_quantile(self, bg, nx=24, ny=14, q=75):
        """把平滑背景降采样到 ny×nx 网格，每格取 q 分位（偏亮部分 = 真背景，
        避开沟槽/颗粒把均值拉低）。"""
        h, w = bg.shape[:2]
        xe = np.linspace(0, w, nx + 1).astype(int)
        ye = np.linspace(0, h, ny + 1).astype(int)
        out = np.zeros((ny, nx, 3), np.float32)
        for j in range(ny):
            for i in range(nx):
                blk = bg[ye[j]:ye[j + 1], xe[i]:xe[i + 1]]
                if blk.size == 0:
                    out[j, i] = 128.0
                    continue
                out[j, i] = np.percentile(blk.reshape(-1, 3), q, axis=0)
        cx = (xe[:-1] + xe[1:]) / 2.0
        cy = (ye[:-1] + ye[1:]) / 2.0
        return out, cx, cy

    @staticmethod
    def _poly_terms(x, y):
        """二次多项式基：1, x, y, x^2, xy, y^2（x,y 已归一化到 0~1）。"""
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)

    def photometric_calibrate(self, sigma=FLAT_SIGMA, nx=24, ny=14):
        """同时估计【每帧增益 a_k】与【全局光照场多项式 P(x,y)】。

        自适应：之前试过三种都不行 ——
          * 逐帧空间平场：颗粒密集区背景被压低 → 颗粒被提亮成幽灵；
          * 全局单常数增益：改不了梯度方向（实测增益全撞 0.8/1.35 边界）；
          * 多帧平均光场 R：重叠区才有效果，方块中心区 R 就等于该帧自己，没修。
        根源：光源固定，光照场是**全局平滑**的；但每帧只看到一个 1280×720 的局部，
        各帧局部曲率不同，拼在 x=389k 处就形成锯齿（实测 5~10 灰阶）。

        所以把它当标定问题解。对数域线性模型：
            log bg_k(p) = log a_k + c0 + c1·x + c2·y + c3·x² + c4·xy + c5·y²
        x,y 用画布归一化坐标。未知量只有 n帧 + 6 个，用所有帧的降采样网格一次性最小二乘，
        再加约束 sum(log a_k)=0 消掉 a 与 P 的尺度不定性。

        好处：P 由全图数据共同约束，能真正跨帧连续；而且只做乘性归一化，
        不平均多帧图像，所以不会产生幽灵颗。
        """
        h, w = self.frames[self.keys[0]].shape[:2]
        xs = [self.pos[k][0] for k in self.keys]
        ys = [self.pos[k][1] for k in self.keys]
        x0, y0 = min(xs), min(ys)
        cw = int(math.ceil(max(xs) - x0 + w)) + 2
        ch = int(math.ceil(max(ys) - y0 + h)) + 2

        n = len(self.keys)
        rows_k, rows_xy, rows_v = [], [], []
        for ki, k in enumerate(self.keys):
            px, py = self._place(k, x0, y0, cw, ch, w, h)
            bg = cv2.GaussianBlur(self.frames[k].astype(np.float32), (0, 0), sigma)
            grid, gx, gy = self._grid_quantile(bg, nx, ny)
            for j, yy in enumerate(gy):
                for i, xx in enumerate(gx):
                    rows_k.append(ki)
                    rows_xy.append(((px + xx) / cw, (py + yy) / ch))
                    rows_v.append(grid[j, i])
        rows_k = np.array(rows_k, np.int32)
        rows_xy = np.array(rows_xy, np.float64)
        vals = np.array(rows_v, np.float64)

        gains = np.ones((n, 3), np.float64)
        coeffs = np.zeros((3, 6), np.float64)
        basis = self._poly_terms(rows_xy[:, 0], rows_xy[:, 1])   # (N,6)

        for ch_i in range(3):
            yv = vals[:, ch_i]
            ok = yv > 1.0
            if ok.sum() < 40:
                continue
            onehot = np.zeros((int(ok.sum()), n))
            onehot[np.arange(int(ok.sum())), rows_k[ok]] = 1.0
            A = np.hstack([onehot, basis[ok]])
            b = np.log(yv[ok])

            c_row = np.zeros((1, n + 6))
            c_row[0, :n] = 1.0                     # sum(log a) = 0
            A = np.vstack([A, c_row])
            b = np.append(b, 0.0)
            wts = np.ones(len(b))
            wts[-1] = float(ok.sum()) * 0.5        # 约束权重
            sw = np.sqrt(wts)
            sol, *_ = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)
            gains[:, ch_i] = np.exp(sol[:n])
            coeffs[ch_i] = sol[n:]

        # 应用：逐像素乘 ref / (a_k · P(x,y))，ref 取全部帧 light 中位数的均值
        yy_g, xx_g = np.mgrid[0:h, 0:w]
        full_i = []
        for ki, k in enumerate(self.keys):
            px, py = self._place(k, x0, y0, cw, ch, w, h)
            gx = ((px + xx_g) / float(cw)).ravel()
            gy_ = ((py + yy_g) / float(ch)).ravel()
            basis_full = self._poly_terms(gx, gy_)
            logP = basis_full @ coeffs.T                      # (h*w, 3)
            light = (np.exp(logP) * gains[ki][None, :]).reshape(h, w, 3)
            full_i.append(np.median(light.reshape(-1, 3), axis=0))
        ref = np.mean(np.array(full_i), axis=0)

        for ki, k in enumerate(self.keys):
            px, py = self._place(k, x0, y0, cw, ch, w, h)
            gx = ((px + xx_g) / float(cw)).ravel()
            gy_ = ((py + yy_g) / float(ch)).ravel()
            basis_full = self._poly_terms(gx, gy_)
            logP = basis_full @ coeffs.T
            light = (np.exp(logP) * gains[ki][None, :]).reshape(h, w, 3)
            self.frames[k] = np.clip(
                self.frames[k].astype(np.float32) * (ref[None, None, :] / np.maximum(light, 1e-3)),
                0, 255).astype(np.uint8)

        self.canvas_bounds = (x0, y0, cw, ch)
        self.photo_gains = gains
        self.photo_coeffs = coeffs
        self.flat_ref = ref
        return ref

    # ---------- 增益补偿 ----------
    def _overlap_mean(self, ka, kb, dx, dy, ch):
        """两帧重叠区的单通道均值（重叠矩形先算在 a 的坐标系里）。"""
        a, b = self.frames[ka], self.frames[kb]
        h, w = a.shape[:2]
        ix, iy = int(round(dx)), int(round(dy))
        x0, x1 = max(0, ix), min(w, ix + w)
        y0, y1 = max(0, iy), min(h, iy + h)
        if x1 - x0 < 40 or y1 - y0 < 40:
            return None, None
        ra = a[y0:y1, x0:x1, ch]
        rb = b[y0 - iy:y1 - iy, x0 - ix:x1 - ix, ch]
        if ra.shape != rb.shape or ra.size == 0:
            return None, None
        return float(ra.mean()), float(rb.mean())

    def solve_gains(self):
        """逐帧增益，但**只在 Voronoi 真正显示的中心区取均値**。

        为什么不能拿整帧或整条重叠区求增益：重叠区落在帧边缘，含暗角和空间光场梯度，
        方程组会把增益推到 0.75/1.35 的 clamp 边界上（实测全撞边界）。
        而 Voronoi 硬缝只显示每帧中心那一块（宽≈step_x、高≈step_y），
        所以只要让各帧中心块的均値相等，拼出来就不会有棋格。

        增益仍然是逐帧一个常数 —— 不动颗粒对比度，也不会像空间平场那样
        把颗粒密集区提亮成“幽灵”。
        """
        h, w = self.frames[self.keys[0]].shape[:2]
        px_x, px_y = self.px_per_mm
        hx = max(40, int(round(px_x * self.pitch / 2.0)))
        hy = max(40, int(round(px_y * self.pitch / 2.0)))
        cx, cy = w // 2, h // 2

        means = []
        for k in self.keys:
            patch = self.frames[k][cy - hy:cy + hy, cx - hx:cx + hx]
            means.append(patch.reshape(-1, 3).mean(axis=0))
        means = np.array(means, np.float64)
        ref = np.median(means, axis=0)

        g = np.clip(ref / np.maximum(means, 8.0), 0.8, 1.25)
        self.gains = {k: g[i] for i, k in enumerate(self.keys)}
        self.gain_patch = (cx - hx, cy - hy, 2 * hx, 2 * hy)
        return self.gains

    def _apply_gains(self, img, key):
        g = getattr(self, "gains", {}).get(key) if getattr(self, "use_gains", True) else None
        if g is None:
            return img.astype(np.float32)
        return img.astype(np.float32) * np.asarray(g, np.float32)

    # ---------- 合成 ----------
    def compose(self, mode="voronoi", p=COMPOSE_P, hot_mask=True, use_gains=True):
        """两种融合方式：

        mode="voronoi"  每个像素只取「离帧中心最近」的那一帧。颗粒绝不被稀释，
                        代价是缝线上的亮度台阶（靠增益补偿压到 1~2 灰阶）。
        mode="weighted" 1/d^p 归一化加权平均。台阶变缓坡，但同一颗粒在帧中心锐利、
                        帧边缘发糊，平均后会出现半透明“幽灵颗”，默认不用。

        无论哪种模式，权重都随 d 衰减，相当于自动弃用帧边缘的暗角区。
        """
        h, w = self.frames[self.keys[0]].shape[:2]
        xs = [self.pos[k][0] for k in self.keys]
        ys = [self.pos[k][1] for k in self.keys]
        x0, y0 = min(xs), min(ys)
        cw = int(math.ceil(max(xs) - x0 + w)) + 2
        ch = int(math.ceil(max(ys) - y0 + h)) + 2

        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
        self.use_gains = use_gains
        self.blend_mode = mode

        if mode == "weighted":
            acc = np.zeros((ch, cw, 3), np.float64)
            wsum = np.zeros((ch, cw), np.float64)
            wt = (1.0 / (dist + 1.0)) ** p
            for k in self.keys:
                px, py = self._place(k, x0, y0, cw, ch, w, h)
                wgt = wt
                if hot_mask:
                    g = cv2.cvtColor(self.frames[k], cv2.COLOR_BGR2GRAY)
                    bad = (g > 248) | (g < 12)
                    if bad.any():
                        wgt = np.where(bad, wt * 0.15, wt)
                acc[py:py + h, px:px + w] += self._apply_gains(self.frames[k], k) * wgt[..., None]
                wsum[py:py + h, px:px + w] += wgt
            canvas = np.zeros((ch, cw, 3), np.uint8)
            nz = wsum > 0
            canvas[nz] = np.clip(acc[nz] / wsum[nz][:, None], 0, 255).astype(np.uint8)
        else:
            canvas = np.zeros((ch, cw, 3), np.float32)
            best = np.full((ch, cw), np.inf, np.float32)
            if mode == "soft":
                # 先求每像素的 dist 最小值，再用 exp(-(d-dmin)/tau) 加权。
                # tau 多大：0.26px 几何残差乘上板边陡梯度（~100 灰阶/px）能有 20+ 灰阶跳变，
                # 羽化带宽 tau≈8 能把它摊成缓坡；又因为带很窄、且两帧内容几乎一致，
                # 颗粒不会被挠稀（这是与全局加权融合的关键区别）。
                for k in self.keys:
                    px, py = self._place(k, x0, y0, cw, ch, w, h)
                    np.minimum(best[py:py + h, px:px + w], dist,
                               out=best[py:py + h, px:px + w])
                acc = np.zeros((ch, cw, 3), np.float64)
                wsum = np.zeros((ch, cw), np.float64)
                for k in self.keys:
                    px, py = self._place(k, x0, y0, cw, ch, w, h)
                    wgt = np.exp(-(dist - best[py:py + h, px:px + w]) / max(p, 0.5))
                    acc[py:py + h, px:px + w] += self._apply_gains(self.frames[k], k) * wgt[..., None]
                    wsum[py:py + h, px:px + w] += wgt
                nz = wsum > 0
                canvas[nz] = (acc[nz] / wsum[nz][:, None]).astype(np.float32)
            else:
                for k in self.keys:
                    px, py = self._place(k, x0, y0, cw, ch, w, h)
                    reg = best[py:py + h, px:px + w]
                    better = dist < reg
                    reg[better] = dist[better]
                    sub = canvas[py:py + h, px:px + w]
                    sub[better] = self._apply_gains(self.frames[k], k)[better]
            canvas = np.clip(canvas, 0, 255).astype(np.uint8)

        self.canvas_bounds = (x0, y0, cw, ch)
        self.blend_mode = mode
        return canvas

    def _place(self, k, x0, y0, cw, ch, w, h):
        px = int(round(self.pos[k][0] - x0))
        py = int(round(self.pos[k][1] - y0))
        return max(0, min(px, cw - w)), max(0, min(py, ch - h))

    # ---------- 报告 ----------
    def report(self, extra_lines=()):
        h, w = self.frames[self.keys[0]].shape[:2]
        px_x, px_y = self.px_per_mm
        step_x = px_x * self.pitch
        step_y = px_y * self.pitch
        fov_x_mm = w / px_x
        fov_y_mm = h / px_y
        lines = []
        lines.append("网格扫描拼接 v2（图优化全局对齐 + Voronoi 缝合成）")
        lines.append("帧数: {}  帧尺寸: {}x{}  网格: {} 行 x {} 列".format(
            len(self.keys), w, h, self.rows, self.cols))
        lines.append("标称步距: {:.2f} mm".format(self.pitch))
        lines.append("实测标定: {:.4f} px/mm (X)  {:.4f} px/mm (Y)".format(px_x, px_y))
        lines.append("拼接比例来源：X {}，Y {}".format(*self.scale_sources))
        lines.append("推算步距: {:.1f}px (X)  {:.1f}px (Y)".format(step_x, step_y))
        lines.append("重叠区: X {:.0f}px ({:.1f}%)  Y {:.0f}px ({:.1f}%)".format(
            w - step_x, (w - step_x) / w * 100.0, h - step_y, (h - step_y) / h * 100.0))
        lines.append("回归 FOV: {:.2f} x {:.2f} mm（按步距锚定）".format(fov_x_mm, fov_y_mm))
        _, _, cw, ch = self.canvas_bounds
        lines.append("画布: {}x{}".format(cw, ch))
        lines.append("全局对齐残差 RMS: {:.2f}px（仅 SIFT 边）".format(self.rms))
        lines.append("合成方式: Voronoi 最近帧中心硬缝，每个像素只取一次，接缝处目标需复核。")
        n_sift = sum(1 for e in self.edges if e[6] == "SIFT")
        lines.append("边统计: 共 {} 条，SIFT 成功 {} 条，退回机械先验 {} 条".format(
            len(self.edges), n_sift, len(self.edges) - n_sift))
        if extra_lines:
            lines.extend(extra_lines)
        lines.append("")
        lines.append("配准明细:")
        for kind, ka, kb, dx, dy, inl, src in self.edges:
            tag = "H" if kind == "h" else "V"
            lines.append("{} {}->{}: dx={:.1f} dy={:.1f} inl={} [{}]".format(
                tag, ka, kb, dx, dy, inl, src))
        lines.append("")
        lines.append("全局位置(px):")
        for k in self.keys:
            lines.append("  {}: x={:.2f} y={:.2f}".format(k, self.pos[k][0], self.pos[k][1]))
        return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="结果目录（含 grids/ 与 scan_session.json）")
    ap.add_argument("--pitch", type=float, default=None, help="标称步距 mm，默认读 session")
    ap.add_argument("--flat", action="store_true", help="多帧平均光场归一化（较弱）")
    ap.add_argument("--calib", action="store_true", help="全局光度标定：同时估每帧增益与光场二次多项式（推荐）")
    ap.add_argument("--p", type=str, default=str(COMPOSE_P),
                    help="weighted 模式的权重指数；可传逗号分隔多个值一次对比")
    ap.add_argument("--blend", default="voronoi",
                    choices=["voronoi", "soft", "weighted"],
                    help="voronoi=硬缝（默认）/ soft=缝线窄带羽化（跟 --p 当带宽，单位像素）/ weighted=全局 1/d^p 加权（会出幽灵颗，不推荐）")
    ap.add_argument("--no-gain", action="store_true", help="关闭帧间增益补偿")
    ap.add_argument("--no-hot-mask", action="store_true", help="关闭过曝/死黑降权")
    ap.add_argument("--out", default="panorama_v2.jpg")
    args = ap.parse_args()

    root = args.dir
    sess_path = os.path.join(root, "scan_session.json")
    try:
        with open(sess_path, encoding="utf-8") as f:
            sess = json.load(f)
    except (OSError, ValueError) as exc:
        print("读不了扫描记录 {}：{}".format(sess_path, exc))
        return 2
    pitch = args.pitch if args.pitch is not None else float(sess.get("pitch_mm", 3.0))
    rows, cols = int(sess["rows"]), int(sess["cols"])

    frames = {}
    for key, cell in sess["cells"].items():
        name = cell.get("orig") or "grid_r{:02d}_c{:02d}.jpg".format(cell["row"], cell["col"])
        path = os.path.join(root, "grids", name)
        img = imread_u(path)
        if img is None:
            print("读不了:", path)
            continue
        frames[(int(cell["row"]), int(cell["col"]))] = img
    print("载入帧数:", len(frames))

    if args.flat:
        # 逐帧空间平场（实测最有效的一步：消除暗角与帧间光场差异）
        ref0 = flat_ref(frames)
        frames = {k: flat_field(v, ref=ref0) for k, v in frames.items()}
        print("逐帧平场：参考 BGR =", np.round(ref0, 1))

    st = GridStitcher(frames, pitch, cols, rows)
    print("配准相邻边 ...")
    st.build_edges()
    print("全局最小二乘 ...")
    st.solve()
    if args.calib:
        ref = st.photometric_calibrate()
        print("全局光度标定：参考 BGR =", np.round(ref, 1))
        print("  帧增益范围 B{:.3f}~{:.3f} G{:.3f}~{:.3f} R{:.3f}~{:.3f}".format(
            st.photo_gains[:, 0].min(), st.photo_gains[:, 0].max(),
            st.photo_gains[:, 1].min(), st.photo_gains[:, 1].max(),
            st.photo_gains[:, 2].min(), st.photo_gains[:, 2].max()))
    print("求解帧间增益 ...")
    if not args.no_gain:
        st.solve_gains()
        g = np.array([st.gains[k] for k in st.keys], np.float32)
        print("  增益范围 B{:.3f}~{:.3f} G{:.3f}~{:.3f} R{:.3f}~{:.3f}".format(
            g[:, 0].min(), g[:, 0].max(), g[:, 1].min(), g[:, 1].max(),
            g[:, 2].min(), g[:, 2].max()))
    print("合成 ...")
    ps = [float(v) for v in str(args.p).split(",") if v.strip()]
    base, ext = os.path.splitext(args.out)
    outs = []
    for p in ps:
        canvas = st.compose(mode=args.blend, p=p, hot_mask=not args.no_hot_mask)
        name = args.out if len(ps) == 1 else "{}_p{:g}{}".format(base, p, ext)
        out_img = os.path.join(root, name)
        imwrite_u(out_img, canvas)
        outs.append((p, out_img, canvas))
        print("  p={:g} → {}".format(p, name))

    _, out_img, _ = outs[-1]
    rep = st.report(extra_lines=[
        "平场校正: {}".format("全局光度标定" if args.calib
                               else ("逐帧平场" if args.flat else "关")),
        "帧间增益补偿: {}".format("关" if args.no_gain else "开"),
        "融合方式: {}".format("硬 Voronoi（最近帧）" if args.blend == "voronoi"
                              else "1/d^p 加权 p={}".format(
                                  ",".join("{:g}".format(p) for p, _, _ in outs))),
    ])
    rep_path = os.path.join(root, "panorama_v2_report.txt")
    try:
        with open(rep_path, "w", encoding="utf-8") as f:
            f.write(rep)
    except OSError as exc:
        print("报告写失败 {}：{}".format(rep_path, exc))
    print(rep)
    print("已输出:", out_img)
    return 0


if __name__ == "__main__":
    sys.exit(main())
