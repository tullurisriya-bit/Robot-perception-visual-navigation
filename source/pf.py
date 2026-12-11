"""Monte Carlo localization (particle filter) on the maze wall grid.

state: N particles (x, y, theta) in the map frame (origin = exploration spawn).
motion model: commanded ticks + noise (forward length ~12%, curve learned online, turn ~3%).
measurement model: the camera's depth scan (floor boundary -> virtual laser) scored against a
likelihood field (distance to the nearest known wall), plus the Manhattan wall heading.
"""
import numpy as np
import cv2

CELL = 0.2
RES = 0.01                      # likelihood-field resolution (m)
TICK_M = 0.03
TICK_RAD = np.radians(3.4377)


def w90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


class WallField:
    """distance (m) from any point to the nearest known wall segment"""

    def __init__(self, passages, extent):
        (x0, x1), (y0, y1) = extent
        self.ox, self.oy = x0 - 0.5, y0 - 0.5
        self.w = int((x1 - x0 + 1.0) / RES) + 1
        self.h = int((y1 - y0 + 1.0) / RES) + 1
        self.update(passages)

    def update(self, passages):
        img = np.full((self.h, self.w), 255, np.uint8)
        unk = np.full((self.h, self.w), 255, np.uint8)
        known = set()
        for (ix, iy), open_ in passages.items():
            known.add((ix, iy))
            if not open_:
                self._seg(img, ix, iy)
        # edges never observed: walls of unknown status (weaker match)
        ixs = range(int(self.ox / CELL) - 1, int((self.ox + self.w * RES) / CELL) + 2)
        iys = range(int(self.oy / CELL) - 1, int((self.oy + self.h * RES) / CELL) + 2)
        for ix in ixs:
            for iy in iys:
                if (ix + iy) % 2 == 1 and (ix, iy) not in known:
                    self._seg(unk, ix, iy)
        d1 = cv2.distanceTransform(img, cv2.DIST_L2, 5) * RES
        d2 = cv2.distanceTransform(unk, cv2.DIST_L2, 5) * RES + 0.015
        self.d = np.minimum(d1, d2).astype(np.float32)

    def _seg(self, img, ix, iy):
        if ix % 2 == 1:     # vertical wall at x = ix*CELL
            a, b = (ix * CELL, (iy - 1) * CELL), (ix * CELL, (iy + 1) * CELL)
        else:               # horizontal wall at y = iy*CELL
            a, b = ((ix - 1) * CELL, iy * CELL), ((ix + 1) * CELL, iy * CELL)
        pa = (int(round((a[0] - self.ox) / RES)), int(round((a[1] - self.oy) / RES)))
        pb = (int(round((b[0] - self.ox) / RES)), int(round((b[1] - self.oy) / RES)))
        cv2.line(img, pa, pb, 0, 1)

    def lookup(self, X, Y):
        c = np.clip(((X - self.ox) / RES).astype(int), 0, self.w - 1)
        r = np.clip(((Y - self.oy) / RES).astype(int), 0, self.h - 1)
        out = self.d[r, c]
        outside = (X < self.ox) | (Y < self.oy) | (X > self.ox + self.w * RES) | (Y > self.oy + self.h * RES)
        return np.where(outside, 0.2, out)


class ParticleFilter:
    def __init__(self, passages, extent, n=500, seed=0):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.field = WallField(passages, extent)
        self.P = np.zeros((n, 3))
        self.w = np.full(n, 1.0 / n)
        self.fit = 0.0              # how well the best guess explains the scan (mean wall distance, m)
        self.bad = 0

    def init(self, pose, sxy=0.04, sth=np.radians(3)):
        self.P = np.array(pose)[None, :] + self.rng.normal(0, 1, (self.n, 3)) * [sxy, sxy, sth]
        self.w[:] = 1.0 / self.n

    def inject(self, poses, frac=0.3, sxy=0.08, sth=np.radians(4)):
        """replace the worst particles with guesses around the given poses"""
        k = int(self.n * frac)
        idx = np.argsort(self.w)[:k]
        src = np.array(poses)[self.rng.integers(len(poses), size=k)]
        self.P[idx] = src + self.rng.normal(0, 1, (k, 3)) * [sxy, sxy, sth]
        self.w[idx] = np.median(self.w)
        self.w /= self.w.sum()

    def move(self, action, n, curve=0.0, passages=None):
        """action: 'F', 'B', 'L', 'R'; n ticks; curve = learned heading drift per forward tick (rad)"""
        P, rng, N = self.P, self.rng, self.n
        if action in ("L", "R"):
            sgn = 1 if action == "L" else -1
            P[:, 2] += sgn * n * TICK_RAD * (1 + rng.normal(0, 0.03, N)) + rng.normal(0, np.radians(0.5), N)
            return
        sgn = 1 if action == "F" else -1
        d = sgn * n * TICK_M * (1 + rng.normal(0, 0.12, N))
        stuck = rng.random(N) < 0.05                       # sometimes a wall stops us part-way
        d[stuck] *= rng.random(stuck.sum())
        rot = (curve * n if action == "F" else 0.0) + rng.normal(0, np.radians(0.6) * np.sqrt(n), N)
        mid = P[:, 2] + rot / 2
        old = P[:, :2].copy()
        P[:, 0] += d * np.cos(mid) + rng.normal(0, 0.01, N)
        P[:, 1] += d * np.sin(mid) + rng.normal(0, 0.01, N)
        P[:, 2] += rot
        if passages is not None:                           # moving through a known wall is impossible
            r0 = np.round(old / (2 * CELL)).astype(int) * 2
            r1 = np.round(P[:, :2] / (2 * CELL)).astype(int) * 2
            ch = np.where(np.abs(r0 - r1).sum(1) == 2)[0]
            for i in ch:
                e = ((r0[i, 0] + r1[i, 0]) // 2, (r0[i, 1] + r1[i, 1]) // 2)
                if passages.get(e) is False:
                    self.w[i] *= 0.02

    def update(self, pts, heading=None, max_pts=40, max_range=1.5, sigma=0.03, temp=0.35):
        P = self.P
        logw = np.log(self.w + 1e-300)
        if len(pts):
            q = pts[(pts[:, 0] < max_range) & (pts[:, 0] > 0.05)]
            if len(q) > max_pts:
                q = q[np.linspace(0, len(q) - 1, max_pts).astype(int)]
            if len(q) >= 5:
                c, s = np.cos(P[:, 2])[:, None], np.sin(P[:, 2])[:, None]
                X = P[:, 0:1] + c * q[None, :, 0] - s * q[None, :, 1]
                Y = P[:, 1:2] + s * q[None, :, 0] + c * q[None, :, 1]
                d = self.field.lookup(X, Y)
                lik = np.log(0.8 * np.exp(-0.5 * (d / sigma) ** 2) + 0.2)
                logw += temp * lik.sum(1)
                best = np.argmax(lik.sum(1))
                self.fit = float(np.mean(np.minimum(d[best], 0.2)))
        if heading is not None:
            e = w90(P[:, 2] - heading)
            logw += -0.5 * (e / np.radians(3)) ** 2
        logw -= logw.max()
        w = np.exp(logw)
        self.w = w / w.sum()
        if 1.0 / np.sum(self.w ** 2) < self.n / 2:
            self.resample()

    def resample(self):
        N = self.n
        pos = (self.rng.random() + np.arange(N)) / N
        idx = np.searchsorted(np.cumsum(self.w), pos)
        idx = np.minimum(idx, N - 1)
        self.P = self.P[idx].copy()
        self.w = np.full(N, 1.0 / N)

    def estimate(self, radius=0.15):
        """mean of the particles around the best one (one cluster, not the average of two places)"""
        b = self.P[np.argmax(self.w)]
        near = np.hypot(self.P[:, 0] - b[0], self.P[:, 1] - b[1]) < radius
        w = self.w[near]; Q = self.P[near]
        x, y = np.average(Q[:, 0], weights=w), np.average(Q[:, 1], weights=w)
        th = np.arctan2(np.average(np.sin(Q[:, 2]), weights=w), np.average(np.cos(Q[:, 2]), weights=w))
        return np.array([x, y, th]), float(w.sum() / self.w.sum())

    def cluster(self, c, radius=0.15):
        """weighted mean pose and probability mass of the particles within radius of point c"""
        near = np.hypot(self.P[:, 0] - c[0], self.P[:, 1] - c[1]) < radius
        if not near.any():
            return None, 0.0
        w = self.w[near]; Q = self.P[near]
        x, y = np.average(Q[:, 0], weights=w), np.average(Q[:, 1], weights=w)
        th = np.arctan2(np.average(np.sin(Q[:, 2]), weights=w), np.average(np.cos(Q[:, 2]), weights=w))
        return np.array([x, y, th]), float(w.sum() / self.w.sum())

    def shift(self, dxy):
        self.P[:, :2] += dxy

    def spread(self):
        m = np.average(self.P[:, :2], axis=0, weights=self.w)
        return float(np.sqrt(np.average(((self.P[:, :2] - m) ** 2).sum(1), weights=self.w)))
