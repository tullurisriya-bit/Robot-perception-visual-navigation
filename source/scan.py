"""Virtual laser scan from one camera image: the floor is plain (white / light blue shading),
walls are textured. Per image column, the lowest non-floor pixel is where the wall meets the
floor; projected onto the ground plane (camera height and intrinsics known) it is a wall point."""
import numpy as np, cv2
FX, FY, CX, CY, CAM_H = 92.0, 92.0, 160.0, 120.0, 0.15
KZ, V_OFF = 19.44, 0.10      # calibrated: ground depth z = KZ / (v - CY + V_OFF)

def floor_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    b, g, r = [img[..., k].astype(int) for k in range(3)]
    white = (v > 200) & (s < 40)
    blue = (b > 150) & (b >= r + 15) & (s < 110) & (v > 150)          # the shading on the floor
    return white | blue

def scan(img, step=2, min_run=3):
    """returns ground points (N,2) robot frame (x fwd, y left) and the column of each"""
    m = floor_mask(img)
    H, W = m.shape
    pts, cols = [], []
    for u in range(0, W, step):
        col = m[:, u]
        v = H - 1
        if not col[v]: continue                     # wall right at the bottom: too close / unknown
        while v > CY + 2 and col[v - 1:v + 1].any():
            v -= 1
        # v is now the topmost floor pixel above an unbroken floor run; the boundary is just above
        if v <= CY + 3: continue                    # floor reaches the horizon: open, no wall
        z = KZ / (v - CY + V_OFF)
        pts.append((z, -(u - CX) * z / FX)); cols.append(u)
    return np.array(pts, float).reshape(-1, 2), np.array(cols)

def heading_mod90(pts, max_range=1.2):
    """robot yaw modulo 90 deg from the directions of straight wall runs (walls are on a grid).
    Uses nearby wall points only (far ones have centimetres of depth error per pixel)."""
    near = pts[:, 0] < max_range
    if near.sum() < 6: return None, 0.0
    p = pts[near]
    d = p[2:] - p[:-2]; ln = np.hypot(d[:, 0], d[:, 1])
    ok = (ln > 0.01) & (ln < 0.12)
    if ok.sum() < 4: return None, 0.0
    a = np.arctan2(d[ok, 1], d[ok, 0]); w = ln[ok]
    z = (w * np.exp(4j * a)).sum()
    return float(-np.angle(z) / 4), float(abs(z) / w.sum())

_CANDS = np.radians(np.arange(-45, 45, 0.25))

def heading_mod90_sharp(pts, max_range=1.5, bin_m=0.01):
    """yaw (mod 90) that makes the wall points line up on axis-aligned lines: for each candidate,
    rotate the points and score how sharply their x and y coordinates pile up."""
    p = pts[pts[:, 0] < max_range]
    if len(p) < 8: return None, 0.0
    best, scores = None, []
    for t in _CANDS:
        c, s = np.cos(t), np.sin(t)
        x = c * p[:, 0] - s * p[:, 1]; y = s * p[:, 0] + c * p[:, 1]
        hx = np.bincount(np.floor((x - x.min()) / bin_m).astype(int)); hy = np.bincount(np.floor((y - y.min()) / bin_m).astype(int))
        sc = (hx.astype(float) ** 2).sum() + (hy.astype(float) ** 2).sum()
        scores.append(sc)
    scores = np.array(scores); k = int(np.argmax(scores))
    conf = scores[k] / (np.median(scores) + 1e-9)
    return float(_CANDS[k]), float(conf)

from scipy.spatial import cKDTree

def scan_step(prev, cur, th_options, s_range=(-0.12, 0.3), s_step=0.004, tol=0.015, max_range=2.0):
    """Which turn (from th_options) and forward step s (along the chord) best maps the current
    scan onto the previous one. Returns (th, s, score) or None."""
    a = prev[prev[:, 0] < max_range]; b = cur[cur[:, 0] < max_range]
    if len(a) < 8 or len(b) < 8: return None
    tree = cKDTree(a); svals = np.arange(*s_range, s_step)
    best = None
    for th in th_options:
        c, s_ = np.cos(th), np.sin(th)
        rb = np.stack([c * b[:, 0] - s_ * b[:, 1], s_ * b[:, 0] + c * b[:, 1]], 1)
        u = np.array([np.cos(th / 2), np.sin(th / 2)])
        for sv in svals:
            d, _ = tree.query(rb + sv * u, distance_upper_bound=tol)
            sc = np.isfinite(d).sum()
            if best is None or sc > best[2]: best = (th, sv, sc)
    return best

def scan_step_s(prev, cur, th, s_range=(-0.12, 0.3), s_step=0.003, tol=0.01, max_range=2.0):
    """Step length along the chord for a known turn th. Returns (s, score, spread) where spread is
    the width of the s-range scoring >= 90% of the best (wide = ambiguous, e.g. a straight
    corridor with only side walls in view)."""
    a = prev[prev[:, 0] < max_range]; b = cur[cur[:, 0] < max_range]
    if len(a) < 8 or len(b) < 8: return None
    tree = cKDTree(a); svals = np.arange(*s_range, s_step)
    c, s_ = np.cos(th), np.sin(th)
    rb = np.stack([c * b[:, 0] - s_ * b[:, 1], s_ * b[:, 0] + c * b[:, 1]], 1)
    u = np.array([np.cos(th / 2), np.sin(th / 2)])
    sc = np.array([np.isfinite(tree.query(rb + sv * u, distance_upper_bound=tol)[0]).sum() for sv in svals])
    k = int(np.argmax(sc))
    good = svals[sc >= 0.9 * sc[k]]
    return float(svals[k]), int(sc[k]), float(good.max() - good.min())

def tangents(pts):
    """unit wall direction at each scan point (from its neighbours); nan where unknown"""
    t = np.full_like(pts, np.nan)
    if len(pts) < 3: return t
    d = pts[2:] - pts[:-2]; ln = np.hypot(d[:, 0], d[:, 1])
    ok = (ln > 0.005) & (ln < 0.1)
    t[1:-1][ok] = d[ok] / ln[ok, None]
    return t

def scan_step_s(prev, cur, th, s_range=(-0.12, 0.3), s_step=0.003, tol=0.01, max_range=2.0):
    """Step length along the chord for a known turn th, using only wall points that face the
    motion direction (side walls match at any shift and carry no information). Returns
    (s, score, spread); spread = width of the s-range scoring >= 90% of the best."""
    a = prev[prev[:, 0] < max_range]; b = cur[cur[:, 0] < max_range]
    if len(a) < 8 or len(b) < 8: return None
    c, s_ = np.cos(th), np.sin(th)
    rb = np.stack([c * b[:, 0] - s_ * b[:, 1], s_ * b[:, 0] + c * b[:, 1]], 1)
    u = np.array([np.cos(th / 2), np.sin(th / 2)])
    tb = tangents(b); tbr = np.stack([c * tb[:, 0] - s_ * tb[:, 1], s_ * tb[:, 0] + c * tb[:, 1]], 1)
    facing = np.abs(tbr @ u) < 0.5                     # wall runs across the motion direction
    if facing.sum() < 4: return None
    rb = rb[facing]
    tree = cKDTree(a); svals = np.arange(*s_range, s_step)
    sc = np.array([np.isfinite(tree.query(rb + sv * u, distance_upper_bound=tol)[0]).sum() for sv in svals])
    k = int(np.argmax(sc))
    good = svals[sc >= 0.9 * sc[k]]
    return float(svals[k]), int(sc[k]), float(good.max() - good.min())

_sift_w = cv2.SIFT_create(nfeatures=600)
_bf_w = cv2.BFMatcher(cv2.NORM_L2)

def wall_feats(img, step=2):
    """SIFT points on the walls with a ground position each: the wall at column u stands on the
    floor boundary found by the scan, so its texture shares that column's depth."""
    pts, cols = scan(img, step=step)
    depth = np.full(img.shape[1], np.nan)
    if len(pts):
        depth[cols] = pts[:, 0]
        good = ~np.isnan(depth)
        idx = np.arange(len(depth))
        near = np.interp(idx, idx[good], idx[good]).round().astype(int) if good.any() else idx
        depth = np.where(np.abs(near - idx) <= step, depth[near], np.nan)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kp, des = _sift_w.detectAndCompute(gray, None)
    if des is None: return np.zeros((0, 2)), None
    uv = np.float32([k.pt for k in kp])
    z = depth[np.clip(uv[:, 0].round().astype(int), 0, img.shape[1] - 1)]
    floor = floor_mask(img)[np.clip(uv[:, 1].round().astype(int), 0, img.shape[0] - 1), np.clip(uv[:, 0].round().astype(int), 0, img.shape[1] - 1)]
    ok = ~np.isnan(z) & ~floor & (z < 2.5)
    g = np.stack([z[ok], -(uv[ok, 0] - CX) * z[ok] / FX], 1)
    return g, des[ok]

def step_from_walls(fa, fb, th, tol=0.012):
    """1-D step along the chord from matched wall-texture points (ground positions known)."""
    ga, da = fa; gb, db = fb
    if da is None or db is None or len(da) < 3 or len(db) < 3: return None
    m = _bf_w.knnMatch(db, da, k=2)
    good = [x for x, y in (p for p in m if len(p) == 2) if x.distance < 0.75 * y.distance]
    if len(good) < 3: return None
    b = gb[[g.queryIdx for g in good]]; a = ga[[g.trainIdx for g in good]]
    c, s_ = np.cos(th), np.sin(th)
    r = a - np.stack([c * b[:, 0] - s_ * b[:, 1], s_ * b[:, 0] + c * b[:, 1]], 1)
    u = np.array([np.cos(th / 2), np.sin(th / 2)])
    along = r @ u; perp = r @ np.array([-u[1], u[0]])
    ok = np.abs(perp) < 3 * tol
    if ok.sum() < 3: return None
    cand = along[ok]
    best = max(cand, key=lambda v: (np.abs(cand - v) < tol).sum())
    inl = np.abs(cand - best) < tol
    if inl.sum() < 3: return None
    return float(np.median(cand[inl])), int(inl.sum())
