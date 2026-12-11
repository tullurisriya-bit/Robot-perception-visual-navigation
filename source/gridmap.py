"""Metric map of the maze from the exploration images only.

1. Per image: a virtual laser scan (floor/wall boundary projected on the ground plane) and the
   absolute heading modulo 90 deg (walls lie on a grid).
2. Per drive: chain consecutive images (turn from wall headings / scan matching, step length from
   floor points) -> poses with ~2-3% drift.
3. Loop closures: image pairs that show the same place (VLAD + RANSAC + spread + neighbour checks,
   from the topological agent) -> relative pose by scan matching.
4. Pose graph (scipy least squares): odometry + loop closures + absolute heading (mod 90).
5. Occupancy grid (0.2 m cells, origin = the first image of drive 0 = the spawn): wall votes from
   scan points, free votes by ray casting.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree

import floorvo as F
import scan as S

CELL = 0.2
KEEP_FRAC = float(__import__("os").environ.get("KEEP_FRAC", "0.7"))
STEP_SCALE = 1.0            # step-length calibration (scan alignment)
W90 = lambda a: (a + np.pi / 4) % (np.pi / 2) - np.pi / 4
WRAP = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def load_all_frames(data_dir: Path):
    """every image of every drive, in order: list of (drive, path)"""
    out = []
    drives = sorted((d for d in Path(data_dir).iterdir() if d.is_dir() and d.name.startswith("traj_")),
                    key=lambda d: int(d.name.split("_")[1]))
    for k, d in enumerate(drives):
        for r in json.loads((d / "data_info.json").read_text()):
            out.append((k, d / r["image"], r["action"][0] if len(r["action"]) == 1 else "MIXED"))
    return out


def compose(p, r):
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([p[0] + c * r[0] - s * r[1], p[1] + s * r[0] + c * r[1], p[2] + r[2]])


def relative(p, q):
    c, s = np.cos(p[2]), np.sin(p[2])
    dx, dy = q[0] - p[0], q[1] - p[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, WRAP(q[2] - p[2])])


def scan_match_2d(a, b, th_options, search=0.4, max_range=2.0, tol=0.015):
    """pose of scan b's robot in scan a's frame: (dx, dy, dth, score). Coarse-to-fine grid."""
    a = a[a[:, 0] < max_range]; b = b[b[:, 0] < max_range]
    if len(a) < 10 or len(b) < 10:
        return None
    tree = cKDTree(a)
    best = None
    for th in th_options:
        c, s = np.cos(th), np.sin(th)
        rb = np.stack([c * b[:, 0] - s * b[:, 1], s * b[:, 0] + c * b[:, 1]], 1)
        for step, half, center in ((0.04, search, (0, 0)), (0.01, 0.04, None)):
            if center is None:
                center = (best[0], best[1]) if best is not None and best[2] == th else (0, 0)
            grid = np.arange(-half, half + 1e-9, step)
            for dx in grid + center[0]:
                for dy in grid + center[1]:
                    d, _ = tree.query(rb + (dx, dy), distance_upper_bound=tol)
                    sc = int(np.isfinite(d).sum())
                    if best is None or sc > best[3]:
                        best = (dx, dy, th, sc)
    return best


def score_at(a, b, dx, dy, th, max_range=2.0, tol=0.015):
    a = a[a[:, 0] < max_range]; b = b[b[:, 0] < max_range]
    c, s = np.cos(th), np.sin(th)
    rb = np.stack([c * b[:, 0] - s * b[:, 1] + dx, s * b[:, 0] + c * b[:, 1] + dy], 1)
    return int(np.isfinite(cKDTree(a).query(rb, distance_upper_bound=tol)[0]).sum())


def build(data_dir: Path, topo, log=print, stage_cache: Path | None = None):
    import pickle
    if stage_cache is not None and Path(stage_cache).exists():
        frames, scans, heads, drive, odo, closures = pickle.loads(Path(stage_cache).read_bytes())
        n = len(frames)
        return solve(frames, scans, heads, drive, odo, closures, log)
    frames = load_all_frames(data_dir)
    n = len(frames)
    log(f"mapping: {n} images")
    scans, heads, drive = [], [], np.array([f[0] for f in frames])
    labels = [f[2] for f in frames]
    floor = []
    for k, (_, p, _l) in enumerate(frames):
        img = cv2.imread(str(p))
        pts, _ = S.scan(img)
        scans.append(pts)
        heads.append(S.heading_mod90_sharp(pts)[0])
        floor.append(S.wall_feats(img))
    # --- odometry per drive
    odo = [None] * n          # odo[i]: relative pose of i+1 in i (same drive)
    for i in range(n - 1):
        if drive[i] != drive[i + 1]:
            continue
        hi, hj = heads[i], heads[i + 1]
        dh = W90(hj - hi) if (hi is not None and hj is not None) else None
        opts = [dh] if (dh is not None and abs(dh) <= np.radians(20)) else list(np.radians(np.arange(-60, 61, 2)))
        r = S.scan_step(scans[i], scans[i + 1], opts)
        if r is not None and (r[2] >= 8 or len(opts) == 1):
            dth, s_scan = r[0], r[1]
        else:
            dth, s_scan = (dh if (dh is not None and abs(dh) <= np.radians(20)) else 0.0), None
        # step length: wall texture with depth from the scan (best), else scan alignment using walls
        # that face the motion, else the typical step for the record's action
        rw = S.step_from_walls(floor[i], floor[i + 1], dth)
        r2 = S.scan_step_s(scans[i], scans[i + 1], dth)
        if rw is not None and rw[1] >= 5:
            s_fl, s = 1.0, rw[0]
        elif r2 is not None and r2[1] >= 5 and r2[2] <= 0.03:
            s_fl, s = 1.0, r2[0]
        elif rw is not None:
            s_fl, s = 0.5, rw[0]
        else:
            s_fl = None
            if labels[i] == "FORWARD" and abs(dth) < np.radians(3):
                s = 0.150
            elif labels[i] == "BACKWARD" and abs(dth) < np.radians(3):
                s = -0.150
            else:
                s = 0.0
        score = r[2] if r is not None else 0
        odo[i] = np.array([s * np.cos(dth / 2), s * np.sin(dth / 2), dth, score, s_fl if s_fl is not None else 0.0])
    del floor
    # --- loop closures from the topological agent's verified shortcuts
    index = {str(f[1]): k for k, f in enumerate(frames)}
    pairs = set()
    for u, v, e in topo.graph.edges(data=True):
        if e.get("shortcut") and u < v:
            a, b = index.get(str(topo.frames[u].path)), index.get(str(topo.frames[v].path))
            if a is not None and b is not None:
                pairs.add((a, b))
    closures = []
    for a, b in sorted(pairs):
        ha, hb = heads[a], heads[b]
        if ha is None or hb is None:
            continue
        base = W90(hb - ha)
        r = scan_match_2d(scans[a], scans[b], [base + k * np.pi / 2 for k in range(4)], search=0.28)
        if r is None or r[3] < 25:
            continue
        # well-posed: shifting 6 cm along either axis must lose clearly (not a corridor slide)
        worst = 0
        for dx, dy in ((0.06, 0), (-0.06, 0), (0, 0.06), (0, -0.06)):
            worst = max(worst, score_at(scans[a], scans[b], r[0] + dx, r[1] + dy, r[2]))
        if worst > 0.75 * r[3]:
            continue
        closures.append((a, b, np.array([r[0], r[1], WRAP(r[2])]), r[3]))
    log(f"mapping: {len(closures)}/{len(pairs)} loop closures")
    if stage_cache is not None:
        Path(stage_cache).write_bytes(pickle.dumps((frames, scans, heads, drive, odo, closures)))
    return solve(frames, scans, heads, drive, odo, closures, log)


def solve(frames, scans, heads, drive, odo, closures, log, raw=False):
    n = len(drive)
    odo = fix_large_turns(frames, heads, list(odo), log)
    odo = sanitize_odometry(odo, log)
    all_closures = list(closures)                      # rotations are reliable even when sliding
    closures = drop_sliding_closures(closures, scans, heads, log)
    # --- chain each drive (drive-local frames)
    X = np.zeros((n, 3))
    starts = [i for i in range(n) if i == 0 or drive[i] != drive[i - 1]]
    for st in starts:
        h0 = heads[st]
        X[st] = (0.0, 0.0, W90(h0) if h0 is not None else 0.0)
        i = st
        while i + 1 < n and drive[i + 1] == drive[st]:
            X[i + 1] = compose(X[i], odo[i][:3])
            hj = heads[i + 1]
            if hj is not None and abs(W90(X[i + 1, 2] - hj)) < np.radians(8):
                X[i + 1, 2] -= W90(X[i + 1, 2] - hj)
            i += 1
    # --- place each drive relative to drive 0 using a closure (initial guess)
    placed = {0}
    nd = drive.max() + 1
    while len(placed) < nd:
        progress = False
        for a, b, rel, sc in sorted(closures, key=lambda c: -c[3]):
            da, db = drive[a], drive[b]
            for (p, q, r_pq, dq) in ((a, b, rel, db), (b, a, None, da)):
                if drive[p] in placed and dq not in placed:
                    if r_pq is None:     # invert rel: pose of a in b
                        c, s = np.cos(rel[2]), np.sin(rel[2])
                        r_pq = np.array([-(c * rel[0] + s * rel[1]), -(-s * rel[0] + c * rel[1]), -rel[2]])
                    target = compose(X[p], r_pq)         # where q should be
                    T = relative(X[q], target)          # transform for drive dq (applied on the left)
                    idx = np.where(drive == dq)[0]
                    c, s = np.cos(target[2] - X[q, 2]), np.sin(target[2] - X[q, 2])
                    rot = np.array([[c, -s], [s, c]])
                    X[idx, :2] = (X[idx, :2] - X[q, :2]) @ rot.T + target[:2]
                    X[idx, 2] += target[2] - X[q, 2]
                    placed.add(dq)
                    progress = True
                    break
        if not progress:
            log("mapping: a drive could not be connected to drive 0")
            break
    X_init = X.copy()
    X = solve_headings_vote(X, odo, closures, heads, drive, log)
    X[:, 2] += X_init[0, 2] - X[0, 2]
    closures = consensus_closures(X, odo, closures, drive, log)
    X = solve_headings_vote(X, odo, closures, heads, drive, log)
    X[:, 2] += X_init[0, 2] - X[0, 2]
    X = solve_positions(X, odo, closures, lambda *a: None)          # initial guess
    X = gtsam_solve(X, odo, closures, log)
    # keep the loop closures that the robust solution agrees with (for the grid refinement below)
    kept = []
    for a, b, r, sc in closures:
        c_, s_ = np.cos(X[a, 2]), np.sin(X[a, 2])
        pred = X[b, :2] - X[a, :2]
        if np.hypot(*(pred - (c_ * r[0] - s_ * r[1], s_ * r[0] + c_ * r[1]))) < 0.1:
            kept.append((a, b, r, sc))
    log(f"mapping: {len(kept)}/{len(closures)} loop closures agree with the robust solution")
    closures = kept
    # grid refinement: walls lie on lines every 0.4 m; snap each image, use the snapped positions
    # as soft anchors, re-solve, repeat (good snaps pull their neighbours into range)
    import plan as PL
    for _ in range(8):
        Xs = PL.grid_snap(X, scans, search=0.08)
        moved = np.hypot(*(Xs[:, :2] - X[:, :2]).T)
        ok = np.where(moved > 0)[0]
        pw = np.full(len(ok), 1.0 / 0.03)
        X = solve_positions(X, odo, closures, lambda *a: None, priors=(ok, Xs[ok, :2], pw))
    log("mapping: snapped to the wall grid")
    walls, free = occupancy(X, scans)
    return dict(poses=X, init=X_init, drive=drive, scans=scans, heads=heads, walls=walls, free=free,
                paths=[str(f[1]) for f in frames], odo=odo, closures=closures)


def optimize(X0, odo, closures, heads, drive, log):
    n = len(X0)
    edges = [(i, i + 1, odo[i], 0.01, np.radians(1.0)) for i in range(n - 1) if odo[i] is not None]
    edges += [(a, b, r, 0.02, np.radians(1.5)) for a, b, r, _ in closures]
    habs = [(i, h) for i, h in enumerate(heads) if h is not None]
    m = 3 * len(edges) + len(habs) + 3
    J = lil_matrix((m, 3 * n), dtype=int)
    row = 0
    for a, b, *_ in edges:
        for k in range(3):
            J[row + k, 3 * a:3 * a + 3] = 1
            J[row + k, 3 * b:3 * b + 3] = 1
        row += 3
    for i, _ in habs:
        J[row, 3 * i + 2] = 1
        row += 1
    J[row:row + 3, 0:3] = 1

    ea = np.array([e[0] for e in edges]); eb = np.array([e[1] for e in edges])
    er = np.array([e[2] for e in edges]); st = np.array([e[3] for e in edges]); sr = np.array([e[4] for e in edges])
    hi = np.array([h[0] for h in habs]); hv = np.array([h[1] for h in habs])
    x0 = X0[0].copy()

    def res(z):
        P = z.reshape(-1, 3)
        pa, pb = P[ea], P[eb]
        c, s = np.cos(pa[:, 2]), np.sin(pa[:, 2])
        dx, dy = pb[:, 0] - pa[:, 0], pb[:, 1] - pa[:, 1]
        rx = (c * dx + s * dy - er[:, 0]) / st
        ry = (-s * dx + c * dy - er[:, 1]) / st
        rt = WRAP(pb[:, 2] - pa[:, 2] - er[:, 2]) / sr
        out = np.empty(m)
        out[0:3 * len(edges):3], out[1:3 * len(edges):3], out[2:3 * len(edges):3] = rx, ry, rt
        out[3 * len(edges):3 * len(edges) + len(habs)] = W90(P[hi, 2] - hv) / np.radians(1.0)
        out[-3:] = (P[0] - x0) * 100
        return out

    r = least_squares(res, X0.ravel(), jac_sparsity=J, loss="cauchy", f_scale=3.0, max_nfev=60, x_scale="jac")
    log(f"mapping: pose graph cost {r.cost:.0f}")
    return r.x.reshape(-1, 3)


def world_points(X, scans, max_range=1.5, push=0.04):
    pts, origins = [], []
    for p, sc in zip(X, scans):
        if len(sc) == 0:
            continue
        q = sc[sc[:, 0] < max_range]
        if len(q) == 0:
            continue
        rng = np.hypot(q[:, 0], q[:, 1])[:, None]
        q = q + push * q / rng                         # nudge into the wall before rounding to a cell
        c, s = np.cos(p[2]), np.sin(p[2])
        pts.append(np.stack([p[0] + c * q[:, 0] - s * q[:, 1], p[1] + s * q[:, 0] + c * q[:, 1]], 1))
        origins.append(np.repeat(p[None, :2], len(q), 0))
    return np.vstack(pts), np.vstack(origins)


def occupancy(X, scans):
    pts, org = world_points(X, scans)
    wall, free = {}, {}
    for (x, y) in np.round(pts / CELL).astype(int):
        wall[(x, y)] = wall.get((x, y), 0) + 1
    # free space: along each ray, stop short of the wall
    for (ox, oy), (px, py) in zip(org[::2], pts[::2]):
        d = np.hypot(px - ox, py - oy)
        for t in np.arange(0.0, max(0.0, d - 0.14), 0.05):
            c = (int(round((ox + (px - ox) * t / d) / CELL)), int(round((oy + (py - oy) * t / d) / CELL)))
            free[c] = free.get(c, 0) + 1
    for (x, y) in np.round(X[:, :2] / CELL).astype(int):
        free[(x, y)] = free.get((x, y), 0) + 5
    return wall, free


def solve_headings(X, odo, closures, heads, drive, log):
    """Each heading is known modulo 90 deg (wall directions); choose the quarter turns by growing a
    maximum spanning tree over the most reliable links (odometry with a good scan score and a small
    turn, loop closures with a high score) outward from image 0."""
    import heapq
    n = len(X)
    adj = [[] for _ in range(n)]
    for i in range(n - 1):
        o = odo[i]
        if o is None:
            continue
        rel = 1.0 + min(o[3], 60) / 60.0 - (0.8 if abs(o[2]) > np.radians(12) else 0.0)
        adj[i].append((rel, i + 1, o[2])); adj[i + 1].append((rel, i, -o[2]))
    for a, b, r, sc in closures:
        rel = 0.5 + min(sc, 120) / 120.0
        adj[a].append((rel, b, r[2])); adj[b].append((rel, a, -r[2]))
    th = np.full(n, np.nan); th[0] = X[0, 2]
    heap = [(-w, 0, j, d) for w, j, d in adj[0]]; heapq.heapify(heap)
    while heap:
        _, i, j, d = heapq.heappop(heap)
        if not np.isnan(th[j]):
            continue
        pred = th[i] + d
        th[j] = pred - W90(pred - heads[j]) if heads[j] is not None else pred
        for w, k, dk in adj[j]:
            if np.isnan(th[k]):
                heapq.heappush(heap, (-w, j, k, dk))
    miss = np.isnan(th)
    if miss.any():
        log(f"mapping: {miss.sum()} images not connected")
        th[miss] = X[miss, 2]
    X = X.copy(); X[:, 2] = th
    return X


def solve_positions(X, odo, closures, log, iters=6, priors=None):
    """Headings fixed: p_j - p_i = R(th_i) t_ij is linear in the positions. Weighted least squares,
    re-weighting links that disagree (Cauchy)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    n = len(X)
    E = []
    for i in range(n - 1):
        o = odo[i]
        if o is not None:
            E.append((i, i + 1, o[:2], 0.006 if o[4] >= 1 else (0.02 if o[4] > 0 else (0.25 if o[4] < 0 else 0.05))))
    for a, b, r, sc in closures:
        E.append((a, b, r[:2], 0.03))
    ia = np.array([e[0] for e in E]); ib = np.array([e[1] for e in E])
    t = np.array([e[2] for e in E]); sig = np.array([e[3] for e in E])
    c, s = np.cos(X[ia, 2]), np.sin(X[ia, 2])
    d = np.stack([c * t[:, 0] - s * t[:, 1], s * t[:, 0] + c * t[:, 1]], 1)    # world displacement
    w = 1.0 / sig
    P = X[:, :2].copy()
    for _ in range(iters):
        m = len(E)
        if priors is not None:
            pi, pxy, pw = priors
        else:
            pi, pxy, pw = np.zeros(0, int), np.zeros((0, 2)), np.zeros(0)
        npr = len(pi)
        rows = np.r_[np.arange(m), np.arange(m), m, m + 1 + np.arange(npr)]
        cols = np.r_[ib, ia, 0, pi]
        vals = np.r_[w, -w, 1000.0, pw]
        A = coo_matrix((vals, (rows, cols)), shape=(m + 1 + npr, n)).tocsr()
        for k in range(2):
            rhs = np.r_[w * d[:, k], 1000.0 * X[0, k], pw * pxy[:, k]]
            P[:, k] = lsqr(A, rhs, x0=P[:, k], atol=1e-10, btol=1e-10, iter_lim=20000)[0]
        r = np.hypot(*(P[ib] - P[ia] - d).T)
        w = (1.0 / sig) / np.sqrt(1.0 + (r / 0.1) ** 2)
        if _ >= 1:
            w[r > 0.25] = 0.0                       # links that cannot be reconciled: drop them
    log(f"mapping: positions solved, {int((r > 0.2).sum())} links disagree by > 0.2 m")
    X = X.copy(); X[:, :2] = P
    return X


def solve_headings_vote(X, odo, closures, heads, drive, log, strong_deg=25.0):
    """Quarter-turn labels by segments: images joined by small, well-supported turns form a segment
    whose internal headings are fixed (chained + snapped to the wall heading). Each link between two
    segments votes for their relative quarter turn; a maximum spanning tree over the vote totals
    (most votes first) fixes every segment's quarter turn relative to image 0."""
    import heapq
    from collections import defaultdict
    n = len(X)
    seg = np.full(n, -1); th = np.zeros(n)
    links = []                                    # (i, j, d, weight) weak links + closures
    k = 0
    for i in range(n):
        if seg[i] >= 0:
            continue
        seg[i] = k; th[i] = heads[i] if heads[i] is not None else 0.0
        j = i
        recent = []                               # recent disagreements with the wall heading
        while j + 1 < n and odo[j] is not None and abs(odo[j][2]) <= np.radians(strong_deg) and seg[j + 1] < 0:
            pred = th[j] + odo[j][2]
            hj = heads[j + 1]
            th[j + 1] = pred
            if hj is not None:
                diff = W90(pred - hj)
                recent = (recent + [diff])[-3:]
                consistent = len(recent) == 3 and np.ptp(recent) < np.radians(2) and abs(diff) < np.radians(30)
                if abs(diff) < np.radians(6) or consistent:
                    th[j + 1] = pred - diff         # one odd wall reading is ignored; a steady one is followed
            seg[j + 1] = k
            j += 1
        if j + 1 < n and odo[j] is not None:
            links.append((j, j + 1, odo[j][2], 1.0))
        k += 1
    for a, b, r, sc in closures:
        links.append((a, b, r[2], min(sc, 120) / 60.0))
    votes = defaultdict(float)                    # (segA, segB, q) -> weight; q: B = A + q*90
    for i, j, d, w in links:
        A, B = seg[i], seg[j]
        if A == B:
            continue
        q = int(np.round(WRAP(th[i] + d - th[j]) / (np.pi / 2))) % 4      # rotate B by q*90 to agree
        if A > B:
            A, B, q = B, A, (-q) % 4
        votes[(A, B, q)] += w
    pair = defaultdict(dict)
    for (A, B, q), w in votes.items():
        pair[(A, B)][q] = w
    adj = defaultdict(list)
    for (A, B), qs in pair.items():
        q = max(qs, key=qs.get); margin = qs[q] - sum(v for qq, v in qs.items() if qq != q)
        if margin <= 0:
            continue
        adj[A].append((margin, B, q)); adj[B].append((margin, A, (-q) % 4))
    rot = {seg[0]: 0}
    heap = [(-m, seg[0], B, q) for m, B, q in adj[seg[0]]]; heapq.heapify(heap)
    while heap:
        _, A, B, q = heapq.heappop(heap)
        if B in rot:
            continue
        rot[B] = (rot[A] + q) % 4
        for m, C, qc in adj[B]:
            if C not in rot:
                heapq.heappush(heap, (-m, B, C, qc))
    nseg = k
    unplaced = [s for s in range(nseg) if s not in rot]
    if unplaced:
        log(f"mapping: {len(unplaced)}/{nseg} segments without a heading vote")
    X = X.copy()
    for i in range(n):
        X[i, 2] = th[i] + rot.get(seg[i], 0) * np.pi / 2
    # keep image 0's heading as anchored
    X[:, 2] += X_init0 if False else 0.0
    log(f"mapping: {nseg} segments")
    return X


def prune_closures(X, odo, closures, log, rounds=20, keep_resid=0.08):
    """Solve positions (plain least squares, headings fixed), drop the worst-fitting 5% of loop
    closures, repeat until every closure agrees within keep_resid metres."""
    cl = list(closures)
    for _ in range(rounds):
        Y = solve_positions(X, odo, cl, lambda *a: None, iters=1)
        res = []
        for a, b, r, sc in cl:
            c, s_ = np.cos(Y[a, 2]), np.sin(Y[a, 2])
            pred = Y[b, :2] - Y[a, :2]
            meas = np.array([c * r[0] - s_ * r[1], s_ * r[0] + c * r[1]])
            res.append(np.hypot(*(pred - meas)))
        res = np.array(res)
        if len(res) == 0 or res.max() <= keep_resid:
            break
        drop = max(1, int(0.05 * len(cl)))
        order = np.argsort(-res)[:drop]
        order = [k for k in order if res[k] > keep_resid]
        cl = [c for k, c in enumerate(cl) if k not in set(order)]
    log(f"mapping: kept {len(cl)}/{len(closures)} loop closures after consistency pruning")
    return cl


def consensus_closures(X, odo, closures, drive, log, tol=0.5):
    """Headings fixed (global). Integrate each drive's odometry from its own origin; every loop
    closure then implies an offset between the two drives' origins (zero for closures inside one
    drive). True closures agree on that offset up to drift; a cluster of look-alike-corridor
    matches implies a different one. Keep, per drive pair, the largest agreeing set."""
    n = len(X)
    p = np.zeros((n, 2))
    for i in range(n - 1):
        if drive[i + 1] != drive[i]:
            continue
        t = odo[i][:2] if odo[i] is not None else np.zeros(2)
        c, s_ = np.cos(X[i, 2]), np.sin(X[i, 2])
        p[i + 1] = p[i] + (c * t[0] - s_ * t[1], s_ * t[0] + c * t[1])
    offs = []
    for a, b, r, sc in closures:
        c, s_ = np.cos(X[a, 2]), np.sin(X[a, 2])
        offs.append(p[a] + (c * r[0] - s_ * r[1], s_ * r[0] + c * r[1]) - p[b])   # origin_b - origin_a
    offs = np.array(offs)
    keep = np.zeros(len(closures), bool)
    groups = {}
    for k, (a, b, r, sc) in enumerate(closures):
        groups.setdefault((drive[a], drive[b]), []).append(k)
    for (A, B), ks in groups.items():
        ks = np.array(ks); o = offs[ks]
        if A == B:
            # inside one drive the offset must be ~0, allowing for drift along the way between them
            span = np.array([abs(closures[k][1] - closures[k][0]) for k in ks])
            keep[ks] = np.hypot(o[:, 0], o[:, 1]) < 0.3 + 0.004 * span
            continue
        best = None
        for c0 in o:
            inl = np.hypot(*(o - c0).T) < tol
            if best is None or inl.sum() > best.sum():
                best = inl
        keep[ks[best]] = True
    log(f"mapping: {keep.sum()}/{len(closures)} loop closures agree with the drive-to-drive consensus")
    return [c for c, k in zip(closures, keep) if k]


def track_drives(X, odo, scans, drive, log, search=0.06):
    """Replay every drive like the live robot does: chain each measured step, then snap the
    position to the wall grid (walls lie on lines every 0.4 m) using nearby walls only. Each drive
    starts where the global solution put its first image."""
    import plan as PL
    Y = X.copy()
    n = len(X)
    for i in range(n - 1):
        if drive[i + 1] != drive[i]:
            continue                                        # next drive starts from X (global)
        t = odo[i][:2] if odo[i] is not None else np.zeros(2)
        c, s_ = np.cos(Y[i, 2]), np.sin(Y[i, 2])
        Y[i + 1, :2] = Y[i, :2] + (c * t[0] - s_ * t[1], s_ * t[0] + c * t[1])
        Y[i + 1, :2] = PL.grid_snap(Y[i + 1][None, :], [scans[i + 1]], search=search, min_pts=6, max_range=1.0)[0, :2]
    log("mapping: drives re-tracked against the wall grid")
    return Y


def fix_large_turns(frames, heads, odo, log, limit_deg=20.0):
    """Steps with a large turn are ambiguous by a quarter turn when read from wall directions
    (a 46 deg bump looks like -44 deg). Measure the rotation from the image homography (reliable for
    turning on the spot) and take the wall-direction value nearest to it."""
    fixed = 0
    for i, o in enumerate(odo):
        if o is None or abs(o[2]) <= np.radians(limit_deg):
            continue
        a = F.all_feats(cv2.imread(str(frames[i][1]))); b = F.all_feats(cv2.imread(str(frames[i + 1][1])))
        rot = F.turn_homography(a, b)
        hi, hj = heads[i], heads[i + 1]
        if hi is None or hj is None:
            continue
        base = W90(hj - hi)
        opts = [base + k * np.pi / 2 for k in (-1, 0, 1)]
        if rot is None or abs(rot) > np.radians(80):
            # no overlap: the robot was most likely still turning the way it turned just before
            prev = odo[i - 1][2] if i > 0 and odo[i - 1] is not None else 0.0
            if abs(prev) < np.radians(8) or abs(base) < np.radians(30):
                continue
            rot = np.sign(prev) * np.radians(45)
        best = min(opts, key=lambda t: abs(t - rot))
        if abs(best - rot) < np.radians(25) and abs(best - o[2]) > np.radians(5):
            s = np.hypot(o[0], o[1]) * np.sign(o[0] if abs(o[0]) > 1e-9 else 1.0)
            odo[i] = np.array([s * np.cos(best / 2), s * np.sin(best / 2), best, o[3], o[4]])
            fixed += 1
    log(f"mapping: {fixed} large turns corrected with the homography")
    return odo


def drop_sliding_closures(closures, scans, heads, log, shift=0.08, keep_frac=KEEP_FRAC):
    """A loop closure measured in a corridor can slide along it and still fit the side walls.
    Shift the match by +-8 cm along both wall directions: if any shift keeps >= 70% of the score,
    the offset is not pinned down: drop the closure."""
    out = []
    for a, b, r, sc in closures:
        h = heads[a] if heads[a] is not None else 0.0
        axes = [np.array([np.cos(-h), np.sin(-h)]), np.array([-np.sin(-h), np.cos(-h)])]
        worst = 0
        for ax in axes:
            for sg in (-1, 1):
                d = sg * shift * ax
                worst = max(worst, score_at(scans[a], scans[b], r[0] + d[0], r[1] + d[1], r[2]))
        if worst < keep_frac * sc:
            out.append((a, b, r, sc))
    log(f"mapping: {len(out)}/{len(closures)} loop closures are pinned down (not sliding)")
    return out


MAX_STEP_M = 0.22                # 5 ticks move at most 0.15 m: anything much larger is a bad measurement
MAX_TURN_RAD = np.radians(60)


def sanitize_odometry(odo, log):
    """Impossible steps (longer than a 5-tick move can be, or huge turns) are bad measurements:
    keep the turn if plausible but mark the step as unknown (weak factor in the pose graph)."""
    out = list(odo); bad = 0
    for i, o in enumerate(out):
        if o is None:
            continue
        s = float(np.hypot(o[0], o[1]))
        if s > MAX_STEP_M or abs(o[2]) > MAX_TURN_RAD:
            th = o[2] if abs(o[2]) <= MAX_TURN_RAD else 0.0
            out[i] = np.array([0.0, 0.0, th, o[3], -1.0])          # -1 = unknown step
            bad += 1
    log(f"mapping: {bad} impossible steps marked as unknown")
    return out


def gtsam_solve(X0, odo, closures, log, iters=100, priors=None):
    """Standard pose-graph optimisation (GTSAM, Levenberg-Marquardt).
    Odometry: between-factors weighted by how the step was measured.
    Loop closures: between-factors with a robust Cauchy kernel (wrong ones lose their pull).
    Headings: a soft prior on each image's heading (from the wall directions)."""
    import gtsam
    g = gtsam.NonlinearFactorGraph(); v = gtsam.Values()
    n = len(X0)
    for i in range(n):
        v.insert(i, gtsam.Pose2(*X0[i]))
    g.add(gtsam.PriorFactorPose2(0, gtsam.Pose2(*X0[0]), gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-3, 1e-3, 1e-3]))))
    good = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.01, 0.01, np.radians(1.0)]))
    weak = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.05, 0.05, np.radians(2.0)]))
    unknown = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.25, 0.25, np.radians(10.0)]))
    for i, o in enumerate(odo):
        if o is None or i + 1 >= n:
            continue
        nm = good if o[4] >= 1 else (unknown if o[4] < 0 else weak)
        g.add(gtsam.BetweenFactorPose2(i, i + 1, gtsam.Pose2(float(o[0]), float(o[1]), float(o[2])), nm))
    robust = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Cauchy.Create(1.0),
                                            gtsam.noiseModel.Diagonal.Sigmas(np.array([0.03, 0.03, np.radians(2.0)])))
    for a, b, r, sc in closures:
        g.add(gtsam.BetweenFactorPose2(int(a), int(b), gtsam.Pose2(float(r[0]), float(r[1]), float(r[2])), robust))
    head = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e3, 1e3, np.radians(1.5)]))
    for i in range(1, n):
        g.add(gtsam.PriorFactorPose2(i, gtsam.Pose2(*X0[i]), head))
    if priors is not None:
        pr = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Cauchy.Create(1.0),
                                            gtsam.noiseModel.Diagonal.Sigmas(np.array([0.03, 0.03, 1e3])))
        for i, xy in zip(*priors):
            g.add(gtsam.PriorFactorPose2(int(i), gtsam.Pose2(float(xy[0]), float(xy[1]), float(X0[i, 2])), pr))
    params = gtsam.LevenbergMarquardtParams(); params.setMaxIterations(iters)
    res = gtsam.LevenbergMarquardtOptimizer(g, v, params).optimize()
    X = np.array([[res.atPose2(i).x(), res.atPose2(i).y(), res.atPose2(i).theta()] for i in range(n)])
    log(f"mapping: GTSAM pose graph: error {g.error(v):.0f} -> {g.error(res):.0f}")
    return X
