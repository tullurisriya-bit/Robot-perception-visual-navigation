"""Maze grid from the metric map, and the shortest path.
Grid (0.2 m), map origin = spawn = a room cell. With map indices i = round(x/0.2):
rooms are (even, even) -> always free; posts (odd, odd) -> always wall;
'edge' cells (one odd, one even) are either a wall segment or a passage: decided from evidence."""
import heapq
import numpy as np
CELL = 0.2

def edge_evidence(X, scans, max_range=1.6):
    """wall hits near each edge cell's segment, and rays that cross it"""
    wall, cross = {}, {}
    for p, sc in zip(X, scans):
        q = sc[(sc[:, 0] < max_range)] if len(sc) else sc
        if len(q) == 0: continue
        c, s = np.cos(p[2]), np.sin(p[2])
        W = np.stack([p[0] + c * q[:, 0] - s * q[:, 1], p[1] + s * q[:, 0] + c * q[:, 1]], 1)
        g = W / CELL
        gi = np.round(g).astype(int)
        frac = g - gi
        for (ix, iy), (fx, fy) in zip(gi, frac):
            # a wall point lies on a grid line through posts: x on an odd line (vertical wall) or y on an odd line
            if ix % 2 == 1 and iy % 2 == 0 and abs(fx) < 0.3:     # vertical wall segment at edge cell (ix, iy)
                wall[(ix, iy)] = wall.get((ix, iy), 0) + 1
            elif iy % 2 == 1 and ix % 2 == 0 and abs(fy) < 0.3:   # horizontal wall segment
                wall[(ix, iy)] = wall.get((ix, iy), 0) + 1
            elif ix % 2 == 1 and iy % 2 == 1:
                pass                                              # post
        # passages: a ray that crosses a wall line (x or y on an odd grid line) between two posts and
        # continues at least 0.1 m beyond it proves that edge is open
        for (wx, wy) in W[::2]:
            for axis in (0, 1):
                a0, a1 = (p[0], wx) if axis == 0 else (p[1], wy)
                b0, b1 = (p[1], wy) if axis == 0 else (p[0], wx)
                if abs(a1 - a0) < 1e-6: continue
                lo, hi = sorted((a0 / CELL, a1 / CELL))
                for k in range(int(np.ceil(lo)), int(np.floor(hi)) + 1):
                    if k % 2 == 0: continue                      # walls lie on odd lines
                    t = (k * CELL - a0) / (a1 - a0)
                    L = np.hypot(wx - p[0], wy - p[1])
                    if t <= 0 or (1 - t) * L < 0.1: continue     # must continue past the line
                    m = int(round((b0 + t * (b1 - b0)) / CELL))
                    if m % 2 == 1: continue                      # a post
                    e = (k, m) if axis == 0 else (m, k)
                    cross[e] = cross.get(e, 0) + 1
    return wall, cross

def passable(wall, cross, X):
    """edge cell -> True (passage) / False (wall); unknown edges are left out (treated as walls),
    except edges the exploration robot itself drove through"""
    out = {}
    for e in set(wall) | set(cross):
        w, c = wall.get(e, 0), cross.get(e, 0)
        if c >= 3 and c >= 4 * w: out[e] = True
        elif w >= 10 and w >= 2 * c: out[e] = False      # weaker evidence: unknown (allowed, costly)
    # driven through: consecutive poses in different rooms -> the edge between is a passage
    rooms = np.round(X[:, :2] / CELL / 2).astype(int) * 2
    for a, b in zip(rooms[:-1], rooms[1:]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 2:
            e = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
            if wall.get(e, 0) < 3 or cross.get(e, 0) >= wall.get(e, 0):
                out[e] = True
    return out

TICK_FWD, TICK_TURN = 0.03, np.radians(3.4377)
UNKNOWN_COST = 40.0

def plan(passages, start_room, start_dir, goal_room, soft=None, soft_cost=150.0):
    """Dijkstra over (room, heading 0..3) with costs in ticks: forward one room = 0.4 m,
    90-degree turn = 26 ticks. Returns list of rooms and the heading sequence."""
    fwd = 0.4 / TICK_FWD; turn = (np.pi / 2) / TICK_TURN
    D = [(2, 0), (0, 2), (-2, 0), (0, -2)]          # heading k: 0=+x, 1=+y, 2=-x, 3=-y
    start = (start_room, start_dir)
    dist = {start: 0.0}; prev = {}
    pq = [(0.0, start)]
    while pq:
        c, (r, k) = heapq.heappop(pq)
        if c > dist[(r, k)]: continue
        if r == goal_room:
            path = [(r, k)]
            while path[-1] in prev: path.append(prev[path[-1]])
            return c, path[::-1]
        nbrs = []
        dx, dy = D[k]
        e = (r[0] + dx // 2, r[1] + dy // 2)
        known = passages.get(e)
        if known is True:
            nbrs.append(((r[0] + dx, r[1] + dy), k, fwd))
        elif known is False and soft is not None and e in soft:
            nbrs.append(((r[0] + dx, r[1] + dy), k, fwd + soft_cost))     # album says wall, not seen yet
        elif known is None and abs(r[0]) < 80 and abs(r[1]) < 80:
            nbrs.append(((r[0] + dx, r[1] + dy), k, fwd + UNKNOWN_COST))   # never seen: allowed, costly
        nbrs.append((r, (k + 1) % 4, turn)); nbrs.append((r, (k - 1) % 4, turn))
        for r2, k2, w in nbrs:
            nc = c + w
            if nc < dist.get((r2, k2), 1e18):
                dist[(r2, k2)] = nc; prev[(r2, k2)] = (r, k)
                heapq.heappush(pq, (nc, (r2, k2)))
    return None, None

def grid_snap(X, scans, max_range=1.6, search=0.15, step=0.005, tol=0.012, min_pts=6):
    """Per image: shift (dx, dy) within +-search that puts its wall points on the wall lines
    (odd multiples of 0.2 m). Walls repeat every 0.4 m, so this only fixes errors < 0.2 m."""
    Y = X.copy()
    shifts = np.arange(-search, search + 1e-9, step)
    for i, (p, sc) in enumerate(zip(X, scans)):
        q = sc[sc[:, 0] < max_range] if len(sc) else sc
        if len(q) < 8: continue
        c, s = np.cos(p[2]), np.sin(p[2])
        W = np.stack([p[0] + c * q[:, 0] - s * q[:, 1], p[1] + s * q[:, 0] + c * q[:, 1]], 1)
        import scan as _S
        t = _S.tangents(q)
        tw = np.stack([c * t[:, 0] - s * t[:, 1], s * t[:, 0] + c * t[:, 1]], 1)
        for axis in (0, 1):
            # x is fixed by walls running along y (and vice versa); other points only add noise
            sel = np.abs(np.nan_to_num(tw[:, 1 - axis])) > 0.9
            if sel.sum() < min_pts:
                continue
            v = W[sel, axis]
            wgt = 1.0 / np.maximum(q[sel, 0], 0.2) ** 2          # near points are far more precise
            sc_ = []
            for d in shifts:
                g = (v + d) / CELL
                off = np.abs(g - np.round(g)) * CELL
                odd = np.round(g).astype(int) % 2 == 1
                sc_.append(float(wgt[(off < tol) & odd].sum()))
            sc_ = np.array(sc_); k = int(np.argmax(sc_))
            if k == 0 or k == len(sc_) - 1:
                continue                                   # no real lock inside the window
            if (sel.sum() >= min_pts) and sc_[k] >= 1.5 * np.median(sc_) + 1e-9 and sc_[k] > 0:
                Y[i, axis] = p[axis] + shifts[k]
    return Y


def edge_votes(X, scans, max_range=1.2):
    """one vote per image per edge cell: 'wall' if the image sees wall points on that segment,
    'open' if one of its rays crosses the segment and continues beyond it"""
    wall, cross = {}, {}
    for p, sc in zip(X, scans):
        w1, c1 = edge_evidence(p[None, :], [sc], max_range=max_range)
        for e, v in w1.items():
            if v >= 2:
                wall[e] = wall.get(e, 0) + 1
        for e, v in c1.items():
            if v >= 1 and w1.get(e, 0) < 2:
                cross[e] = cross.get(e, 0) + 1
    return wall, cross


def passable_votes(wall, cross, X, margin=2.0):
    out = {}
    for e in set(wall) | set(cross):
        w, c = wall.get(e, 0), cross.get(e, 0)
        if c >= 2 and c >= margin * w: out[e] = True
        elif w >= 2 and w >= margin * c: out[e] = False
    return out
