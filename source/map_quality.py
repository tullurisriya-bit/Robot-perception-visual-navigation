"""Score a cached map: fit in the maze square, wall points on the 0.4 m grid, contradictions.
    python3 source/map_quality.py <challenge_id> <frames> [seed ...]"""
import sys, pickle, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as PL
cid, n = sys.argv[1], sys.argv[2]
seeds = sys.argv[3:] or ["0"]
M = pickle.load(open(f"cache/{cid}/gridmap_v1_{n}.pkl", "rb"))
for sd in seeds:
    f = Path(f"cache/{cid}/gridmap_slam_{n}_s{sd}.pkl")
    if not f.exists():
        print(f"seed {sd}: not built"); continue
    X = np.asarray(pickle.load(open(f, "rb")))
    # 1) best 7.8 m square (41x41 maze: room centres span 7.6 m) containing the most poses
    best = 0
    for x0 in np.arange(X[:, 0].min() - 0.2, X[:, 0].max(), 0.2):
        for y0 in np.arange(X[:, 1].min() - 0.2, X[:, 1].max(), 0.2):
            inside = ((X[:, 0] >= x0) & (X[:, 0] <= x0 + 7.8) & (X[:, 1] >= y0) & (X[:, 1] <= y0 + 7.8)).mean()
            best = max(best, inside)
    # 2) wall points on grid lines (odd multiples of 0.2 m along the wall's normal)
    on, tot = 0, 0
    for i in range(0, len(X), 5):
        q = M["scans"][i]
        if len(q) == 0: continue
        q = q[q[:, 0] < 1.2]
        c, s = np.cos(X[i, 2]), np.sin(X[i, 2])
        W = np.stack([X[i, 0] + c * q[:, 0] - s * q[:, 1], X[i, 1] + s * q[:, 0] + c * q[:, 1]], 1)
        dx = np.abs(((W[:, 0] - 0.2) / 0.4 + 0.5) % 1 - 0.5) * 0.4
        dy = np.abs(((W[:, 1] - 0.2) / 0.4 + 0.5) % 1 - 0.5) * 0.4
        on += int((np.minimum(dx, dy) < 0.03).sum()); tot += len(W)
    # 3) contradictions
    w, cr = PL.edge_evidence(X, M["scans"])
    contra = sum(1 for e in set(w) & set(cr) if w[e] >= 5 and cr[e] >= 5)
    P = PL.passable(w, cr, X)
    print(f"seed {sd}: {100*best:5.1f}% poses inside a 41x41 square | {100*on/max(tot,1):5.1f}% wall points on the grid | "
          f"{contra} contradictory passages | {sum(v is True for v in P.values())} open, {sum(v is False for v in P.values())} walls | "
          f"span x {X[:,0].min():.1f}..{X[:,0].max():.1f}  y {X[:,1].min():.1f}..{X[:,1].max():.1f}")
