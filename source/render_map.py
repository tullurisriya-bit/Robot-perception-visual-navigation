"""python3 source/render_map.py <cid> <frames> <seed> <out.png> [goal_x goal_y]"""
import sys, pickle, numpy as np
sys.path.insert(0, 'source')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import plan as PL
cid, n, sd, out = sys.argv[1:5]
M = pickle.load(open(f'cache/{cid}/gridmap_v1_{n}.pkl', 'rb'))
X = np.asarray(pickle.load(open(f'cache/{cid}/gridmap_slam_{n}_s{sd}.pkl', 'rb')))
w, c = PL.edge_evidence(X, M['scans']); P = PL.passable(w, c, X)
fig, ax = plt.subplots(figsize=(9, 9))
for (i, j), v in P.items():
    if v is False:
        x, y = i * 0.2, j * 0.2
        if i % 2: ax.plot([x, x], [y - 0.2, y + 0.2], 'k-', lw=2)
        else: ax.plot([x - 0.2, x + 0.2], [y, y], 'k-', lw=2)
ax.plot(X[:, 0], X[:, 1], '-', color='tab:blue', lw=0.3, alpha=0.5, label='exploration trajectory (grid SLAM)')
ax.plot(0, 0, 'go', ms=10, label='start')
if len(sys.argv) > 6:
    gx, gy = float(sys.argv[5]), float(sys.argv[6])
    cost, path = PL.plan(P, (0, 0), 0, (int(round(gx / 0.4)) * 2, int(round(gy / 0.4)) * 2))
    if path:
        R = np.array([r for r, k in path]) * 0.2
        ax.plot(R[:, 0], R[:, 1], 'r-', lw=2.5, label=f'planned route ({round(cost)} ticks)')
    ax.plot(gx, gy, 'r*', ms=20, label='goal estimate')
ax.set_aspect('equal'); ax.legend(loc='upper right', fontsize=8)
ax.set_title(f'{cid} seed {sd}: {len(X)} images, {sum(v is True for v in P.values())} passages, {sum(v is False for v in P.values())} walls')
plt.savefig(out, dpi=100, bbox_inches='tight'); print('saved', out)
