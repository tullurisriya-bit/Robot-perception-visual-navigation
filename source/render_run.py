"""Figure: a real run's estimated path on the map. python3 source/render_run.py <cid> <frames> <runlog> <out.png> <title>"""
import sys, re, pickle, numpy as np
sys.path.insert(0, 'source')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import plan as PL
cid, n, runlog, out, title = sys.argv[1:6]
M = pickle.load(open(f'cache/{cid}/gridmap_v1_{n}.pkl', 'rb'))
X = np.asarray(pickle.load(open(f'cache/{cid}/gridmap_slam_{n}_s0.pkl', 'rb')))
w, c = PL.edge_evidence(X, M['scans']); P = PL.passable(w, c, X)
fig, ax = plt.subplots(figsize=(8, 7.2))
for (i, j), v in P.items():
    if v is False:
        x, y = i * 0.2, j * 0.2
        if i % 2: ax.plot([x, x], [y - 0.2, y + 0.2], '-', color='0.35', lw=1.6)
        else: ax.plot([x - 0.2, x + 0.2], [y, y], '-', color='0.35', lw=1.6)
rows = [l.rstrip('\n').split('\t') for l in open(runlog)][1:]
rows = [r for r in rows if len(r) >= 6]
xy = np.array([[float(r[1]), float(r[2])] for r in rows])
ax.plot(xy[:, 0], xy[:, 1], '-', color='#1f77b4', lw=1.6, alpha=0.85, label='estimated path (particle filter)')
wa = [i for i, r in enumerate(rows) if 'wall ahead' in r[5]]
ax.plot(xy[wa, 0], xy[wa, 1], 'X', color='#d62728', ms=9, label=f'surprise wall ({len(wa)}x)')
fx = [i for i, r in enumerate(rows) if 'wall-ahead fix' in r[5]]
if fx: ax.plot(xy[fx, 0], xy[fx, 1], 's', color='#ff7f0e', ms=7, label=f'wall-ahead correction ({len(fx)}x)')
ax.plot(0, 0, 'o', color='#2ca02c', ms=11, label='start')
g = re.findall(r'[-\d.]+', open(runlog).readline())
ax.plot(float(g[0]), float(g[1]), '*', color='#9467bd', ms=20, label='goal (check-in)')
ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
ax.legend(loc='lower right', fontsize=8, framealpha=0.9); ax.set_title(title, fontsize=11)
plt.savefig(out, dpi=130, bbox_inches='tight'); print('saved', out, len(rows), 'decisions')
