"""Where does our agent think the goal is? Offline, from data/<id>/target.jpg (the 4 goal photos
side by side). Uses no attempt.
    GOAL_RANK=views GRID_MAP=slam uv run source/goal_preview.py 8869523a7415"""
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan as S
import grid_agent_final5_ATTEMPT3 as GA

cid = sys.argv[1]
data = Path("data") / cid
ag = GA.GridAgent(data)
img = cv2.imread(str(data / "target.jpg"))
w = img.shape[1] // 4
views = [img[:, i * w:(i + 1) * w].copy() for i in range(4)]
ag._reset()
ag.views = views
ag.view_feats = [ag.topo.vlad.describe(v) for v in views]
ag.view_scans = [S.scan(v)[0] * GA.TARGET_SCALE for v in views]
ag.view_heads = [S.heading_mod90_sharp(p)[0] for p in ag.view_scans]
ag._find_goal()
X = ag.M["poses"]
print(f"PREVIEW: goal at ({ag.goal_xy[0]:.2f}, {ag.goal_xy[1]:.2f}), room {ag.goal_room}; "
      f"maze poses span x {X[:,0].min():.1f}..{X[:,0].max():.1f}, y {X[:,1].min():.1f}..{X[:,1].max():.1f}")
cost, path = GA.PL.plan(ag.passages, (0, 0), 0, ag.goal_room, soft=ag._soft_walls(), soft_cost=300)
print(f"PREVIEW: planned route {len(path) if path else 'NONE'} steps (room, heading), cost {cost if cost is None else round(cost)} ticks")
Path("results").mkdir(exist_ok=True)
np.save(f"results/goal_preview_{cid}.npy", np.array([ag.goal_xy[0], ag.goal_xy[1]] + [c for a in ag.goal_alts for c in a[0]]))
