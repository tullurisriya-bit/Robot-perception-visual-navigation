"""
Grid agent: builds a metric map of the maze from the exploration images, plans the shortest route
on the maze grid, and drives it with exact tick counts, correcting itself from the camera.

    uv run source/grid_agent.py --local 8
    uv run source/evaluate.py --agent grid_agent:GridAgent --seeds 7-12

Perception (no ground truth anywhere):
  * virtual laser scan: the floor is plain, so the floor/wall boundary in each image column,
    projected with the (calibrated) ground-plane model, is a wall point;
  * absolute heading modulo 90 deg: walls run along the grid; the heading that lines the scan up
    with the axes;
  * step length: wall texture matched between images, with depth taken from the scan.
Map: chain the drives, loop closures (place recognition + scan matching, consensus-filtered),
global least squares, snap to the wall grid (walls lie on lines every 0.4 m).
Grid: rooms (even, even) free, posts (odd, odd) walls, edges decided from scan evidence.
Drive: Dijkstra over (room, heading) in ticks; turn exactly, drive exactly; after each command,
correct heading (wall directions) and position (snap the live scan to the wall grid); check the
passage ahead in the live scan and re-plan if the map was wrong.
Goal: the 4 goal photos -> best-matching album images -> goal room; at the goal, the final
heading from the front photo's wall directions + which photo is visible.
"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cli  # noqa: E402
import floorvo as F  # noqa: E402
import gridmap as G  # noqa: E402
import plan as PL
import pf as PF  # noqa: E402
import scan as S  # noqa: E402
from my_agent import MyAgent, match_points  # noqa: E402
from vis_nav_sdk import Action, Agent, Observation, Result, SessionInfo, run  # noqa: E402

TICK_M = 0.03                     # forward per tick (simulator)
TICK_RAD = np.radians(3.4377)     # turn per tick
ROOM = 0.4                        # rooms are 0.4 m apart (cells of 0.2 m)
OFF = [0.0, np.pi / 2, np.pi, -np.pi / 2]
GOAL_SEARCH = 0.65               # goal cell candidates within this distance of the estimate
TARGET_SCALE = 0.76              # the goal photos' camera sits lower: their ground depths are 0.75x


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class GridAgent(Agent):
    def __init__(self, data_dir: Path, cache_dir: Path | None = None) -> None:
        self.data_dir = Path(data_dir)
        cache = Path(cache_dir) if cache_dir else Path("cache") / self.data_dir.name
        cache.mkdir(parents=True, exist_ok=True)
        self.topo = MyAgent(self.data_dir, cache_dir=cache)          # place recognition + shortcuts
        mfile = cache / f"gridmap_v1_{len(self.topo.frames)}.pkl"
        if mfile.exists():
            self.M = pickle.loads(mfile.read_bytes())
        else:
            self.M = G.build(self.data_dir, self.topo, stage_cache=cache / "gridmap_stage.pkl")
            self.M.pop("init", None)
            mfile.write_bytes(pickle.dumps(self.M))
        import os
        if os.environ.get("GRID_MAP") == "slam":          # experimental: rebuild the trajectory with grid SLAM
            sd = int(os.environ.get("SLAM_SEED", "0"))
            sfile = cache / f"gridmap_slam_{len(self.topo.frames)}_s{sd}.pkl"
            if sfile.exists():
                self.M["poses"] = pickle.loads(sfile.read_bytes())
            else:
                import gridslam as GS
                frames, scans, heads, drive, odo, closures = pickle.loads((cache / "gridmap_stage.pkl").read_bytes())
                q = lambda *a: None
                o2 = G.sanitize_odometry(G.fix_large_turns(frames, heads, list(odo), q), q)
                print(f"grid SLAM (seed {sd}): rebuilding the exploration trajectory ...")
                Xs = GS.slam(scans, heads, drive, o2, self.M["poses"], labels=[f[2] for f in frames],
                             uniform_unmeasured=False, seed=sd, log=None)
                sfile.write_bytes(pickle.dumps(Xs))
                self.M["poses"] = Xs
            print("map: using the grid-SLAM trajectory")
        X = self.M["poses"]
        self.wall_ev, self.cross_ev = PL.edge_evidence(X, self.M["scans"])
        self.base_passages = PL.passable(self.wall_ev, self.cross_ev, X)
        self.index = {p: i for i, p in enumerate(self.M["paths"])}
        rooms_ = np.round(X[:, :2] / (ROOM / 2) / 2).astype(int) * 2
        self.driven_edges = set()
        for a_, b_ in zip(rooms_[:-1], rooms_[1:]):
            if abs(a_[0] - b_[0]) + abs(a_[1] - b_[1]) == 2:
                e_ = ((a_[0] + b_[0]) // 2, (a_[1] + b_[1]) // 2)
                if self.base_passages.get(e_) is True:
                    self.driven_edges.add(e_)
        print(f"grid: {len(self.driven_edges)} passages driven through by the exploration robot")
        print(f"grid: {sum(self.base_passages.values())} passages, {sum(1 for v in self.base_passages.values() if not v)} walls known")
        self._reset()

    # ------------------------------------------------------------------ session

    def _reset(self):
        self.passages = dict(self.base_passages)
        self.pose = np.zeros(3)
        self.goal_room = None
        self.goal_yaw = None
        self.last = None            # last command (action, ticks)
        self.note = ""
        self.final = 0
        self.steps = 0
        self.prev_img = None
        self.prev_wf = None
        self.prev_af = None
        self.lost = False
        self.logf = None
        self.live_wall = {}
        self.refined = False
        self.goal_fixed = False
        self.goal_scan = []
        self.spin = 0
        self.spins_done = 0
        self.dock_steps = 0
        self.dock_moved = 0.0
        self.live_open = {}
        self.blocked = False
        self.hdiffs = []; self.drift_hist = []; self.fbias = 0.0; self.fb_samples = []; self.fwd_check = None; self.switch_votes = 0; self.goal_offs = []; self.no_route = 0; self.head_checks = 0
        self.ahead_votes = []; self.temp_block = {}; self.surprise = {}; self.verify_tries = 0; self.search = None; self.dock_hint = None; self.pfnote = ''; self.run_tag = None; self.goal_strength = 1.0; self.goal_alts = []

    def setup(self, info: SessionInfo) -> None:
        self._reset()
        K = np.asarray(info.camera.intrinsic_matrix, float)
        self.views = [np.asarray(t) for t in info.targets[:4]]
        self.view_feats = [self.topo.vlad.describe(v) for v in self.views]
        self.view_scans = [S.scan(v)[0] * TARGET_SCALE for v in self.views]
        self.view_heads = [S.heading_mod90_sharp(p)[0] for p in self.view_scans]
        self._find_goal()

    def _find_goal(self):
        """Every strong match between a goal photo and an album image predicts the goal pose
        (album pose + scan-matched offset - the photo's direction). Look-alike places give stray
        predictions, so cluster them and take the cluster with the most feature-match support."""
        X = self.M["poses"]
        preds = []
        for v, (kp, des) in enumerate(self.view_feats):
            sims = self.topo.db @ self.topo.vlad.vector(des)
            for node in np.argsort(-sims)[:12]:
                j = self.index.get(str(self.topo.frames[node].path))
                if j is None:
                    continue
                n_in = len(match_points((kp, des), self.topo._feat(node))[0])
                if n_in < 20:
                    continue
                hj, hv = self.M["heads"][j], self.view_heads[v]
                rel = np.zeros(3)
                if hj is not None and hv is not None:
                    base = G.W90(hv - hj)
                    opts = [base + k * np.pi / 2 for k in range(-1, 2) if abs(base + k * np.pi / 2) < np.radians(50)]
                    r = G.scan_match_2d(self.M["scans"][j], self.view_scans[v], opts, search=0.3)
                    if r is not None and r[3] >= 15:
                        rel = np.array([r[0], r[1], r[2]])
                cam = G.compose(X[j], rel)
                preds.append((n_in, v, j, cam[0], cam[1], wrap(cam[2] - OFF[v])))
        if not preds:
            # e.g. the SDK's pre-flight check (random images): no goal, nothing to do but not crash
            print("goal: no album image matches the goal photos")
            self.goal_xy = np.zeros(2); self.goal_room = (0, 0); self.goal_yaw = 0.0
            self.goal_strength = 1.0; self.goal_alts = []
            return
        P = np.array([p[3:] for p in preds]); w = np.array([p[0] for p in preds], float)
        best, best_w = None, -1
        for i in range(len(P)):
            near = np.hypot(*(P[:, :2] - P[i, :2]).T) < 0.3
            if w[near].sum() > best_w:
                best_w, best = w[near].sum(), near
        sel = np.where(best)[0]
        self.goal_strength = len(sel) / len(preds)
        # other clusters (look-alike places), strongest first: fallbacks if the check-in test fails
        self.goal_alts = []
        alt_views = []
        rest = ~best
        while rest.sum() >= 2 and len(self.goal_alts) < 3:
            bb, bw = None, -1
            for i in np.where(rest)[0]:
                nr = rest & (np.hypot(*(P[:, :2] - P[i, :2]).T) < 0.3)
                if w[nr].sum() > bw:
                    bw, bb = w[nr].sum(), nr
            s2 = np.where(bb)[0]
            if len(s2) >= 2:
                axy = (P[s2, :2] * w[s2, None]).sum(0) / w[s2].sum()
                ayaw = np.arctan2((np.sin(P[s2, 2]) * w[s2]).sum(), (np.cos(P[s2, 2]) * w[s2]).sum())
                if np.hypot(*(axy - (P[sel, :2] * w[sel, None]).sum(0) / w[sel].sum())) > 0.3:
                    self.goal_alts.append((axy, ayaw, len(s2), bw))
                    alt_views.append(len({preds[i][1] for i in s2}))
            rest = rest & ~bb
        print(f"goal: {len(self.goal_alts)} alternative place(s): " +
              ", ".join(f"({a[0][0]:.2f}, {a[0][1]:.2f}) {a[2]} preds" for a in self.goal_alts))
        main_views = len({preds[i][1] for i in sel})
        print(f"goal: main candidate backed by {main_views}/4 goal photos; alternatives by "
              + (", ".join(f"{v}/4" for v in alt_views) or "-"))
        if os.environ.get("GOAL_RANK") == "views" and alt_views and max(alt_views) > main_views:
            k = int(np.argmax(alt_views))
            axy, ayaw, an, aw = self.goal_alts.pop(k)
            bx = (P[sel, :2] * w[sel, None]).sum(0) / w[sel].sum()
            by = np.arctan2((np.sin(P[sel, 2]) * w[sel]).sum(), (np.cos(P[sel, 2]) * w[sel]).sum())
            self.goal_alts.insert(0, (bx, by, len(sel), best_w))
            print(f"goal: GOAL_RANK=views -> alternative ({axy[0]:.2f}, {axy[1]:.2f}) has more goal photos agreeing ({alt_views[k]} vs {main_views}): using it first")
            P = np.vstack([P, [[axy[0], axy[1], ayaw]]]); w = np.append(w, aw)
            sel = np.array([len(P) - 1]); best_w = aw
            self.goal_strength = 0.5
        xy = (P[sel, :2] * w[sel, None]).sum(0) / w[sel].sum()
        yaw = np.arctan2((np.sin(P[sel, 2]) * w[sel]).sum(), (np.cos(P[sel, 2]) * w[sel]).sum())
        self.goal_xy = xy
        self.goal_room = (int(round(xy[0] / ROOM)) * 2, int(round(xy[1] / ROOM)) * 2)
        self.goal_yaw = yaw
        if self.view_heads[0] is not None:            # exact modulo 90 from the front photo's walls
            self.goal_yaw = self.goal_yaw - G.W90(self.goal_yaw - self.view_heads[0])
        print(f"goal: {len(sel)}/{len(preds)} predictions agree (support {best_w:.0f}) -> ({xy[0]:.2f}, {xy[1]:.2f}), "
              f"room {self.goal_room}, heading {np.degrees(self.goal_yaw):.0f} deg")

    # ------------------------------------------------------------------ helpers

    def _soft_walls(self):
        """album-map walls we have not seen ourselves: ~15% of them are wrong, so the planner may
        try them at a high cost instead of never"""
        return {e for e, v in self.base_passages.items()
                if v is False and self.live_wall.get(e, 0) < 2 and self.passages.get(e) is False}

    def _texture_check(self):
        """shapes repeat in corridors, textures don't: if the album-photo positions from the look-
        around agree (2+ of 4) on a place > 0.2 m from the particle filter, move there"""
        O = np.array(self.goal_offs) if self.goal_offs else np.zeros((0, 2))
        best = None
        for o in O:
            agree = np.hypot(*(O - o).T) < 0.12
            if agree.sum() >= 2 and (best is None or agree.sum() > best[0]):
                best = (agree.sum(), np.median(O[agree], axis=0))
        print(f"texture check: {len(O)} photo positions, " + ("no agreement" if best is None else
              f"{best[0]} agree on offset ({best[1][0]:+.2f}, {best[1][1]:+.2f})"))
        if best is None:
            return False
        off = best[1]
        lim = 6.0 if best[0] >= 3 else 0.9            # 3+ views agreeing: trust even a big jump
        if 0.2 < np.hypot(*off) < lim:
            self.pose[:2] += off
            self.pf.shift(off)
            self.goal_scan = [g + off for g in self.goal_scan]
            self.note += f" [texture fix {off[0]:+.2f},{off[1]:+.2f}]"
            room = self._room()
            if room != self.goal_room:
                print(f"texture check: we are really in room {room}")
            if np.hypot(*off) > 0.5:
                self.pf.init(self.pose, sxy=0.05, sth=np.radians(3))
                return True
        return False

    def _field_passages(self):
        """walls the particle filter scores against: the album map plus strong live evidence
        (never the planner's 'forget all walls' fallback)"""
        fp = dict(self.base_passages)
        for e in set(self.live_wall) | set(self.live_open):
            lw, lo = self.live_wall.get(e, 0), self.live_open.get(e, 0)
            if lw >= 3 and lw > 3 * lo:
                fp[e] = False
            elif lo >= 3 and lo > 3 * lw:
                fp[e] = True
        return fp

    def _pf_step(self, img, pts):
        """particle filter: move all guesses by the last command, score them against the camera scan"""
        fp = self._field_passages()
        if fp != self.field_passages:
            self.field_passages = fp
            self.pf.field.update(fp)
        h, _ = S.heading_mod90_sharp(pts)
        a = self.last
        if a is not None:
            act, n = a
            if act in (Action.FORWARD, Action.BACKWARD) and self.prev_img is not None and \
                    float(np.mean(cv2.absdiff(img, self.prev_img))) < 1.0:
                self.note += " [blocked]"
                self.blocked = True
            else:
                code = {Action.FORWARD: "F", Action.BACKWARD: "B", Action.LEFT: "L", Action.RIGHT: "R"}.get(act)
                if code:
                    self.pf.move(code, n, self.fbias, fp)
                    if code in ("F", "B"):                  # where our current guess should now be
                        dd = n * TICK_M * (1 if code == "F" else -1)
                        mid = self.pose[2] + (self.fbias * n if code == "F" else 0) / 2
                        self.pose[:2] += dd * np.array([np.cos(mid), np.sin(mid)])
                if act == Action.FORWARD and n >= 6 and h is not None:      # learn the curve
                    pred, _ = self.pf.estimate()
                    diff = G.W90(pred[2] - h)
                    if abs(diff) < np.radians(25):
                        self.fb_samples = (self.fb_samples + [(self.fbias * n - diff) / n])[-7:]
                        if len(self.fb_samples) >= 1:
                            self.fbias = float(np.median(self.fb_samples))
        self.pf.update(pts, h)
        if h is not None:
            # the wall heading disagrees with every particle (e.g. a turn was blocked by a wall):
            # give half the particles the measured heading so the filter can follow it
            pe, _ = self.pf.estimate()
            dh = G.W90(pe[2] - h)
            if np.radians(6) < abs(dh) < np.radians(40):
                half = self.pf.rng.random(self.pf.n) < 0.5
                self.pf.P[half, 2] -= dh + self.pf.rng.normal(0, np.radians(1), half.sum())
                self.pf.update(pts, h)
                self.note += f" [heading reset {np.degrees(dh):+.0f}]"
        est, mass = self.pf.estimate()
        # hysteresis: don't jump to another place (e.g. the next room of a repetitive corridor)
        # unless it is clearly better twice in a row
        if self.steps > 2 and np.hypot(*(est[:2] - self.pose[:2])) > 0.2:
            ep, mp = self.pf.cluster(self.pose[:2])
            if ep is not None and mp > 0.05 and mass < 2.5 * mp:
                self.switch_votes = 0
                est = ep
            else:
                self.switch_votes += 1
                if self.switch_votes < 2 and ep is not None and mp > 0.02:
                    est = ep
                else:
                    self.switch_votes = 0
                    jump = np.hypot(*(est[:2] - self.pose[:2]))
                    turned = a is not None and a[0] in (Action.LEFT, Action.RIGHT)
                    r = self._reloc_pose(img, pts) if (jump > 0.5 or (turned and jump > 0.25)) and \
                        os.environ.get("JUMP_CHECK", "1") == "1" else None
                    if r is not None and np.hypot(*(r[:2] - self.pose[:2])) < 0.25:
                        est = self.pose.copy(); est[2] = r[2] if abs(wrap(r[2] - self.pose[2])) < np.radians(20) else est[2]
                        self.pf.inject([est], frac=0.5, sxy=0.05, sth=np.radians(3))
                        self.note += f" [jump {jump:.2f} m REJECTED: photos say we stayed]"
                    elif r is not None and np.hypot(*(r[:2] - est[:2])) < 0.25:
                        self.note += f" [moved estimate {jump:.2f} m, photos agree]"
                    elif jump > float(os.environ.get("MAX_JUMP", "2.0")):
                        # far jumps were always look-alikes (6.4, 4.4, 9.0 m): keep our position
                        est = np.array([self.pose[0], self.pose[1], est[2]])
                        self.pf.inject([est], frac=0.6, sxy=0.05, sth=np.radians(3))
                        self.note += f" [jump {jump:.1f} m REJECTED: too far, photos do not confirm]"
                    else:
                        self.note += f" [moved estimate {jump:.2f} m{' (turn)' if turned else ''}{', photos unsure' if r is None else ', photos elsewhere'}]"
        else:
            self.switch_votes = 0
        self.pose = est
        self.pose[2] = wrap(self.pose[2])
        self.pf.bad = self.pf.bad + 1 if self.pf.fit > 0.05 else 0
        if self.pf.bad >= 3 or self.pf.spread() > 0.6:
            r = self._reloc_pose(img, pts)
            seeds = [self.pose.copy()]
            if r is not None and np.hypot(*(r[:2] - self.pose[:2])) > float(os.environ.get("MAX_JUMP", "2.0")):
                self.note += f" [photo re-seed {np.hypot(*(r[:2] - self.pose[:2])):.1f} m away ignored]"
                r = None
            if r is not None:
                seeds.append(r)
                self.pf.inject([r], frac=0.4)
            self.pf.inject([self.pose.copy()], frac=0.2, sxy=0.2, sth=np.radians(8))
            self.pf.bad = 0
            self.note += f" [lost? fit {self.pf.fit:.2f}: re-seeded{' from photos' if r is not None else ''}]"

    def _dead_reckon(self, img, wf):
        if self.last is None:
            return
        a, n = self.last
        if a in (Action.FORWARD, Action.BACKWARD) and self.prev_img is not None:
            # measure how far we really went (a wall may have stopped us)
            if float(np.mean(cv2.absdiff(img, self.prev_img))) < 1.0:
                self.note += " [blocked]"
                self.blocked = True
                return
            # commanded motion is accurate (3 cm/tick); a measurement far short of it means a wall
            # stopped us part-way
            r = S.step_from_walls(self.prev_wf, wf, 0.0) if n <= 8 else None
            if r is not None and r[1] >= 5 and abs(r[0]) < 0.5 * n * TICK_M:
                self.pose[:2] += r[0] * np.array([np.cos(self.pose[2]), np.sin(self.pose[2])])
                self.note += " [short]"
                return
        if a == Action.LEFT:
            self.pose[2] += n * TICK_RAD
        elif a == Action.RIGHT:
            self.pose[2] -= n * TICK_RAD
        elif a in (Action.FORWARD, Action.BACKWARD):
            d = n * TICK_M * (1 if a == Action.FORWARD else -1)
            rot = self.fbias * n if a == Action.FORWARD else 0.0
            mid = self.pose[2] + rot / 2
            self.pose[:2] += d * np.array([np.cos(mid), np.sin(mid)])
            self.pose[2] += rot
            if a == Action.FORWARD and n >= 6:
                self.fwd_check = (n, rot)        # _correct measures the real rotation
            # a straight move keeps the view's direction: a large rotation (or no overlap at all)
            # means we hit something and got spun around
            if False and self.prev_af is not None:
                rot = F.turn_homography(self.prev_af, self.cur_af)
                if False and rot is not None and abs(rot) > np.radians(30):   # disabled: false alarms facing close walls
                    self.lost = True
                    self.note += " [collision?]"
        self.pose[2] = wrap(self.pose[2])

    def _check_start(self, img, pts):
        """The robot should start where exploration drive 0 started (its first image was taken 5
        ticks later, at most ~17 deg of turning). Verify by feature matches; otherwise re-localize."""
        h, _ = S.heading_mod90_sharp(pts)
        self.pose = np.array([0.0, 0.0, G.W90(h) if h is not None else 0.0])
        here = self.topo.vlad.describe(img)
        n_in = max(len(match_points(here, self.topo._feat(k))[0]) for k in range(3))   # drive 0's first images
        # the exploration drives start at the spawn (the first album images are already turned
        # by up to ~50 deg, so few matches is normal): trust the start, just report it
        print(f"start: {n_in} feature matches with drive 0's first images")

    def _reloc_pose(self, img, pts):
        """album-based position (None if unsure); does not change self.pose"""
        old = self.pose.copy(); note = self.note; hd = list(self.hdiffs)
        ok = self._relocalize(img, pts)
        new = self.pose.copy()
        self.pose, self.note, self.hdiffs = old, note, hd
        return new if ok else None

    def _drift_check(self, img, pts):
        """after a forward move: compare with the album position; in long corridors the wall snap
        cannot see along-axis error, so adopt the album offset when two checks in a row agree"""
        r = self._reloc_pose(img, pts)
        if r is None or abs(wrap(r[2] - self.pose[2])) > np.radians(15):
            self.drift_hist = []
            return
        off = r[:2] - self.pose[:2]
        if np.linalg.norm(off) > 0.7:
            self.drift_hist = []
            return
        self.drift_hist = (self.drift_hist + [off])[-2:]
        if len(self.drift_hist) == 2 and np.linalg.norm(self.drift_hist[0] - self.drift_hist[1]) < 0.08:
            m = np.mean(self.drift_hist, 0)
            if np.linalg.norm(m) > 0.10:
                self.pose[:2] += m
                self.note += f" [album fix {m[0]:+.2f},{m[1]:+.2f}]"
                self.drift_hist = []

    def _relocalize(self, img, pts) -> bool:
        """global: best-matching album images (VLAD + RANSAC), then the exact offset by scan matching
        (quarter turn from the wall directions)"""
        X = self.M["poses"]
        kp, des = self.topo.vlad.describe(img)
        sims = self.topo.db @ self.topo.vlad.vector(des)
        h, _ = S.heading_mod90_sharp(pts)
        best = None
        for node in np.argsort(-sims)[:8]:
            j = self.index.get(str(self.topo.frames[node].path))
            if j is None or self.M["heads"][j] is None or h is None:
                continue
            n_in = len(match_points((kp, des), self.topo._feat(node))[0])
            if n_in < 25:
                continue
            base = G.W90(h - self.M["heads"][j])
            r = G.scan_match_2d(self.M["scans"][j], pts, [base + k * np.pi / 2 for k in range(-1, 2)
                                                         if abs(base + k * np.pi / 2) < np.radians(50)], search=0.3)
            if r is None or r[3] < 15:
                continue
            if best is None or n_in + r[3] > best[0]:
                best = (n_in + r[3], G.compose(X[j], np.array([r[0], r[1], r[2]])))
        if best is None:
            return False
        self.pose = best[1].copy(); self.pose[2] = wrap(self.pose[2])
        self.hdiffs = []
        self.note = f"re-localized at ({self.pose[0]:.2f}, {self.pose[1]:.2f})"
        return True

    def _correct(self, pts):
        h, _ = S.heading_mod90_sharp(pts)
        if h is not None:
            diff = G.W90(self.pose[2] - h)
            if self.fwd_check is not None and not self.blocked:
                n, rot = self.fwd_check
                if abs(diff) < np.radians(25):           # skip collisions
                    self.fb_samples = (self.fb_samples + [(rot - diff) / n])[-7:]
                    if len(self.fb_samples) >= 2:
                        self.fbias = float(np.median(self.fb_samples))
            self.fwd_check = None
            self.hdiffs = (self.hdiffs + [diff])[-3:]
            steady = len(self.hdiffs) == 3 and np.ptp(self.hdiffs) < np.radians(3)
            if abs(diff) < np.radians(20) or steady:
                self.pose[2] -= diff
        if len(pts) >= 8:
            snapped = PL.grid_snap(self.pose[None, :], [pts], search=0.07, min_pts=6, max_range=1.0)[0]
            self.pose[:2] = snapped[:2]

    def _free_ahead(self, pts, img=None):
        """distance to the nearest wall point straight ahead (within +-4 cm sideways); 0 when the
        wall fills the bottom of the image in the middle (too close for the floor to show)"""
        if img is not None:
            fm = S.floor_mask(img)
            if fm[-3:, 140:181].mean() < 0.5:
                return 0.0
        if len(pts) == 0:
            return 9.0
        ahead = pts[(np.abs(pts[:, 1]) < 0.04) & (pts[:, 0] > 0)]
        return float(ahead[:, 0].min()) if len(ahead) else 9.0

    def _ahead_fix(self, img, pts):
        """In a corridor every room looks alike to the scan, so the particle filter can slip by a
        room along the corridor. The wall straight ahead fixes that: its measured distance must
        match the first wall the album map has ahead of us. If it matches only after shifting
        our position by exactly one room (twice in a row), shift."""
        if os.environ.get("AHEAD_FIX", "1") != "1":
            return
        k = int(np.round(self.pose[2] / (np.pi / 2))) % 4
        if abs(wrap(self.pose[2] - k * np.pi / 2)) > np.radians(6):
            self.ahead_votes = []; return
        d = self._free_ahead(pts, img)
        if not (0.08 < d < 1.3):
            self.ahead_votes = []; return
        dv = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
        along = float(self.pose[0] * dv[0] + self.pose[1] * dv[1])
        def pred(shift):
            p = self.pose[:2] + np.array(dv, float) * shift
            r = (int(round(p[0] / ROOM)) * 2, int(round(p[1] / ROOM)) * 2)
            for m in range(5):
                e = (r[0] + dv[0] * (2 * m + 1), r[1] + dv[1] * (2 * m + 1))
                v = self.base_passages.get(e)
                if v is False:
                    if self.wall_ev.get(e, 0) < int(os.environ.get("AHEAD_MIN_EV", "15")):
                        return None                   # weakly seen wall: don't trust it as a landmark
                    return (e[0] * dv[0] + e[1] * dv[1]) * (ROOM / 2) - (along + shift)
                if v is not True:
                    return None                       # unknown edge: can't predict
            return None
        e0 = pred(0.0)
        if e0 is not None and abs(e0 - d) < 0.12:
            self.ahead_votes = []; return             # consistent: nothing to do
        best = None
        for sh in (-ROOM, ROOM):
            ps = pred(sh)
            if ps is not None and abs(ps - d) < 0.08 and (e0 is None or abs(e0 - d) > 0.25):
                best = sh if best is None else "ambiguous"
        if best is None or best == "ambiguous":
            self.ahead_votes = []; return
        self.ahead_votes = (self.ahead_votes + [best])[-2:]
        if len(self.ahead_votes) == 2 and self.ahead_votes[0] == self.ahead_votes[1]:
            sh = np.array(dv, float) * best
            self.pose[:2] += sh
            self.pf.inject([self.pose.copy()], frac=0.6, sxy=0.04, sth=np.radians(3))
            self.ahead_votes = []
            self.note += f" [wall-ahead fix: {d:.2f} m to the wall -> moved {best:+.1f} m along the corridor]"

    def _room(self):
        return (int(round(self.pose[0] / ROOM)) * 2, int(round(self.pose[1] / ROOM)) * 2)

    def _send(self, a, n):
        n = int(max(1, min(n, 200)))
        self.last = (a, n)
        self.ticks_used = getattr(self, "ticks_used", 0) + n
        self._log(f"{a.name} {n}")
        return (a, n)

    def _tag(self):
        if self.run_tag is None:
            import time as _t
            self.run_tag = _t.strftime("%m%d-%H%M%S")
        return self.run_tag

    def _log(self, cmd):
        """one line per decision in results/grid_run_log.txt, to see afterwards what happened"""
        try:
            if self.logf is None:
                Path("results").mkdir(exist_ok=True)
                self.logf = open(f"results/runlog_{self._tag()}.txt", "w")
                self.logf.write(f"goal xy {self.goal_xy}, room {self.goal_room}, yaw {np.degrees(self.goal_yaw):.1f}\n")
            self.logf.write(f"{self.steps}\t{self.pose[0]:.3f}\t{self.pose[1]:.3f}\t{np.degrees(self.pose[2]):.1f}\t{cmd}\t{self.note}{self.pfnote}\n")
            self.pfnote = ""
            self.logf.flush()
        except Exception:
            pass

    # ------------------------------------------------------------------ act

    def act(self, obs: Observation):
        self.steps += 1
        if obs.steps_left <= 40:
            return Action.CHECKIN
        try:                                    # save every camera image for offline debugging
            if self.steps == 1:
                self.frame_dir = Path(f"results/frames_{self._tag()}"); self.frame_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.frame_dir / f"{self.steps:05d}.jpg"), obs.image)
        except Exception:
            pass
        self._img = obs.image
        wf = S.wall_feats(obs.image)
        self.cur_af = None
        self.blocked = False
        pts, _ = S.scan(obs.image)
        if self.steps == 1:
            self._check_start(obs.image, pts)
            X = self.M["poses"]
            ext = ((X[:, 0].min(), X[:, 0].max()), (X[:, 1].min(), X[:, 1].max()))
            self.field_passages = self._field_passages()
            self.pf = PF.ParticleFilter(self.field_passages, ext, n=500)
            self.pf.init(self.pose)
        else:
            self.note = ""
            self._pf_step(obs.image, pts)
            self.pfnote = self.note
            self.note = ""
            self._ahead_fix(obs.image, pts)
            self.pfnote += self.note
        self.prev_img, self.prev_wf, self.prev_af = obs.image, wf, self.cur_af
        # live mapping: what the camera sees now (pose known to a few cm) overrides the album map
        w1, c1 = PL.edge_evidence(self.pose[None, :], [pts], max_range=1.0)
        touched = set()
        for e, v in w1.items():
            if v >= 3:
                self.live_wall[e] = self.live_wall.get(e, 0) + 1; touched.add(e)
        for e, v in c1.items():
            if w1.get(e, 0) == 0:
                self.live_open[e] = self.live_open.get(e, 0) + 1; touched.add(e)
        for e in touched:                         # accumulated live evidence decides (sticky)
            lw, lo = self.live_wall.get(e, 0), self.live_open.get(e, 0)
            strong = e in self.driven_edges and os.environ.get("SURPRISE_FIX", "1") == "1"
            if (lw >= 4 and lw > 3 * lo) if strong else (lw >= 2 and lw > 2 * lo):
                self.passages[e] = False
            elif lo >= 2 and lo > 2 * lw:
                self.passages[e] = True
        for e_, t_ in list(self.temp_block.items()):
            if self.steps > t_:
                del self.temp_block[e_]
                if self.base_passages.get(e_) is True and self.live_wall.get(e_, 0) < 4:
                    self.passages[e_] = True
        room = self._room()
        center = np.array(room, float) * ROOM / 2
        k_now = int(np.round(self.pose[2] / (np.pi / 2))) % 4

        if self.blocked:
            k = int(np.round(self.pose[2] / (np.pi / 2))) % 4
            dv = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
            self.passages[(room[0] + dv[0], room[1] + dv[1])] = False
        near_centre = np.linalg.norm(self.pose[:2] - center) < 0.10
        if os.environ.get("GOAL_SPIN", "1") == "0":
            self.goal_fixed = True                       # skip the look-around: photo estimate + docking only
        if not self.goal_fixed and room == self.goal_room and near_centre:
            # look all around once, then pick the cell where the 4 goal photos overlay what we see
            c, s_ = np.cos(self.pose[2]), np.sin(self.pose[2])
            q = pts[pts[:, 0] < 1.5] if len(pts) else pts
            if len(q):
                self.goal_scan.append(np.stack([self.pose[0] + c * q[:, 0] - s_ * q[:, 1],
                                                self.pose[1] + s_ * q[:, 0] + c * q[:, 1]], 1))
            r = self._reloc_pose(obs.image, pts)       # wall textures vs the album: which room?
            if r is not None:
                self.goal_offs.append(r[:2] - self.pose[:2])
            self.spin += 1
            if self.spin < 4:
                self.note = f"goal area: looking around ({self.spin}/4)"
                return self._send(Action.LEFT, round((np.pi / 2) / TICK_RAD))
            if self._texture_check():                   # we were somewhere else: drive on, look again there
                self.goal_scan, self.spin, self.goal_offs = [], 0, []
                return self._send(Action.LEFT, 1)
            spun_at = self.pose[:2].copy()
            self._pick_goal_cell()
            if self.spins_done == 0 and np.linalg.norm(self.goal_xy - spun_at) > 0.5:
                self.spins_done = 1                    # go closer and look again
                self.goal_scan, self.spin, self.goal_offs = [], 0, []
            else:
                self.goal_fixed = True
        if room == self.goal_room or self.final:
            return self._finish(pts, center)
        if self.goal_fixed and np.linalg.norm(self.goal_xy - self.pose[:2]) < 0.25 and self._room() != self.goal_room:
            return self._finish(pts, center)

        cost, path = PL.plan(self.passages, room, k_now, self.goal_room, soft=self._soft_walls(), soft_cost=float(os.environ.get('SOFT_COST', '300')))
        if path is None:
            self.no_route += 1
            if self.no_route == 1:
                self.note = "no route: undoing the walls we added (back to the album map)"
                self.passages = dict(self.base_passages)
                self.live_wall = {}
            else:
                self.note = "no route even on the album map: allowing unknown edges"
                for e, v in list(self.passages.items()):
                    if not v and self.base_passages.get(e) is not False:
                        self.passages.pop(e)
                self.no_route = 0
            cost, path = PL.plan(self.passages, room, k_now, self.goal_room, soft=self._soft_walls(), soft_cost=float(os.environ.get('SOFT_COST', '300')))
            if path is None:
                return self._send(Action.LEFT, 4)
        else:
            self.no_route = 0
        (r0, k0), (r1, k1) = path[0], path[1]
        if k1 != k0:                                   # next step is a turn: turn to that axis
            target = k1 * np.pi / 2
            d = wrap(target - self.pose[2])
            self.note = f"room {room}: turn to {['+x', '+y', '-x', '-y'][k1]}"
            return self._send(Action.LEFT if d > 0 else Action.RIGHT, round(abs(d) / TICK_RAD))
        # straight run: how many rooms along this heading
        far = 0
        for (ra, ka), (rb, kb) in zip(path, path[1:]):
            if kb != ka or ra == rb:
                break
            far += 1
        dirv = np.array([np.cos(k0 * np.pi / 2), np.sin(k0 * np.pi / 2)])
        goal_pt = center + dirv * ROOM * far
        # aim at the target point (corrects sideways drift), then drive
        vec = goal_pt - self.pose[:2]   # aim at the far target
        aim = np.arctan2(vec[1], vec[0])
        n_est = max(0.0, float((center + dirv * ROOM - self.pose[:2]) @ dirv)) / TICK_M
        aim -= self.fbias * n_est / 2             # forward moves curve: start turned the other way
        d = wrap(aim - self.pose[2])
        if abs(d) > np.radians(float(os.environ.get("AIM_DEG", "4"))) and np.linalg.norm(vec) > 0.1:
            self.note = f"room {room}: aim {np.degrees(d):+.0f} deg"
            return self._send(Action.LEFT if d > 0 else Action.RIGHT, round(abs(d) / TICK_RAD))
        free = self._free_ahead(pts, obs.image)
        if free < 0.28:
            e = (room[0] + int(dirv[0]), room[1] + int(dirv[1]))
            return self._surprise_wall(e, room, center, pts, dirv, "wall ahead (map said open)")
        # stop exactly at a room centre: the farthest planned room whose centre is clear of the
        # wall ahead by >= 0.15 m (stopping between rooms leaves the robot too close to turn)
        heading = np.array([np.cos(self.pose[2]), np.sin(self.pose[2])])
        along_now = float((self.pose[:2] - center) @ dirv)          # how far past this room's centre
        m = min(far, 1)                               # one room per command, then re-check
        while m > 0 and (m * ROOM - along_now) > free - 0.12:
            m -= 1
        if m == 0:
            e = (room[0] + int(dirv[0]), room[1] + int(dirv[1]))
            return self._surprise_wall(e, room, center, pts, dirv, "wall ahead")
        target = center + dirv * ROOM * m
        dist = float((target - self.pose[:2]) @ dirv)
        self.note = f"room {room}: forward {dist:.2f} m ({m} rooms) curve {np.degrees(self.fbias):.2f}/tick"
        return self._send(Action.FORWARD, round(dist / TICK_M))

    def _surprise_wall(self, e, room, center, pts, dirv, tag):
        """a wall right ahead where we planned to drive. On a passage the exploration robot drove
        through, this usually means our position slipped by one room, not that the map is wrong."""
        self.last = None
        if os.environ.get("SURPRISE_FIX", "1") == "1" and e in self.driven_edges:
            d = (int(dirv[0]), int(dirv[1]))
            r2 = (room[0] + 2 * d[0], room[1] + 2 * d[1])
            e2 = (r2[0] + d[0], r2[1] + d[1])
            if self.base_passages.get(e2) is False and self.surprise.get(("shift", e), 0) == 0:
                # the album map has a wall one room further on: we are really there
                self.surprise[("shift", e)] = 1
                sh = self.pose.copy(); sh[:2] += np.array(d, float) * ROOM
                self.pose = sh
                self.pf.inject([sh], frac=0.6, sxy=0.05, sth=np.radians(3))
                self.note = f"room {room}: {tag}, but the map has that wall one room on -> we are in {r2}"
                return self.act_replan(pts, r2, center + np.array(d, float) * ROOM)
            k = self.surprise.get(e, 0) + 1
            self.surprise[e] = k
            if k < 3:
                self.passages[e] = False
                self.temp_block[e] = self.steps + 12
                self.live_wall[e] = self.live_wall.get(e, 0) + 1
                self.note = f"room {room}: {tag} on a driven passage ({k}x) -> temporary block"
                return self.act_replan(pts, room, center)
        self.passages[e] = False
        self.live_wall[e] = self.live_wall.get(e, 0) + 5      # seen up close: strong evidence
        self.note = f"room {room}: {tag} -> re-plan"
        return self.act_replan(pts, room, center)

    def act_replan(self, pts, room, center):
        k_now = int(np.round(self.pose[2] / (np.pi / 2))) % 4
        cost, path = PL.plan(self.passages, room, k_now, self.goal_room, soft=self._soft_walls(), soft_cost=float(os.environ.get('SOFT_COST', '300')))
        if path is None or len(path) < 2:
            return self._send(Action.LEFT, 8)
        (r0, k0), (r1, k1) = path[0], path[1]
        target = k1 * np.pi / 2
        d = wrap(target - self.pose[2])
        if abs(d) < np.radians(3):
            return self._send(Action.FORWARD, 2)
        return self._send(Action.LEFT if d > 0 else Action.RIGHT, round(abs(d) / TICK_RAD))

    def _refine_goal(self, pts):
        """Near the goal: match the live scan against the scan of the goal photo that faces the
        way we face. That gives the goal spot relative to us directly (independent of map errors)."""
        best = None
        for v in range(4):
            vdir = wrap(self.goal_yaw + OFF[v])
            rel_th = wrap(self.pose[2] - vdir)              # our heading in the photo's frame
            if abs(rel_th) > np.radians(50) or len(self.view_scans[v]) < 10:
                continue
            r = G.scan_match_2d(self.view_scans[v], pts, [rel_th], search=0.45)
            if r is not None and r[3] >= 20 and (best is None or r[3] > best[0]):
                best = (r[3], v, r)
        if best is None:
            return False
        sc, v, r = best
        # r = our pose in the goal camera's frame -> goal camera pose in the map
        c, s_ = np.cos(r[2]), np.sin(r[2])
        inv = np.array([-(c * r[0] + s_ * r[1]), -(-s_ * r[0] + c * r[1]), -r[2]])
        cam = G.compose(self.pose, inv)
        if np.linalg.norm(cam[:2] - self.goal_xy) < 0.6:
            self.goal_xy = cam[:2]
            self.note = f"goal refined from the {['front', 'left', 'back', 'right'][v]} photo ({sc} pts)"
            return True
        return False

    def _pick_goal_cell(self):
        from scipy.spatial import cKDTree
        if not self.goal_scan:
            return
        tree = cKDTree(np.vstack(self.goal_scan))
        est = self.goal_xy.copy()
        cands = [(a * 0.2, b * 0.2) for a in range(int(np.floor(est[0] / 0.2)) - 4, int(np.floor(est[0] / 0.2)) + 5)
                 for b in range(int(np.floor(est[1] / 0.2)) - 4, int(np.floor(est[1] / 0.2)) + 5)
                 if not (a % 2 == 1 and b % 2 == 1) and np.hypot(a * 0.2 - est[0], b * 0.2 - est[1]) < GOAL_SEARCH
                 and not (self.live_wall.get((a, b), 0) >= 2 and self.live_open.get((a, b), 0) == 0)
                 and np.hypot(a * 0.2 - self.pose[0], b * 0.2 - self.pose[1]) < 0.5]       # visible from here
        def score(cxy):
            sc = 0
            for v in range(4):
                q = self.view_scans[v]; q = q[q[:, 0] < 1.5]
                if len(q) == 0: continue
                th = self.goal_yaw + OFF[v]; c, s_ = np.cos(th), np.sin(th)
                W = np.stack([cxy[0] + c * q[:, 0] - s_ * q[:, 1], cxy[1] + s_ * q[:, 0] + c * q[:, 1]], 1)
                d, _ = tree.query(W, distance_upper_bound=0.025)
                sc += int(np.isfinite(d).sum())
            return sc
        scored = sorted(((score(cxy), cxy) for cxy in cands), reverse=True)
        import os
        if os.environ.get("GOAL_DEBUG"):
            import pickle as _p
            dbg = Path(os.environ["GOAL_DEBUG"]); dbg.mkdir(exist_ok=True)
            k = len(list(dbg.glob("*.pkl")))
            (dbg / f"{k}.pkl").write_bytes(_p.dumps(dict(scan=np.vstack(self.goal_scan), views=self.view_scans,
                                                         goal_yaw=self.goal_yaw, est=est, cands=cands, pose=self.pose.copy())))
        n_view = sum(int((self.view_scans[v][:, 0] < 1.5).sum()) for v in range(4))
        if scored and scored[0][0] < max(60, 0.25 * n_view):
            # too little overlap to trust (e.g. the look-around was cut short): keep the estimate
            print(f"goal refine skipped: best score {scored[0][0]} is too weak; keeping ({est[0]:.2f}, {est[1]:.2f})")
            return
        if scored and scored[0][0] > 0:
            best = np.array(scored[0][1])
            self.note = f"goal cell picked ({scored[0][0]} pts vs next {scored[1][0] if len(scored) > 1 else 0})"
            print(f"goal refined: ({est[0]:.2f}, {est[1]:.2f}) -> ({best[0]:.2f}, {best[1]:.2f}) score {scored[0][0]}")
            self.goal_xy = best
            self.goal_room = (int(round(best[0] / ROOM)) * 2, int(round(best[1] / ROOM)) * 2)

    def _dock_offset(self, pts):
        """we face the goal heading: overlay each goal photo's depth scan (front/left/back/right) on
        the live scan. Each gives where the goal is relative to us; trust it when 2+ photos agree."""
        res = []
        self.dock_front = None
        for k in range(4):
            Q = self.view_scans[k]
            if len(Q) < 15:
                continue
            base = -OFF[k]                                  # our heading in photo k's frame
            r = G.scan_match_2d(Q, pts, [base + np.radians(a) for a in range(-8, 9, 2)], search=0.75, max_range=2.5)
            if r is None or r[3] < max(25, 0.3 * min(len(Q), len(pts))):
                continue
            c, s_ = np.cos(OFF[k]), np.sin(OFF[k])
            rx, ry = c * r[0] - s_ * r[1], s_ * r[0] + c * r[1]     # our position in the goal frame
            res.append((-rx, -ry, r[3]))                    # goal relative to us (we face the goal yaw)
            if k == 0:
                self.dock_front = (-rx, -ry, r[3])
        if len(res) < 2:
            return None
        R = np.array(res)
        best = None
        for g in R:
            agree = np.hypot(R[:, 0] - g[0], R[:, 1] - g[1]) < 0.12
            if agree.sum() >= 2 and (best is None or (agree.sum(), R[agree, 2].sum()) > best[0]):
                best = ((agree.sum(), R[agree, 2].sum()), agree)
        if best is None:
            return None
        A = R[best[1]]
        return float(np.average(A[:, 0], weights=A[:, 2])), float(np.average(A[:, 1], weights=A[:, 2])), int(best[0][0])

    def _finish(self, pts, center):
        """in the goal room: go to its centre, turn to the goal heading, check in"""
        self.final += 1
        vec = self.goal_xy - self.pose[:2]
        hv = np.array([np.cos(self.pose[2]), np.sin(self.pose[2])])
        fwd, lat = float(vec @ hv), float(hv[0] * vec[1] - hv[1] * vec[0])
        if os.environ.get("FAST_FINISH", "1") == "1" and np.linalg.norm(vec) < 0.16 and self.final < 6:
            # almost there: turn straight to the goal heading (shortest way), then a small straight
            # move along it, instead of turning to face the goal point and turning again
            gh = np.array([np.cos(self.goal_yaw), np.sin(self.goal_yaw)])
            g_al, g_la = float(vec @ gh), float(gh[0] * vec[1] - gh[1] * vec[0])
            if abs(g_la) < 0.07:
                dg = wrap(self.goal_yaw - self.pose[2])
                if abs(dg) > np.radians(5):
                    self.note = f"goal: turn to goal heading first ({np.degrees(dg):+.0f} deg)"
                    return self._send(Action.LEFT if dg > 0 else Action.RIGHT, round(abs(dg) / TICK_RAD))
                if abs(g_al) > 0.04:
                    self.note = "goal: small move " + ("forward" if g_al > 0 else "back") + " along goal heading"
                    return self._send(Action.FORWARD if g_al > 0 else Action.BACKWARD, max(1, round(abs(g_al) / TICK_M)))
                vec = np.zeros(2); fwd = lat = 0.0
        # full points need <= 0.10 m: don't spend ticks on smaller errors, and never turn around
        # for a few cm (sideways < 8 cm is ignored, along the view is a straight forward/back move)
        if abs(lat) < 0.08 and abs(fwd) < 0.35:
            vec = fwd * hv
        if np.linalg.norm(vec) > 0.07 and self.final < 6:
            if abs(lat) < 0.08 and abs(fwd) < 0.35:      # straight ahead / behind: no turning
                self.note = "goal: small move " + ("forward" if fwd > 0 else "back")
                return self._send(Action.FORWARD if fwd > 0 else Action.BACKWARD, max(1, round(abs(fwd) / TICK_M)))
            aim = np.arctan2(vec[1], vec[0])
            d = wrap(aim - self.pose[2])
            if abs(d) > np.radians(4):
                self.note = "goal room: aim at centre"
                return self._send(Action.LEFT if d > 0 else Action.RIGHT, round(abs(d) / TICK_RAD))
            self.note = "goal room: to centre"
            return self._send(Action.FORWARD, round(np.linalg.norm(vec) / TICK_M))
        d = wrap(self.goal_yaw - self.pose[2])
        if abs(d) > np.radians(5) and self.final < 12:
            self.note = f"goal: final turn {np.degrees(d):+.0f} deg"
            return self._send(Action.LEFT if d > 0 else Action.RIGHT, round(abs(d) / TICK_RAD))
        # final docking: overlay the front goal photo's depth scan on what we see now (heading
        # already right). Gives our offset from the goal in cm. (The old image-scale cue was
        # miscalibrated: the photo camera is zoomed, so 0.76 meant "here", and it drove away.)
        if self.dock_steps < 3:
            self.dock_steps += 1
            off_goal = self._dock_offset(pts)             # goal position relative to us, from all 4 photos
            # texture check: at the goal the camera sees the front photo's wall pictures (40+ matches
            # on the development maze); ~10 means we are somewhere that only *looks* similar in shape
            here = self.topo.vlad.describe(self._img)
            n_front = len(match_points(self.view_feats[0], here)[0])
            if off_goal is not None and off_goal[2] < 3 and n_front >= 20:
                off_goal = None                            # 2 photos only, and the front textures match: stay
            if off_goal is not None:
                gx, gy, n_agree = off_goal
                off = np.hypot(gx, gy)
                if n_agree < 3 and off > 0.3 and self.goal_strength >= 0.7:
                    print(f"dock: ignoring {n_agree}-photo offset {off:.2f} m (goal estimate is strong, {self.goal_strength:.0%} agree)")
                    c_, s__ = np.cos(self.pose[2]), np.sin(self.pose[2])
                    self.dock_hint = self.pose[:2] + np.array([c_ * gx - s__ * gy, s__ * gx + c_ * gy])
                    off_goal = None
                    off = 0.0
                if off_goal is not None and 0.08 < off < 0.75:                      # 3+ photos agree
                    c, s_ = np.cos(self.pose[2]), np.sin(self.pose[2])
                    self.goal_xy = self.pose[:2] + np.array([c * gx - s_ * gy, s_ * gx + c * gy])
                    self.final = 0
                    self.note = f"goal: dock, {n_agree} photos say goal is {off:.2f} m away -> move"
                    print(f"dock: {n_agree} goal photos agree the goal is ({gx:+.2f}, {gy:+.2f}) m from us (front texture matches {n_front})")
                    return self._finish(pts, center)
                if off_goal is not None:
                    self.note = f"goal: dock check ok ({off:.2f} m, {n_agree} photos)"
            elif self.dock_front is not None:              # photos disagree: front photo alone, small moves only
                gx, gy, sc = self.dock_front
                off = np.hypot(gx, gy)
                if 0.30 <= off < 0.75 and self.dock_hint is None:
                    c_, s__ = np.cos(self.pose[2]), np.sin(self.pose[2])
                    self.dock_hint = self.pose[:2] + np.array([c_ * gx - s__ * gy, s__ * gx + c_ * gy])
                if 0.08 < off < 0.30:
                    c, s_ = np.cos(self.pose[2]), np.sin(self.pose[2])
                    self.goal_xy = self.pose[:2] + np.array([c * gx - s_ * gy, s_ * gx + c * gy])
                    self.final = 0
                    self.note = f"goal: dock (front photo) {off:.2f} m -> move"
                    print(f"dock: front photo says the goal is ({gx:+.2f}, {gy:+.2f}) m from us")
                    return self._finish(pts, center)
        # heading check by texture: which of the 4 goal photos does the camera see now? If it is
        # not the front one, we face the wrong way by a multiple of 90 deg -> turn and fix our heading
        if self.head_checks < 2:
            self.head_checks += 1
            here = self.topo.vlad.describe(self._img)
            n = [len(match_points(self.view_feats[v], here)[0]) for v in range(4)]
            k = int(np.argmax(n))
            if k != 0 and n[k] >= 20 and n[k] > 1.5 * n[0]:
                print(f"heading check: view looks like goal photo {k} ({n}) -> turning {-np.degrees(OFF[k]):+.0f} deg")
                self.pose[2] = wrap(self.goal_yaw + OFF[k])
                self.pf.P[:, 2] += self.pose[2] - np.arctan2(np.mean(np.sin(self.pf.P[:, 2])), np.mean(np.cos(self.pf.P[:, 2])))
                self.note = f"goal: heading check says photo {k} -> turn"
                d = wrap(self.goal_yaw - self.pose[2])
                return self._send(Action.LEFT if d > 0 else Action.RIGHT, round(abs(d) / TICK_RAD))
        here = self.topo.vlad.describe(self._img)
        n = [len(match_points(self.view_feats[v], here)[0]) for v in range(4)]
        ok = max(n) >= int(os.environ.get("VERIFY_MIN", "20"))
        print(f"check-in test: goal-photo matches {n} -> {'OK' if ok else 'LOW'} (try {self.verify_tries})")
        if self.search is not None:                      # local search: score this spot, go on
            self.search["scores"].append((max(n), n[0], self.pose[:2].copy()))
            if ok:
                self.note = f"goal: check in (search found matches {n})"
                self._log("CHECKIN")
                return Action.CHECKIN
            return self._search_step(pts)
        if not ok and self.verify_tries < int(os.environ.get("VERIFY_TRIES", "2")) and self.goal_xy is not None:
            self.verify_tries += 1
            r = self._reloc_pose(self._img, pts)
            far = r is not None and np.hypot(*(r[:2] - self.pose[:2])) > float(os.environ.get("RELOC_MAX", "1.5"))
            if far:
                print(f"check-in test: photos claim ({r[0]:.2f}, {r[1]:.2f}), too far to trust (look-alike) -> ignored")
            moved = r is not None and not far and np.hypot(*(r[:2] - self.pose[:2])) > 0.25
            if moved:
                print(f"check-in test: photos say we are at ({r[0]:.2f}, {r[1]:.2f}), not ({self.pose[0]:.2f}, {self.pose[1]:.2f}) -> drive again")
                self.pose = r.copy(); self.pf.init(self.pose, sxy=0.05, sth=np.radians(3))
                self.note = f"verify: matches {n} low, re-localized -> drive again"
            elif self.goal_alts and self.goal_strength < 0.6:
                axy, ayaw, an, aw = self.goal_alts.pop(0)
                print(f"check-in test: we are where we think, so the goal estimate is wrong -> try ({axy[0]:.2f}, {axy[1]:.2f}) ({an} preds)")
                self.goal_xy = axy; self.goal_yaw = ayaw
                if self.view_heads[0] is not None:
                    self.goal_yaw = self.goal_yaw - G.W90(self.goal_yaw - self.view_heads[0])
                self.goal_room = (int(round(axy[0] / ROOM)) * 2, int(round(axy[1] / ROOM)) * 2)
                self.note = f"verify: matches {n} low -> next goal candidate"
            else:
                if os.environ.get("GOAL_LOCAL_SEARCH", "1") == "1":
                    return self._search_start(n, pts)
                self.note = f"goal: check in (matches {n} low, nothing better)"
                self._log("CHECKIN")
                return Action.CHECKIN
            self.final = 0; self.dock_steps = 0; self.head_checks = 0
            self._log("VERIFY")
            return self._send(Action.LEFT, 1)
        self.note = f"goal: check in (matches {n})"
        self._log("CHECKIN")
        return Action.CHECKIN

    def _search_start(self, n, pts):
        """the goal photos don't match here and nothing else helps: try the spots around (where the
        dock pointed, then 0.2 / 0.4 m along open passages), test each, keep the best"""
        base = self.goal_xy.copy()
        r0 = self.goal_room
        cands = []
        if self.dock_hint is not None and 0.12 < np.hypot(*(self.dock_hint - self.pose[:2])) < 0.8:
            cands.append(self.dock_hint.copy())
        for d in (0.2, 0.4):
            for dv in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                if self.passages.get((r0[0] + dv[0], r0[1] + dv[1])) is False:
                    continue
                cands.append(base + d * np.array(dv, float))
        keep = []
        for c in cands:
            if np.hypot(*(c - self.pose[:2])) < 0.12 or any(np.hypot(*(c - k)) < 0.12 for k in keep):
                continue
            keep.append(c)
        keep = keep[:int(os.environ.get("SEARCH_MAX", "7"))]
        print(f"goal search: matches {n} too low here; trying {len(keep)} spots nearby")
        self.search = dict(cands=keep, scores=[(max(n), n[0], self.pose[:2].copy())], back=False, t0=getattr(self, "ticks_used", 0))
        return self._search_step(pts)

    def _search_step(self, pts):
        S_ = self.search
        if S_["back"] or getattr(self, "ticks_used", 0) - S_["t0"] > int(os.environ.get("SEARCH_TICK_CAP", "2500")):
            self.note = "goal: check in (search done)"
            self._log("CHECKIN")
            return Action.CHECKIN
        if S_["cands"]:
            xy = S_["cands"].pop(0)
            self.dock_steps = 0
            self.note = f"goal search: next spot ({xy[0]:.2f}, {xy[1]:.2f}), {len(S_['cands'])} left"
        else:
            best = max(S_["scores"], key=lambda t: (t[0], t[1]))
            S_["back"] = True
            print(f"goal search: no spot passed; best was {best[0]} matches at ({best[2][0]:.2f}, {best[2][1]:.2f})")
            if np.hypot(*(best[2] - self.pose[:2])) < 0.07:
                self.note = "goal: check in (best search spot)"
                self._log("CHECKIN")
                return Action.CHECKIN
            xy = best[2]
            self.dock_steps = 3                           # no docking on the way back
            self.note = f"goal search: back to the best spot ({xy[0]:.2f}, {xy[1]:.2f})"
        self.goal_xy = np.array(xy, float)
        self.goal_room = (int(round(xy[0] / ROOM)) * 2, int(round(xy[1] / ROOM)) * 2)
        self.final = 0; self.head_checks = 0
        self._log("SEARCH")
        return self._send(Action.LEFT, 1)

    def finish(self, result: Result | None) -> None:
        pass

    def hud(self) -> list[str]:
        return [f"pose ({self.pose[0]:.2f}, {self.pose[1]:.2f}, {np.degrees(self.pose[2]):.0f}) "
                f"room {self._room()} -> goal {self.goal_room}", self.note]


if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None)
    args = parser.parse_args()
    data = cli.exploration_data(args, args.data)
    run(GridAgent(data), cli.challenge(args), **cli.run_options(args))
