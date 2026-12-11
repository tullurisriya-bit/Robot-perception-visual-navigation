"""
My agent, version 2: drives itself to the goal using only the camera (teach and repeat).

    uv run source/my_agent.py --local 7          # watch it drive maze 7 (free)
    uv run source/evaluate.py --seeds 7-12       # score it on 6 mazes (free)
    uv run source/my_agent.py --challenge <id>   # a real attempt

How it works
  __init__ (before connecting, costs no attempt)
    1. Load every exploration frame (the "album").
    2. RootSIFT -> k-means codebook -> VLAD vector per frame (fast place recognition).
    3. Graph: consecutive frames are joined; frames that show the same place on different drives
       are joined by "shortcut" edges, kept only if SIFT matches pass RANSAC.
  setup
    4. Goal: the 4 goal views are matched against the album (VLAD shortlist -> RANSAC); the
       best-verified match is the goal node.
  act (every step)
    5. Localize: VLAD shortlists candidate album frames (whole album + near the last position),
       then SIFT matches + RANSAC count inliers; the frame with the most inliers is "where I am".
    6. Plan: shortest path in the graph to the goal node (Dijkstra).
    7. Steer (closed loop): the target is the album frame a few steps ahead on the path. Match the
       camera against it; the horizontal offset of the matched points says how far to turn.
       Turn until it is straight ahead, then drive forward (or backward on a reversed stretch).
    8. Near the goal, align the heading with the goal views (homography -> rotation), check in.
    9. Lost (no good matches) -> turn in place to look around; stuck -> back up and turn;
       step budget nearly used -> check in anyway.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import cli
import cv2
import networkx as nx
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm
from vis_nav_sdk import Action, Agent, Observation, Result, SessionInfo, run
from vlad import REVERSE, load_frames

ACTIONS = {"FORWARD": Action.FORWARD, "BACKWARD": Action.BACKWARD, "LEFT": Action.LEFT, "RIGHT": Action.RIGHT}
TICKS_PER_FRAME = 5          # the exploration data saved one frame every 5 ticks

N_CLUSTERS = 64              # VLAD codebook size
KMEANS_SAMPLE = 150_000      # descriptors used to fit the codebook
MIN_GAP = 40                 # shortcut edges only between frames this far apart in time
SHORTCUT_PER_FRAME = 4       # shortcut candidates per frame (most similar far-away frames)
MIN_SPREAD_PX = 40           # matched points must spread across the image (not one wall)
MIN_INLIERS = 30             # RANSAC inliers needed to accept a shortcut...
NEIGHBOUR_INLIERS = 15       # ...and the frames 2 before/after must also match (repeated wall textures
                             # fool a single pair: 1/3 of single-pair shortcuts were false on maze 8)
SHORTCUT_COST = 0.5
SPOT_COST = 0.5             # moving between frames of one in-place turn
TARGET_PATIENCE = 20         # decisions allowed for one target before its route is penalized
EDGE_PENALTY = 4.0           # ...by multiplying the edge costs on the way to it
PATH_BONUS_INLIERS = 12      # localization prefers frames ahead on the current route (progress)
REVERSE_COST = 4.0           # driving an album edge backwards replays poorly: strongly prefer forward
MAX_MERGE = 3                # merge up to this many consecutive edges with the same move into one command
PATH_BONUS = 0.02            # localization prefers the next nodes on the planned path (less flicker)

WINDOW_HOPS = 6              # localize only within this many graph hops of the last node
JUMP_MARGIN = 0.04           # a far match must beat the local one by this much...
JUMP_PATIENCE = 3            # ...this many steps in a row
VIEW_OFFSET = [0.0, 90.0, 180.0, -90.0]   # heading of the front/left/back/right goal views (deg, + = left)
GOAL_HOPS = 2                # start aligning within this many hops of the goal node
ALIGN_MIN_INLIERS = 20       # trust a rotation estimate only with this many RANSAC inliers
ALIGN_TOLERANCE = 6.0        # check in when facing front within this many degrees
SCAN_TICKS = 8               # heading scan: one reading every 8 ticks (27.5 deg)...
SCAN_STEPS = 14              # ...for a little over a full circle
ALIGN_MAX_STEPS = 25         # give up aligning (and check in) after this many decisions
STUCK_STEPS = 12             # same node this many decisions in a row -> back up and turn
LOOKAHEAD = 3                # steer toward the album frame this many steps ahead on the path
LOC_VLAD_GLOBAL = 6          # localization candidates from the whole album (by VLAD)...
LOC_VLAD_LOCAL = 6           # ...and from near the last position
LOC_MIN_INLIERS = 15         # fewer inliers than this = not confident
LOC_NEAR_BONUS = 8           # inlier bonus for candidates near the last position (no teleporting)
LOST_STEPS = 4               # this many unconfident steps in a row -> look around
YAW_TOL = 7.0                # turn until the target is within this many degrees of straight ahead
DEG_PER_TICK = 3.44          # simulator: one tick of LEFT/RIGHT turns 0.06 rad (before noise)
BLOCKED_DIFF = 1.5           # image barely changed after a drive command -> a wall is in the way
MAX_TURN_TICKS = 8
SERVO_MIN_INLIERS = 12       # need this many matches with the target to steer by it
FEAT_CACHE = 800             # album frames whose SIFT features are kept in memory
SERVO_SIGN = -1.0            # sign convention for _servo_yaw (checked offline on the album)
DOCK_HOPS = 12               # start docking when the route has this few hops left...
DOCK_MIN_INLIERS = 15        # ...and a goal photo matches this well
DOCK_YAW_TOL = 5.0
DOCK_SCALE_TOL = 0.06        # stop creeping when the goal photo's scale matches within 6%
DOCK_MAX = 150
DOCK_SURE_INLIERS = 30       # 'on the spot' needs this many matches with the goal photo...
DOCK_SURE_HOPS = 4           # ...and the map must agree the goal frame is this close
DOCK_COOLDOWN = 15           # decisions of normal driving after a rejected dock               # decisions before giving up docking and just aligning
SAFETY_TICKS = 60            # check in when fewer ticks than this are left


class VLAD:
    def __init__(self) -> None:
        self.sift = cv2.SIFT_create()
        self.km: MiniBatchKMeans | None = None

    def describe(self, image: np.ndarray):
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kp, des = self.sift.detectAndCompute(gray, None)
        pts = np.float32([k.pt for k in kp]).reshape(-1, 2)     # plain arrays: KeyPoint objects are heavy
        if des is None or len(des) == 0:
            return pts, None
        des = des / (des.sum(axis=1, keepdims=True) + 1e-7)
        return pts, np.sqrt(des).astype(np.float32)

    def fit(self, descriptors: list[np.ndarray | None]) -> None:
        stacked = np.vstack([d for d in descriptors if d is not None])
        rng = np.random.default_rng(0)
        if len(stacked) > KMEANS_SAMPLE:
            stacked = stacked[rng.choice(len(stacked), KMEANS_SAMPLE, replace=False)]
        self.km = MiniBatchKMeans(N_CLUSTERS, batch_size=4096, n_init=3, random_state=0).fit(stacked)

    def vector(self, des: np.ndarray | None) -> np.ndarray:
        assert self.km is not None
        dim = N_CLUSTERS * 128
        if des is None:
            return np.zeros(dim, np.float32)
        labels = self.km.predict(des)
        centers = self.km.cluster_centers_
        v = np.zeros((N_CLUSTERS, 128), np.float32)
        for k in np.unique(labels):
            r = (des[labels == k] - centers[k]).sum(axis=0)
            n = np.linalg.norm(r)
            v[k] = r / n if n > 0 else r
        v = v.ravel()
        v = np.sign(v) * np.sqrt(np.abs(v))
        n = np.linalg.norm(v)
        return v / n if n > 0 else v


def match_points(feat_a, feat_b):
    """SIFT ratio-test matches that agree with one fundamental matrix (RANSAC): x'ᵀ F x = 0.
    Returns the inlier pixel coordinates in A and in B."""
    (kp1, des1), (kp2, des2) = feat_a, feat_b
    empty = (np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32))
    if des1 is None or des2 is None or len(des1) < 8 or len(des2) < 8:
        return empty
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des1, des2, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.8 * n.distance]
    if len(good) < 8:
        return empty
    p1 = kp1[[m.queryIdx for m in good]]
    p2 = kp2[[m.trainIdx for m in good]]
    F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.5, 0.999)
    if F is None or mask is None:
        return empty
    keep = mask.ravel().astype(bool)
    return p1[keep], p2[keep]


def ransac_inliers(kp1, des1, kp2, des2) -> int:
    return len(match_points((kp1, des1), (kp2, des2))[0])


def relative_yaw(feat_a, feat_b, K: np.ndarray) -> tuple[float | None, int]:
    """Rotation about the vertical axis from camera A to camera B, in degrees (+ = B turned left).

    Near the goal the camera stands where the goal photos were taken: almost no baseline, i.e.
    (nearly) pure rotation, where the essential matrix is degenerate. For pure rotation the two
    images are related by a homography H = K R K^-1, so R = K^-1 H K (RANSAC on H)."""
    (kp1, d1), (kp2, d2) = feat_a, feat_b
    if d1 is None or d2 is None or len(d1) < 8 or len(d2) < 8:
        return None, 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.8 * n.distance]
    if len(good) < 8:
        return None, 0
    p1 = kp1[[m.queryIdx for m in good]]
    p2 = kp2[[m.trainIdx for m in good]]
    H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
    if H is None or mask is None:
        return None, 0
    M = np.linalg.inv(K) @ H @ K
    U, _, Vt = np.linalg.svd(M)                 # nearest rotation matrix
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = -R
    return float(np.degrees(np.arctan2(R[0, 2], R[2, 2]))), int(mask.sum())


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class MyAgent(Agent):
    def __init__(self, data_dir: Path, cache_dir: Path | None = None) -> None:
        self.data_dir = Path(data_dir)
        cache = Path(cache_dir) if cache_dir else Path("cache") / self.data_dir.name
        cache.mkdir(parents=True, exist_ok=True)
        self.frames, bounds = load_frames(self.data_dir, subsample=1)
        print(f"{len(self.frames)} frames from {len(bounds)} drives")
        self.vlad = VLAD()
        self.K = default_K()

        db_file = cache / f"my_vlad_k{N_CLUSTERS}_{len(self.frames)}.pkl"
        if db_file.exists():
            self.vlad.km, self.db = pickle.loads(db_file.read_bytes())
        else:
            des = [self.vlad.describe(cv2.imread(str(f.path)))[1] for f in tqdm(self.frames, desc="SIFT")]
            print("fitting codebook ...")
            self.vlad.fit(des)
            self.db = np.stack([self.vlad.vector(d) for d in tqdm(des, desc="VLAD")])
            db_file.write_bytes(pickle.dumps((self.vlad.km, self.db)))

        graph_file = cache / f"my_digraph4_{len(self.frames)}.pkl"
        if graph_file.exists():
            self.graph = pickle.loads(graph_file.read_bytes())
        else:
            self.graph = self._build_graph(bounds)
            graph_file.write_bytes(pickle.dumps(self.graph))
        self.ugraph = self.graph.to_undirected(as_view=True)    # for "how many hops away" questions
        print(f"graph: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")
        self._reset()

    # ------------------------------------------------------------------ map

    def _build_graph(self, bounds) -> nx.DiGraph:
        g = nx.DiGraph()
        g.add_nodes_from(range(len(self.frames)))
        for start, end in bounds:
            for i in range(start, end - 1):
                move = self.frames[i].action
                g.add_edge(i, i + 1, weight=1.0, action=move)                         # as recorded
                g.add_edge(i + 1, i, weight=REVERSE_COST, action=REVERSE[move])       # replayed backwards
        # frames taken during one uninterrupted in-place turn are all at the same spot: link them
        # directly (otherwise a drive that wiggled left-right creates loops for the planner)
        spots = 0
        for start, end in bounds:
            i = start
            while i < end - 1:
                j = i
                while j < end - 1 and self.frames[j].action in ("LEFT", "RIGHT"):
                    j += 1
                if j - i >= 2:
                    for a in range(i, j + 1):
                        for b in range(a + 2, j + 1):
                            g.add_edge(a, b, weight=SPOT_COST, action="TURN", spot=True)
                            g.add_edge(b, a, weight=SPOT_COST, action="TURN", spot=True)
                    spots += 1
                i = j + 1
        print(f"in-place turn spots: {spots}")
        # shortcut candidates: for every 2nd frame, its 4 most similar frames (VLAD) from far away
        n = len(self.frames)
        pairs = set()
        for i in range(0, n, 2):
            sims = self.db @ self.db[i]
            sims[max(0, i - MIN_GAP): i + MIN_GAP + 1] = -2
            for j in np.argsort(-sims)[:SHORTCUT_PER_FRAME]:
                pairs.add((min(i, int(j)), max(i, int(j))))
        cache: dict[int, tuple] = {}

        def feats(i):
            if i not in cache:
                cache[i] = self.vlad.describe(cv2.imread(str(self.frames[i].path)))
            return cache[i]

        def inl(a, b):
            return len(match_points(feats(a), feats(b))[0])

        def neighbours_agree(i, j):
            """frames i-2 and i+2 must each match something within 3 frames of j"""
            for di in (-2, 2):
                if not 0 <= i + di < n:
                    return False
                if max((inl(i + di, j + dj) for dj in (-3, -2, -1, 1, 2, 3) if 0 <= j + dj < n), default=0) \
                        < NEIGHBOUR_INLIERS:
                    return False
            return True

        kept = 0
        for i, j in tqdm(sorted(pairs), desc="verify shortcuts"):
            p1, _ = match_points(feats(i), feats(j))
            # repeated wallpaper fools single matches: a true "same place" match has its points
            # spread over the image (several walls agree), and the neighbouring frames match too
            if len(p1) >= MIN_INLIERS and p1[:, 0].std() >= MIN_SPREAD_PX and neighbours_agree(i, j):
                g.add_edge(i, j, weight=SHORTCUT_COST, shortcut=True)
                g.add_edge(j, i, weight=SHORTCUT_COST, shortcut=True)
                kept += 1
        print(f"shortcuts: {kept}/{len(pairs)} verified")
        return g

    # ------------------------------------------------------------------ session

    def _reset(self) -> None:
        self.goal: int | None = None
        self.current: int | None = None
        self.path: list[int] = []
        self.jump_votes = 0
        self.same_node = 0
        self.last_node: int | None = None
        self.nudge = 0
        self.note = ""
        self.aligning = 0
        self.heading: float | None = None
        self.score = 0
        self.lost = 0
        self.recovery: list = []
        self.target: int | None = None
        self.last_image: np.ndarray | None = None
        self.last_move: Action | None = None
        self.blocked = 0
        self.search = 0
        self.search_dir: Action | None = None
        self.tries: dict[int, int] = {}
        self.jump_to: int | None = None
        self.blind_align = 0
        self.docking = 0
        self.dock_cooldown = 0
        self.just_turned = False
        self.scan_left = 0
        self.scan_turned = 0.0
        self.scan_offsets: list[float] = []
        self.final_turn = False
        self.dock_blind = 0
        self.feat_cache = getattr(self, "feat_cache", {})

    def setup(self, info: SessionInfo) -> None:
        self._reset()
        K = np.asarray(info.camera.intrinsic_matrix, float)
        if K.shape == (3, 3) and K[0, 0] > 1:
            self.K = K
        self.target_feats = [self.vlad.describe(t) for t in info.targets[:4]]
        best = (-1, 0, 0)  # inliers, node, view
        for v, (kp, des) in enumerate(self.target_feats):
            sims = self.db @ self.vlad.vector(des)
            for node in np.argsort(-sims)[:8]:
                n_in = ransac_inliers(kp, des, *self.vlad.describe(cv2.imread(str(self.frames[node].path))))
                if n_in > best[0]:
                    best = (n_in, int(node), v)
        self.goal = best[1]
        print(f"goal: node {self.goal} (matched the {['front', 'left', 'back', 'right'][best[2]]} view, "
              f"{best[0]} RANSAC inliers)")

    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        if obs.steps_left <= SAFETY_TICKS:
            return Action.CHECKIN
        here = self.vlad.describe(obs.image)
        self._localize(here)
        assert self.current is not None and self.goal is not None

        # 8. near the goal: align the heading, then check in
        if self.aligning:
            return self._align(obs.image, here)
        self.dock_cooldown = max(0, self.dock_cooldown - 1)
        if self.docking or (not self.dock_cooldown and len(self.path) and len(self.path) - 1 <= DOCK_HOPS
                            and self._sees_goal(here, DOCK_MIN_INLIERS)):
            command = self._dock(here)
            if command is not None:
                return command

        # 9a. lost: turn in place to look for something recognizable
        if LOST_STEPS <= self.lost < LOST_STEPS + 15:      # then give up looking and follow the plan
            self.note = f"lost ({self.score} inliers): looking around"
            return self._send((Action.LEFT, 6))

        # 9b. blocked: we drove but the image did not change (pushing into a wall) -> back up, turn
        moved_cmd = self.last_move in (Action.FORWARD, Action.BACKWARD)
        if moved_cmd and self.last_image is not None and not self.recovery:
            diff = float(np.mean(cv2.absdiff(obs.image, self.last_image)))
            self.blocked = self.blocked + 1 if diff < BLOCKED_DIFF else 0
        self.last_image = obs.image
        self.same_node = self.same_node + 1 if self.current == self.last_node else 0
        self.last_node = self.current
        if self.blocked >= 1 or self.same_node >= STUCK_STEPS:
            self.blocked = self.same_node = 0
            self.nudge += 1
            back = Action.FORWARD if self.last_move == Action.BACKWARD else Action.BACKWARD
            self.recovery = [(back, 4), ((Action.LEFT if self.nudge % 2 else Action.RIGHT), 6)]
            self.target = None
        if self.recovery:
            self.note = "blocked/stuck: backing off and turning"
            return self._send(self.recovery.pop(0))

        # 6. plan
        try:
            self.path = nx.shortest_path(self.graph, self.current, self.goal, weight="weight")
        except nx.NetworkXNoPath:
            self.path = [self.current]
        if len(self.path) < 2:
            return self._align(obs.image, here)

        # 7. steer toward a target frame a few steps ahead; keep the same target until reached
        #    (re-picking every step made the robot flip between two routes)
        if self.target in self.path[1:LOOKAHEAD + 3]:
            k = self.path.index(self.target)
        else:
            k = min(LOOKAHEAD, len(self.path) - 1)
            self.target = self.path[k]
        target = self.target
        # failure learning: a target that keeps eating decisions sits behind a bad link (false
        # shortcut, wall, a loop): make that stretch of the map expensive and plan around it
        self.tries[target] = self.tries.get(target, 0) + 1
        if self.tries[target] > TARGET_PATIENCE:
            k_t = self.path.index(target)
            for u, v in zip(self.path[:k_t], self.path[1:k_t + 1]):
                e = self.graph[u][v]
                if e.get("shortcut"):
                    self.graph.remove_edge(u, v)
                    if self.graph.has_edge(v, u):
                        self.graph.remove_edge(v, u)
                else:
                    e["weight"] *= EDGE_PENALTY
            self.tries[target] = 0
            self.target = None
            self.note = f"-> {target}: too many tries, re-planning around it"
            return self._send((Action.BACKWARD, 3))
        moves = [self.graph[u][v].get("action") for u, v in zip(self.path[:-1], self.path[1:])]
        drive = next((m for m in moves[:k] if m in ("FORWARD", "BACKWARD")), None)
        later = next((m for m in moves if m in ("FORWARD", "BACKWARD")), "FORWARD")
        yaw, n_in = self._servo_yaw(here, target)
        for nearer in range(k - 1, 0, -1):                # target not visible: try closer frames
            if yaw is not None:
                break
            yaw, n_near = self._servo_yaw(here, self.path[nearer])
            if yaw is not None:
                target, n_in = self.path[nearer], n_near
        if yaw is None:
            # target not visible: turn the way the plan turns (look for it); never drive blind
            self.search += 1
            net = sum(+1 if m == "LEFT" else -1 if m == "RIGHT" else 0 for m in moves[:k + 3])
            if self.search > 27:                           # turned a full circle: give up on this target
                self.target = None
                self.search, self.search_dir = 0, None
                # a shortcut on the way that leads somewhere invisible was a false match (twin
                # corridors with the same wallpaper): delete it and re-plan
                fake = [(u, v) for u, v in zip(self.path[:k], self.path[1:k + 1]) if self.graph[u][v].get("shortcut")]
                for u, v in fake:
                    self.graph.remove_edge(u, v)
                    if self.graph.has_edge(v, u):
                        self.graph.remove_edge(v, u)
                if fake:
                    self.note = f"-> {target}: not found, removed false shortcut {fake}"
                    return self._send((Action.LEFT, 4))
                first = next((m for m in moves if m), "FORWARD")
                self.note = f"-> {target}: not found, replay {first}"
                return self._send((ACTIONS[first], TICKS_PER_FRAME))
            if self.search_dir is None:                    # pick a direction once and keep it, or
                self.search_dir = Action.RIGHT if net < 0 else Action.LEFT   # flicker cancels it out
            self.note = f"-> {target}: not visible ({n_in}), searching {'right' if self.search_dir == Action.RIGHT else 'left'}"
            return self._send((self.search_dir, 4))
        self.search = 0
        self.search_dir = None
        if abs(yaw) > YAW_TOL:
            ticks = int(np.clip(round(abs(yaw) / DEG_PER_TICK), 1, MAX_TURN_TICKS))
            self.note = f"-> {target}: turn {'left' if yaw > 0 else 'right'} {yaw:+.0f}° ({n_in} matches)"
            return self._send((Action.LEFT if yaw > 0 else Action.RIGHT, ticks))
        move = drive or later
        self.note = f"-> {target}: {move.lower()} ({yaw:+.0f}°, {n_in} matches)"
        return self._send((ACTIONS[move], TICKS_PER_FRAME))

    def _send(self, command):
        self.last_move = command[0] if isinstance(command, tuple) else command
        return command

    def _feat(self, i: int):
        """SIFT features of album frame i (kept in a small in-memory cache)."""
        f = self.feat_cache.pop(i, None)
        if f is None:
            f = self.vlad.describe(cv2.imread(str(self.frames[i].path)))
        self.feat_cache[i] = f
        if len(self.feat_cache) > FEAT_CACHE:
            self.feat_cache.pop(next(iter(self.feat_cache)))
        return f

    def _servo_yaw(self, here, target: int) -> tuple[float | None, int]:
        """How far to turn (deg, + = left) so the camera faces the way album frame `target` faces:
        the median horizontal offset of matched points, converted to an angle."""
        p_here, p_tgt = match_points(here, self._feat(target))
        if len(p_here) < SERVO_MIN_INLIERS:
            return None, len(p_here)
        cx, fx = self.K[0, 2], self.K[0, 0]
        ang_here = np.degrees(np.arctan((p_here[:, 0] - cx) / fx))
        ang_tgt = np.degrees(np.arctan((p_tgt[:, 0] - cx) / fx))
        return float(SERVO_SIGN * np.median(ang_here - ang_tgt)), len(p_here)

    def _near_goal(self) -> bool:
        try:
            return nx.shortest_path_length(self.ugraph, self.current, self.goal) <= GOAL_HOPS
        except nx.NetworkXNoPath:
            return False

    def _sees_goal(self, here, need: int = ALIGN_MIN_INLIERS) -> bool:
        """the camera matches one of the 4 goal photos (not just a look-alike album frame)"""
        return any(len(match_points(here, t)[0]) >= need for t in self.target_feats)

    def _dock(self, here):
        """Final approach to the exact spot the goal photos were taken from: face the same way as
        the best-matching goal photo, then creep forward/back until its scale matches (things
        look smaller than in the photo = we are behind the spot). Returns None to resume driving."""
        self.docking += 1
        best = None
        for v, t in enumerate(self.target_feats):
            p_t, p_h = match_points(t, here)
            if len(p_t) >= 12 and (best is None or len(p_t) > len(best[1])):
                best = (v, p_t, p_h)
        if best is None:
            self.dock_blind += 1
            if self.dock_blind > 15:
                self.docking, self.dock_blind = 0, 0
                self.note = "dock: lost the goal photos, back to driving"
                return None
            self.note = "dock: looking for a goal photo"
            return self._send((Action.LEFT, 4))
        self.dock_blind = 0
        v, p_t, p_h = best
        cx, fx = self.K[0, 2], self.K[0, 0]
        yaw = float(SERVO_SIGN * np.median(np.degrees(np.arctan((p_h[:, 0] - cx) / fx))
                                           - np.degrees(np.arctan((p_t[:, 0] - cx) / fx))))
        name = ["front", "left", "back", "right"][v]
        if self.docking > DOCK_MAX:
            if len(self.path) - 1 > DOCK_SURE_HOPS:
                self.docking, self.dock_cooldown = 0, DOCK_COOLDOWN
                return None
            self.aligning = 1
            self.note = "dock: taking too long, aligning here"
            return self._align(None, here)
        if abs(yaw) > DOCK_YAW_TOL:
            ticks = int(np.clip(round(abs(yaw) / DEG_PER_TICK), 1, MAX_TURN_TICKS))
            self.note = f"dock: face the {name} photo ({yaw:+.0f}°, {len(p_t)} matches)"
            return self._send((Action.LEFT if yaw > 0 else Action.RIGHT, ticks))
        M, _ = cv2.estimateAffinePartial2D(p_t, p_h, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        scale = float(np.hypot(M[0, 0], M[1, 0])) if M is not None else 1.0
        if scale < 1 - DOCK_SCALE_TOL:
            ticks = 3 if scale < 0.75 else 1
            self.note = f"dock: {name} photo scale {scale:.2f}, creep forward"
            return self._send((Action.FORWARD, ticks))
        if scale > 1 + DOCK_SCALE_TOL:
            self.note = f"dock: {name} photo scale {scale:.2f}, creep back"
            return self._send((Action.BACKWARD, 1))
        if len(p_t) < DOCK_SURE_INLIERS or len(self.path) - 1 > DOCK_SURE_HOPS:
            # scale looks right but the evidence is thin, or the map says the goal is still
            # several frames away: not the spot. Drive on for a while before trying again.
            self.docking, self.dock_cooldown = 0, DOCK_COOLDOWN
            self.note = f"dock: scale {scale:.2f} but only {len(p_t)} matches / {len(self.path) - 1} hops: keep driving"
            return None
        self.aligning = 1
        self.note = f"dock: on the spot (scale {scale:.2f}), aligning"
        return self._align(None, here)

    def _align(self, image, here=None) -> Action | tuple[Action, int]:
        """Final heading. Single estimates (homography against a goal photo) can be 20 deg off when
        we are a few cm from the exact spot, and the front photo may be a plain wall. So: spin one
        full circle in fixed steps (turns are precise in open space), estimate the heading against
        whichever goal photo is visible at each step, subtract how far we have turned, take the
        median, then turn to face front and check in."""
        here = here if here is not None else self.vlad.describe(image)
        if self.scan_left > 0:
            best = None
            for v, feat in enumerate(self.target_feats):
                yaw, n_in = relative_yaw(feat, here, self.K)
                if yaw is not None and n_in >= ALIGN_MIN_INLIERS and (best is None or n_in > best[0]):
                    best = (n_in, wrap(VIEW_OFFSET[v] + yaw))
            if best is not None:
                self.scan_offsets.append(wrap(best[1] - self.scan_turned))
            self.scan_left -= 1
            if self.scan_left > 0:
                self.scan_turned += SCAN_TICKS * DEG_PER_TICK
                self.note = f"align: scanning ({len(self.scan_offsets)} heading readings)"
                return self._send((Action.LEFT, SCAN_TICKS))
            if not self.scan_offsets:
                self.aligning = 0
                self.note = "align: no goal photo seen in a full circle, back to driving"
                return self._send((Action.FORWARD, 3))
            # circular median of the start heading, then where we face now
            o = np.radians(self.scan_offsets)
            ref = np.degrees(np.arctan2(np.sin(o).mean(), np.cos(o).mean()))
            h0 = wrap(ref + float(np.median([wrap(x - ref) for x in self.scan_offsets])))
            h = wrap(h0 + self.scan_turned)
            ticks = int(round(abs(h) / DEG_PER_TICK))
            self.note = f"align: {len(self.scan_offsets)} readings -> heading {h:+.0f}°, final turn {ticks} ticks"
            self.final_turn = True
            if ticks == 0:
                return Action.CHECKIN
            return self._send((Action.RIGHT if h > 0 else Action.LEFT, ticks))
        if self.final_turn:
            self.note = "aligned: check in"
            return Action.CHECKIN
        # start a scan
        self.scan_left, self.scan_turned, self.scan_offsets = SCAN_STEPS, 0.0, []
        return self._align(image, here)

    def _localize(self, here) -> None:
        """VLAD shortlist (whole album + near the last position), then RANSAC inliers decide."""
        sims = self.db @ self.vlad.vector(here[1])
        cands = [int(c) for c in np.argsort(-sims)[:LOC_VLAD_GLOBAL]]
        near: set[int] = set()
        if self.current is not None:
            near = set(nx.single_source_shortest_path_length(self.ugraph, self.current, cutoff=WINDOW_HOPS))
            near_list = list(near)
            cands += [near_list[i] for i in np.argsort(-sims[near_list])[:LOC_VLAD_LOCAL]]
            cands += [n for n in self.path[1:LOOKAHEAD + 2]]
        ahead = set(self.path[1:LOOKAHEAD + 3])
        raw, scored = {}, {}
        for c in dict.fromkeys(cands):
            raw[c] = len(match_points(here, self._feat(c))[0])
            scored[c] = raw[c] + (LOC_NEAR_BONUS if c in near else 0) + (PATH_BONUS_INLIERS if c in ahead else 0)
        local = [c for c in scored if c in near]
        best_local = max(local, key=scored.get) if local else None
        best_any = max(scored, key=scored.get)
        if self.current is None:
            self.current, self.score, self.lost = best_any, raw[best_any], 0
            return
        if best_local is not None and raw[best_local] >= LOC_MIN_INLIERS:
            # trust the neighbourhood (repeated wallpaper makes far look-alikes common); jump only
            # if a far place keeps winning clearly, several steps in a row, in the same area
            far_wins = best_any not in near and raw[best_any] > raw[best_local] + 20
            same_area = self.jump_to is not None and best_any in self.ugraph and \
                nx.has_path(self.ugraph, best_any, self.jump_to) and \
                nx.shortest_path_length(self.ugraph, best_any, self.jump_to) <= WINDOW_HOPS
            self.jump_votes = (self.jump_votes + 1 if same_area else 1) if far_wins else 0
            self.jump_to = best_any if far_wins else None
            pick = best_any if self.jump_votes >= JUMP_PATIENCE else best_local
            self.current, self.score, self.lost = pick, raw[pick], 0
            if pick == best_any:
                self.jump_votes, self.jump_to = 0, None
        elif raw[best_any] >= LOC_MIN_INLIERS + 10:
            self.current, self.score, self.lost = best_any, raw[best_any], 0   # lost locally: re-localize
        else:
            self.score = raw[best_any]
            self.lost += 1

    def finish(self, result: Result | None) -> None:
        pass

    def hud(self) -> list[str]:
        if self.current is None:
            return []
        return [f"node {self.current} ({self.score} inliers) -> goal {self.goal}   path {max(0, len(self.path) - 1)} hops",
                self.note]


def default_K() -> np.ndarray:
    """A sensible pinhole for 320x240 until setup() provides the real intrinsics."""
    return np.array([[160.0, 0, 160.0], [0, 160.0, 120.0], [0, 0, 1]])


if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data directory")
    args = parser.parse_args()
    data = cli.exploration_data(args, args.data)
    run(MyAgent(data), cli.challenge(args), **cli.run_options(args))
