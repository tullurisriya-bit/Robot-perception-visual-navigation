"""Occupancy-grid SLAM over the exploration frames with the particle filter.

Replays every exploration drive in order. Each frame: move the particles by the measured
odometry (+ noise), score them against the wall map built so far (scan -> likelihood field),
take the best estimate, then add this frame's wall / opening evidence to the map.
Walls never seen yet still count as 'possible walls on the grid lines' (Manhattan prior), so in
new areas the filter snaps to the grid like before; in known areas it locks onto the real walls.
"""
import numpy as np
import gridmap as G
import plan as PL
import pf as PF


def _field_passages(wall, cross):
    out = {}
    for e in set(wall) | set(cross):
        w, c = wall.get(e, 0), cross.get(e, 0)
        if w >= 3 and w >= 2 * c:
            out[e] = False
        elif c >= 2 and c >= 2 * w:
            out[e] = True
    return out


def _add(acc, new):
    for k, v in new.items():
        acc[k] = acc.get(k, 0) + v


def slam(scans, heads, drive, odo, X_init, labels=None, uniform_unmeasured=True, n_particles=300, rebuild_every=8, log=print, seed=0,
         fixed_map=None):
    """returns poses (n, 3). fixed_map=(wall, cross): localize only (second pass)."""
    n = len(drive)
    X = np.zeros((n, 3))
    lo, hi = X_init[:, :2].min(0) - 1.0, X_init[:, :2].max(0) + 1.0
    ext = ((lo[0], hi[0]), (lo[1], hi[1]))
    wall, cross = ({}, {}) if fixed_map is None else (dict(fixed_map[0]), dict(fixed_map[1]))
    pf = PF.ParticleFilter(_field_passages(wall, cross), ext, n=n_particles, seed=seed)
    since = 0; switch = 0; d = np.zeros(3)
    rng = np.random.default_rng(seed)
    for i in range(n):
        new_drive = i == 0 or drive[i] != drive[i - 1]
        if new_drive:
            h0 = heads[i]
            pf.init(np.array([0.0, 0.0, G.W90(h0) if h0 is not None else 0.0]), sxy=0.02, sth=np.radians(2))
        else:
            o = odo[i - 1]
            flag = 1 if (o is not None and len(o) > 4 and o[4] == 1) else (0 if o is not None and len(o) > 4 and o[4] == 0 else -1)
            P = pf.P; N = pf.n
            lab = labels[i - 1] if labels is not None else "FORWARD"
            if flag == 0 and lab in ("LEFT", "RIGHT"):      # turning: the measured rotation is fine
                flag = 1
            if not uniform_unmeasured and o is not None and len(o) >= 3 and flag == 0:
                flag = 1
            if flag == 1:                                   # measured step: trust it
                d = np.array(o[:3], float)
                sd = 0.008 + 0.25 * np.hypot(d[0], d[1])
                sth = np.radians(1.0) + 0.1 * abs(d[2])
                dx = d[0] + rng.normal(0, sd, N); dy = d[1] + rng.normal(0, sd, N)
            else:                                           # step not measured: anything from 0 to a full step forward
                d = np.array([0.08, 0.0, o[2] if flag == 0 else 0.0], float)
                sth = np.radians(3) if flag == 0 else np.radians(20)
                dx = rng.uniform(-0.01, 0.18, N); dy = rng.normal(0, 0.01, N)
            c, s = np.cos(P[:, 2]), np.sin(P[:, 2])
            P[:, 0] += c * dx - s * dy
            P[:, 1] += s * dx + c * dy
            P[:, 2] += d[2] + rng.normal(0, sth, N)
        h = heads[i]
        pf.update(scans[i], h, max_range=1.5)
        est, mass = pf.estimate()
        if not new_drive:
            # temporal consistency: stay with the cluster where odometry says we are unless the
            # other place is clearly better several frames in a row
            pred = G.compose(X[i - 1], d)
            if np.hypot(*(est[:2] - pred[:2])) > 0.12:
                ep, mp = pf.cluster(pred[:2], radius=0.12)
                if ep is not None and mp > 0.02 and switch < 4:
                    switch += 1
                    est = ep
                    keep = np.hypot(pf.P[:, 0] - pred[0], pf.P[:, 1] - pred[1]) < 0.12
                    if mass > 3 * mp and keep.sum() > 5:      # focus the filter on our cluster
                        pf.w[~keep] *= 0.1; pf.w /= pf.w.sum()
                else:
                    switch = 0
            else:
                switch = 0
        else:
            switch = 0
        X[i] = est
        if fixed_map is None:
            w1, c1 = PL.edge_evidence(est[None, :], [scans[i]], max_range=1.2)
            _add(wall, w1); _add(cross, c1)
            since += 1
            if since >= rebuild_every:
                pf.field.update(_field_passages(wall, cross))
                since = 0
        if log and i % 500 == 0:
            log(f"slam: frame {i}/{n}")
    return X


def slam_two_pass(scans, heads, drive, odo, X_init, log=print, labels=None):
    X1 = slam(scans, heads, drive, odo, X_init, labels=labels, log=log)
    wall, cross = PL.edge_evidence(X1, scans)
    X2 = slam(scans, heads, drive, odo, X_init, labels=labels, log=log, fixed_map=(wall, cross))
    return X1, X2


def conflict(X, scans):
    """map self-consistency (no ground truth needed): how much wall and see-through evidence
    disagree on the same edges. A wrong trajectory puts walls where other frames looked through."""
    wall, cross = PL.edge_evidence(X, scans)
    num = sum(min(wall.get(e, 0), cross.get(e, 0)) for e in set(wall) | set(cross))
    den = sum(wall.values()) + sum(cross.values())
    return num / max(den, 1)
