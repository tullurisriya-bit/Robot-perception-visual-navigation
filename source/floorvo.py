"""Floor-plane visual odometry: metric 2D motion between two images from matched floor points."""
import numpy as np, cv2
FX, FY, CX, CY, CAM_H = 92.0, 92.0, 160.0, 120.0, 0.15
KZ, V_OFF = 19.44, 0.10      # calibrated: ground depth z = KZ / (v - CY + V_OFF)
FLOOR_V0 = 128
_sift = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.015)
_bf = cv2.BFMatcher(cv2.NORM_L2)

def floor_feats(img):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray); mask[FLOOR_V0:, :] = 255
    kp, des = _sift.detectAndCompute(gray, mask)
    if des is None: return np.zeros((0, 2), np.float32), None
    uv = np.float32([k.pt for k in kp])
    return uv, des

def ground(uv):
    """pixel -> robot-frame ground point (x forward, y left), metres"""
    z = KZ / (uv[:, 1] - CY + V_OFF)
    x_right = (uv[:, 0] - CX) * z / FX
    return np.stack([z, -x_right], 1)

def rigid2d(a, b, iters=300, thr=0.01, rng=np.random.default_rng(0)):
    """RANSAC rigid transform b ≈ R a + t (2D). returns (dx, dy, dth), inliers"""
    n = len(a)
    if n < 3: return None, 0
    best = None
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        va, vb = a[j] - a[i], b[j] - b[i]
        if np.linalg.norm(va) < 0.02: continue
        th = np.arctan2(vb[1], vb[0]) - np.arctan2(va[1], va[0])
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        t = b[i] - R @ a[i]
        err = np.linalg.norm(b - (a @ R.T + t), axis=1)
        inl = err < thr
        if best is None or inl.sum() > best.sum(): best = inl
    if best is None or best.sum() < 3: return None, 0
    # refine (Kabsch) on inliers
    A, B = a[best], b[best]; ma, mb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    R = (U @ Vt).T
    if np.linalg.det(R) < 0: Vt[-1] *= -1; R = (U @ Vt).T
    t = mb - R @ ma
    return (t, np.arctan2(R[1, 0], R[0, 0])), int(best.sum())

def motion(fa, fb):
    """pose of camera B in camera A's robot frame: (dx, dy, dth). From matched floor points:
    a point p_a (in A) = T_ab p_b (in B)."""
    (uva, da), (uvb, db) = fa, fb
    if da is None or db is None or len(da) < 5 or len(db) < 5: return None, 0
    m = _bf.knnMatch(db, da, k=2)
    good = [x for x, y in (p for p in m if len(p) == 2) if x.distance < 0.8 * y.distance]
    if len(good) < 5: return None, 0
    gb = ground(uvb[[g.queryIdx for g in good]]); ga = ground(uva[[g.trainIdx for g in good]])
    res, n = rigid2d(gb, ga)        # ga = R gb + t  -> pose of B in A = (t, th)
    if res is None: return None, 0
    t, th = res
    return (float(t[0]), float(t[1]), float(th)), n

THETAS = np.radians(np.arange(-40, 40.01, 0.1))

def arc_fit(b, a, thr=0.008):
    """Robot motion model: turn by th and move s along the chord direction th/2 (no sideways
    slip). Find (s, th) with a ≈ R(th) b + s u(th/2) using a vote over th; returns (dx,dy,th), inl"""
    if len(a) < 2: return None, 0
    c, s_ = np.cos(THETAS)[:, None], np.sin(THETAS)[:, None]
    rbx = c * b[None, :, 0] - s_ * b[None, :, 1]; rby = s_ * b[None, :, 0] + c * b[None, :, 1]
    rx, ry = a[None, :, 0] - rbx, a[None, :, 1] - rby                    # (T, N)
    ux, uy = np.cos(THETAS / 2)[:, None], np.sin(THETAS / 2)[:, None]
    along = rx * ux + ry * uy; perp = -rx * uy + ry * ux
    med = np.median(along, axis=1, keepdims=True)
    inl = (np.abs(perp) < thr) & (np.abs(along - med) < thr)
    score = inl.sum(1) + 1e-3 * -np.abs(THETAS)                              # tie-break small turns
    k = int(np.argmax(score))
    if inl[k].sum() < 2: return None, 0
    sk = float(np.mean(along[k][inl[k]])); th = float(THETAS[k])
    return (sk * np.cos(th / 2), sk * np.sin(th / 2), th), int(inl[k].sum())

def motion_arc(fa, fb):
    (uva, da), (uvb, db) = fa, fb
    if da is None or db is None or len(da) < 3 or len(db) < 3: return None, 0
    m = _bf.knnMatch(db, da, k=2)
    good = [x for x, y in (p for p in m if len(p) == 2) if x.distance < 0.8 * y.distance]
    if len(good) < 2: return None, 0
    gb = ground(uvb[[g.queryIdx for g in good]]); ga = ground(uva[[g.trainIdx for g in good]])
    return arc_fit(gb, ga)

def step_length(fa, fb, th, thr=0.008):
    """Given the turn th (known from wall directions), the distance moved along the chord th/2,
    from matched floor/wall-bottom points: a ≈ R(th) b + s u(th/2). Returns (s, n_inliers)."""
    (uva, da), (uvb, db) = fa, fb
    if da is None or db is None or len(da) < 2 or len(db) < 2: return None, 0
    m = _bf.knnMatch(db, da, k=2)
    good = [x for x, y in (p for p in m if len(p) == 2) if x.distance < 0.8 * y.distance]
    if len(good) < 2: return None, 0
    b = ground(uvb[[g.queryIdx for g in good]]); a = ground(uva[[g.trainIdx for g in good]])
    c, s_ = np.cos(th), np.sin(th)
    r = a - np.stack([c * b[:, 0] - s_ * b[:, 1], s_ * b[:, 0] + c * b[:, 1]], 1)
    u = np.array([np.cos(th / 2), np.sin(th / 2)])
    along = r @ u; perp = r @ np.array([-u[1], u[0]])
    ok = np.abs(perp) < 3 * thr
    if ok.sum() < 2: return None, 0
    cand = along[ok]
    # densest cluster of 'along' values
    best = max(cand, key=lambda v: (np.abs(cand - v) < thr).sum())
    inl = np.abs(cand - best) < thr
    return float(cand[inl].mean()), int(inl.sum())

_sift_all = cv2.SIFT_create(nfeatures=800)
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])

def all_feats(img):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kp, des = _sift_all.detectAndCompute(gray, None)
    return np.float32([k.pt for k in kp]).reshape(-1, 2), des

def turn_homography(fa, fb):
    """yaw of B relative to A (rad, + = left) from a homography over all features (rotation part)."""
    (pa, da), (pb, db) = fa, fb
    if da is None or db is None or len(da) < 8 or len(db) < 8: return None
    m = _bf.knnMatch(da, db, k=2)
    good = [x for x, y in (p for p in m if len(p) == 2) if x.distance < 0.8 * y.distance]
    if len(good) < 8: return None
    p1 = pa[[g.queryIdx for g in good]]; p2 = pb[[g.trainIdx for g in good]]
    Hm, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
    if Hm is None or mask.sum() < 8: return None
    M = np.linalg.inv(K) @ Hm @ K
    U, _, Vt = np.linalg.svd(M); R = U @ Vt
    if np.linalg.det(R) < 0: R = -R
    return float(np.arctan2(R[0, 2], R[2, 2]))
