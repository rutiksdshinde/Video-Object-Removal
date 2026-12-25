"""Honesty Map (was this pixel ever visible?) and problem-frame finder."""
import cv2, numpy as np
import engine

def features(gray, mask, orb):
    return orb.detectAndCompute(gray, (mask == 0).astype(np.uint8) * 255)

def align(src, dst, matcher):
    """Homography from src frame to dst frame using background points only."""
    (k1, d1), (k2, d2) = src, dst
    if d1 is None or d2 is None:
        return np.eye(3) if not k1 and not k2 else None   # plain background: assume still camera
    m = matcher.match(d1, d2)
    if len(m) < 8:
        return None
    a = np.float32([k1[x.queryIdx].pt for x in m])
    b = np.float32([k2[x.trainIdx].pt for x in m])
    H, ok = cv2.findHomography(a, b, cv2.RANSAC, 3)
    return H if H is not None and ok.sum() >= 8 else None

def analyze(d, info):
    n, W, H = info["frames"], info["width"], info["height"]
    mask = lambda i: cv2.imread(f"{d}/masks/{i:05d}.png", 0)
    final = lambda i: cv2.imread(f"{d}/final/{i:05d}.png")
    gray = lambda i: cv2.cvtColor(cv2.imread(f"{d}/frames/{i:05d}.png"), cv2.COLOR_BGR2GRAY)
    orb, matcher = cv2.ORB_create(1000), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    refs = sorted(set(np.linspace(0, n - 1, min(n, 24)).astype(int)))
    ref = {j: (mask(j), features(gray(j), mask(j), orb)) for j in refs}
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    real = total = 0
    areas, flicker, prev, prev_gray = [], [], None, None
    engine.shutil.rmtree(f"{d}/honesty", ignore_errors=True)
    engine.os.makedirs(f"{d}/honesty")
    for i in range(n):
        m, img, g = mask(i), final(i), gray(i)
        hole = m > 0
        seen = np.zeros((H, W), bool)
        here = features(g, m, orb)
        for j, (mj, fj) in ref.items():
            T = None if j == i else align(fj, here, matcher)
            if T is not None:
                seen |= cv2.warpPerspective(255 - mj, T, (W, H), flags=cv2.INTER_NEAREST) == 255
        real += int((hole & seen).sum())
        total += int(hole.sum())
        view = img.copy()
        for area, colour in ((hole & seen, (90, 200, 40)), (hole & ~seen, (0, 140, 255))):
            view[area] = (0.45 * view[area] + 0.55 * np.array(colour)).astype(np.uint8)
        cv2.imwrite(f"{d}/honesty/{i:05d}.png", view)
        areas.append(int(hole.sum()))
        now = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        diff = 0.0
        if prev is not None and hole.any():
            f = flow.calc(now, prev_gray, None)
            warped = cv2.remap(prev, xx + f[..., 0], yy + f[..., 1], cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            diff = float(np.abs(warped.astype(np.float32) - img)[hole].mean())
        flicker.append(diff)
        prev, prev_gray = img, now
    med = float(np.median(flicker))
    limit = max(6.0, med + 4 * float(np.median(np.abs(np.array(flicker) - med))))
    issues = []
    for i in range(n):
        before = areas[i - 1] if i else areas[i]
        if before and not areas[i]:
            issues.append({"frame": i, "reason": "object lost"})
        elif before and abs(areas[i] - before) > 0.35 * before:
            issues.append({"frame": i, "reason": "mask jumped"})
        elif flicker[i] > limit:
            issues.append({"frame": i, "reason": "flicker"})
    engine.ff("-framerate", str(info["fps"]), "-i", f"{d}/honesty/%05d.png",
              "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
              "-movflags", "+faststart", f"{d}/honesty.mp4")
    return {"real": round(100 * real / total) if total else None, "issues": issues[:12]}
