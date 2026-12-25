"""CPU background filling: borrow hidden pixels from other frames, then fill the rest."""
import cv2, numpy as np
import insight

def fill(d, info, progress):
    n, W, H = info["frames"], info["width"], info["height"]
    frame = lambda i: cv2.imread(f"{d}/frames/{i:05d}.png")
    masks = [cv2.imread(f"{d}/masks/{i:05d}.png", 0) for i in range(n)]
    orb, matcher = cv2.ORB_create(1500), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    feats = [insight.features(cv2.cvtColor(frame(i), cv2.COLOR_BGR2GRAY), masks[i], orb) for i in range(n)]
    refs = sorted(set(np.linspace(0, n - 1, min(n, 20)).astype(int)))
    cache = {j: frame(j) for j in refs}
    insight.engine.os.makedirs(f"{d}/lite", exist_ok=True)
    out = []
    for i in range(n):
        img, hole = frame(i), masks[i] > 0
        ys, xs = np.nonzero(hole)
        stack = np.full((5, len(ys), 3), np.nan, np.float32)   # up to 5 samples per pixel
        count = np.zeros(len(ys), int)
        for j in sorted(refs, key=lambda j: abs(j - i)):
            if j == i or not len(ys) or (count >= 3).mean() > 0.97:
                continue
            T = insight.align(feats[j], feats[i], matcher)
            if T is None:
                continue
            warped = cv2.warpPerspective(cache[j], T, (W, H))
            clear = cv2.warpPerspective(255 - masks[j], T, (W, H), flags=cv2.INTER_NEAREST) == 255
            # trust a borrowed pixel only where this frame matches the current one nearby
            known = (clear & ~hole).astype(np.float32)
            diff = np.abs(warped.astype(np.float32) - img).mean(axis=2) * known
            weight = cv2.GaussianBlur(known, (0, 0), 9)
            local = cv2.GaussianBlur(diff, (0, 0), 9) / np.maximum(weight, 1e-6)
            good = clear & (weight > 0.02) & (local < 22)
            use = np.nonzero(good[ys, xs] & (count < 5))[0]
            stack[count[use], use] = warped[ys[use], xs[use]]
            count[use] += 1
        found = count > 0
        result = img.copy()
        if found.any():
            result[ys[found], xs[found]] = np.nanmedian(stack[:, found], axis=0)
        rest = np.zeros((H, W), np.uint8)
        rest[ys[~found], xs[~found]] = 255
        if rest.any():
            result = cv2.inpaint(result, rest, 5, cv2.INPAINT_TELEA)
        path = f"{d}/lite/{i:05d}.png"
        cv2.imwrite(path, result)
        out.append(path)
        progress(45 + 30 * (i + 1) / n, "Rebuilding the background (CPU)")
    return out
