"""Fast tracking: SAM 2 on every 3rd frame, optical flow for the frames between."""
import cv2, numpy as np
import engine

STEP = 3

def keyframes(n, clicked):
    return sorted(set(range(0, n, STEP)) | set(clicked) | {n - 1})

def in_between(d, n, keys, key_masks, dilate, progress):
    gray = lambda i: cv2.imread(f"{d}/work/{i:05d}.jpg", 0)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1,) * 2)
    engine.shutil.rmtree(f"{d}/masks", ignore_errors=True)
    engine.os.makedirs(f"{d}/masks")
    for i in range(n):
        if i in key_masks:
            m = key_masks[i]
        else:
            g = gray(i)
            h, w = g.shape
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            m = np.zeros((h, w), np.uint8)
            near = (max(x for x in keys if x < i), min(x for x in keys if x > i))
            for a in near:                      # union of both neighbours, so no part is missed
                f = flow.calc(g, gray(a), None)
                m |= cv2.remap(key_masks[a], xx + f[..., 0], yy + f[..., 1], cv2.INTER_NEAREST)
        cv2.imwrite(f"{d}/masks/{i:05d}.png", cv2.dilate(m, k))
        progress(35 + 5 * (i + 1) / n, "Filling in the in-between masks")

def track(points, d, dilate, progress):
    n = len(engine.glob.glob(f"{d}/work/*.jpg"))
    keys = keyframes(n, [p["f"] for p in points])
    folder = f"{d}/keys"
    engine.shutil.rmtree(folder, ignore_errors=True)
    engine.os.makedirs(folder)
    for new, old in enumerate(keys):
        engine.shutil.copy(f"{d}/work/{old:05d}.jpg", f"{folder}/{new:05d}.jpg")
    state = engine.new_state(d, "keys")
    moved = [{**p, "f": keys.index(p["f"])} for p in points]
    engine.add_points(state, moved)
    first = min(p["f"] for p in moved)
    key_masks = {}
    for reverse in (False, True):
        for i, _, logits in engine.predictor().propagate_in_video(state, start_frame_idx=first, reverse=reverse):
            key_masks[keys[i]] = (logits[0, 0] > 0).cpu().numpy().astype(np.uint8) * 255
            progress(5 + 30 * len(key_masks) / len(keys), "Tracking the object (fast)")
    for i in keys:
        if i not in key_masks:
            key_masks[i] = np.zeros(cv2.imread(f"{d}/work/{i:05d}.jpg", 0).shape, np.uint8)
    in_between(d, n, keys, key_masks, dilate, progress)
