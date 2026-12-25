"""Pipeline: frames -> SAM 2 masks -> ProPainter -> composite -> original audio."""
import glob, os, shutil, subprocess, sys
import cv2, numpy as np, imageio_ffmpeg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
_predictor = None

def ff(*a):
    subprocess.run([FFMPEG, "-v", "error", "-y", *a], check=True)

def lite():
    """True when there is no usable NVIDIA GPU: CPU mode."""
    return not gpu()[0]

def max_frames():
    return 90 if lite() else 300

def prepare(video, d, denoise=False):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    for sub in ("frames", "work"):
        shutil.rmtree(f"{d}/{sub}", ignore_errors=True)
        os.makedirs(f"{d}/{sub}")
    base = ["-i", video, "-vf", f"fps={fps}", "-frames:v", str(max_frames()), "-start_number", "0"]
    ff(*base, f"{d}/frames/%05d.png")
    vf = f"fps={fps}" + (",hqdn3d=3:2:4:3" if denoise else "")
    ff("-i", video, "-vf", vf, "-frames:v", str(max_frames()), "-q:v", "1",
       "-start_number", "0", f"{d}/work/%05d.jpg")
    n = len(glob.glob(f"{d}/frames/*.png"))
    if not n:
        raise ValueError("Could not read any frames from this video.")
    h, w = cv2.imread(f"{d}/frames/00000.png").shape[:2]
    return {"fps": fps, "frames": n, "width": w, "height": h}

def gpu():
    import torch
    if os.environ.get("CLEARFRAME_CPU") or not torch.cuda.is_available():
        return None, 0
    p = torch.cuda.get_device_properties(0)
    return p.name, p.total_memory / 1024**3

def predictor():
    global _predictor
    if _predictor is None:
        from sam2.build_sam import build_sam2_video_predictor
        size, name = ("t", "tiny") if lite() else ("b+", "base_plus")
        _predictor = build_sam2_video_predictor(
            f"configs/sam2.1/sam2.1_hiera_{size}.yaml", f"{ROOT}/models/sam2.1_hiera_{name}.pt",
            device="cpu" if lite() else "cuda")
    return _predictor

def new_state(d, folder="work"):
    return predictor().init_state(video_path=f"{d}/{folder}", offload_video_to_cpu=True,
                                  offload_state_to_cpu=True)

def add_points(state, points):
    """points: [{f, x, y, l}]. Returns {frame: boolean mask}."""
    predictor().reset_state(state)
    out = {}
    for f in sorted({p["f"] for p in points}):
        sel = [p for p in points if p["f"] == f]
        _, _, logits = predictor().add_new_points_or_box(
            inference_state=state, frame_idx=f, obj_id=1,
            points=np.array([[p["x"], p["y"]] for p in sel], np.float32),
            labels=np.array([p["l"] for p in sel], np.int32))
        out[f] = (logits[0, 0] > 0).cpu().numpy()
    return out

def track(state, points, d, dilate, progress):
    add_points(state, points)
    first = min(p["f"] for p in points)
    total = len(glob.glob(f"{d}/work/*.jpg"))
    shutil.rmtree(f"{d}/masks", ignore_errors=True)
    os.makedirs(f"{d}/masks")
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1,) * 2)
    done = set()
    for reverse in (False, True):   # reverse covers frames before the first click
        for i, _, logits in predictor().propagate_in_video(state, start_frame_idx=first, reverse=reverse):
            m = (logits[0, 0] > 0).cpu().numpy().astype(np.uint8) * 255
            cv2.imwrite(f"{d}/masks/{i:05d}.png", cv2.dilate(m, k))
            done.add(i)
            progress(5 + 35 * len(done) / total, "Tracking the object")
    for i in range(total):
        if i not in done:
            h, w = cv2.imread(f"{d}/work/{i:05d}.jpg").shape[:2]
            cv2.imwrite(f"{d}/masks/{i:05d}.png", np.zeros((h, w), np.uint8))

def inpaint(d, info, progress):
    if lite():
        import lite as cpu_fill
        return cpu_fill.fill(d, info, progress)
    import torch
    torch.cuda.empty_cache()
    vram = gpu()[1]
    sides = [720, 480, 360, 240]
    start = 720 if vram >= 22 else 480 if vram >= 11 else 360 if vram >= 7 else 240
    W, H = info["width"], info["height"]
    for side in sides[sides.index(start):]:   # retry smaller if it fails
        scale = min(1.0, side / min(W, H))
        w, h = int(W * scale) // 8 * 8, int(H * scale) // 8 * 8
        shutil.rmtree(f"{d}/results", ignore_errors=True)
        progress(45, f"Filling the background at {w}x{h} (slowest step)")
        r = subprocess.run(
            [sys.executable, "inference_propainter.py", "--video", os.path.abspath(f"{d}/work"),
             "--mask", os.path.abspath(f"{d}/masks"), "--output", os.path.abspath(f"{d}/results"),
             "--width", str(w), "--height", str(h), "--fp16", "--save_frames",
             "--mask_dilation", "0", "--subvideo_length", "50" if vram >= 11 else "30",
             "--neighbor_length", "10" if vram >= 7 else "6"],
            cwd=f"{ROOT}/ProPainter")
        out = sorted(glob.glob(f"{d}/results/work/frames/*.png"))
        if r.returncode == 0 and len(out) == info["frames"]:
            return out
    raise RuntimeError("Background filling failed. Check the black window for details.")

def noise_level(img, mask):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    r = np.abs(g - cv2.medianBlur(g, 3))[mask == 0]
    return float(min(np.median(r) * 1.4826, 6)) if r.size else 0.0

def composite(d, info, filled, opts, progress):
    W, H = info["width"], info["height"]
    os.makedirs(f"{d}/final", exist_ok=True)
    flow_engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rng = np.random.default_rng(0)
    prev = prev_gray = prev_mask = None
    for i, path in enumerate(filled):
        orig = cv2.imread(f"{d}/frames/{i:05d}.png")
        mask = cv2.imread(f"{d}/masks/{i:05d}.png", 0)
        new = cv2.resize(cv2.imread(path), (W, H), interpolation=cv2.INTER_LANCZOS4)
        if opts["sharpen"]:
            new = cv2.addWeighted(new, 1.4, cv2.GaussianBlur(new, (0, 0), 1.2), -0.4, 0)
        new = new.astype(np.float32)
        gray = cv2.cvtColor(new.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        if opts["deflicker"] and prev is not None:
            fl = flow_engine.calc(gray, prev_gray, None)
            mx, my = xx + fl[..., 0], yy + fl[..., 1]
            warped = cv2.remap(prev, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            was_filled = cv2.remap(prev_mask, mx, my, cv2.INTER_NEAREST)
            similar = (np.abs(warped - new).mean(axis=2) < 18) & (was_filled > 0)
            a = (0.3 * similar)[..., None]
            new = new * (1 - a) + warped * a
        prev, prev_gray, prev_mask = new.copy(), gray, mask
        if opts["grain"]:
            s = noise_level(orig, mask)
            new += rng.normal(0, s, (H, W, 1)) if s > 0.5 else 0
        a = cv2.GaussianBlur(mask, (0, 0), 3).astype(np.float32)[..., None] / 255
        cv2.imwrite(f"{d}/final/{i:05d}.png", (new * a + orig * (1 - a)).clip(0, 255).astype(np.uint8))
        progress(75 + 20 * (i + 1) / len(filled), "Blending and finishing")

def export(d, video, info):
    out = f"{d}/output.mp4"
    args = ["-framerate", str(info["fps"]), "-i", f"{d}/final/%05d.png", "-i", video,
            "-map", "0:v:0", "-map", "1:a?", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
            "-t", f"{info['frames'] / info['fps']:.3f}", "-movflags", "+faststart"]
    try:
        ff(*args, "-c:a", "copy", out)          # original audio, untouched
    except subprocess.CalledProcessError:       # codec that MP4 cannot hold
        ff(*args, "-c:a", "aac", "-b:a", "256k", out)
    return out
