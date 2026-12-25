import os, shutil, threading, traceback, uuid, webbrowser
import cv2, numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import engine, fast, insight

app = FastAPI()
JOBS, LOCK = {}, threading.Lock()
WORK = f"{engine.ROOT}/workspace"

def job(j):
    if j not in JOBS:
        raise HTTPException(404, "Session expired. Upload the video again.")
    return JOBS[j]

def state(x):
    if x.get("state") is None:
        for other in JOBS.values():
            other["state"] = None            # keep only one video in GPU memory
        x["state"] = engine.new_state(x["dir"])
    return x["state"]

@app.get("/api/info")
def info():
    try:
        name, vram = engine.gpu()
    except Exception:
        name, vram = None, 0
    return {"gpu": name, "vram": round(vram, 1), "max": engine.max_frames()}

@app.post("/api/upload")
def upload(file: UploadFile = File(...), denoise: bool = Form(False)):
    j = uuid.uuid4().hex[:10]
    d = f"{WORK}/{j}"
    os.makedirs(d)
    src = f"{d}/input{os.path.splitext(file.filename or '')[1].lower() or '.mp4'}"
    with open(src, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        meta = engine.prepare(src, d, denoise)
    except Exception as e:
        raise HTTPException(400, f"Could not read this video: {e}")
    JOBS[j] = {"dir": d, "src": src, "info": meta, "progress": 0, "stage": "", "status": "ready"}
    return {"job": j, "max": engine.max_frames(), **meta}

@app.get("/api/frame/{j}/{i}")
def frame(j: str, i: int):
    return FileResponse(f"{job(j)['dir']}/work/{i:05d}.jpg")

@app.post("/api/mask/{j}/{i}")
def mask(j: str, i: int, points: list = Body(...)):
    x = job(j)
    if not LOCK.acquire(blocking=False):
        raise HTTPException(409, "Please wait for the current task to finish.")
    try:
        img = cv2.imread(f"{x['dir']}/work/{i:05d}.jpg")
        m = engine.add_points(state(x), points).get(i) if points else None
        if m is not None:
            img[m] = (0.45 * img[m] + 0.55 * np.array([120, 60, 255])).astype(np.uint8)
            edges = cv2.findContours(m.astype(np.uint8), 0, 2)[0]
            cv2.drawContours(img, edges, -1, (255, 255, 255), 2)
        return Response(cv2.imencode(".jpg", img)[1].tobytes(), media_type="image/jpeg")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, str(e))
    finally:
        LOCK.release()

def work(x, points, opts):
    def progress(p, stage):
        x.update(progress=int(p), stage=stage)
    try:
        progress(3, "Loading the AI model")
        d = x["dir"]
        if opts.get("fast"):
            x["state"] = None
            fast.track(points, d, int(opts["dilate"]), progress)
        else:
            engine.track(state(x), points, d, int(opts["dilate"]), progress)
        x["state"] = None
        filled = engine.inpaint(d, x["info"], progress)
        engine.composite(d, x["info"], filled, opts, progress)
        progress(96, "Adding the original audio")
        engine.export(d, x["src"], x["info"])
        progress(98, "Building the Honesty Map")
        try:
            x["insight"] = insight.analyze(d, x["info"])
        except Exception:
            traceback.print_exc()           # the finished video is still usable
            x["insight"] = None
        x.update(status="done", progress=100, stage="Done")
    except Exception as e:
        traceback.print_exc()
        x.update(status="error", stage=str(e))
    finally:
        LOCK.release()

@app.post("/api/run/{j}")
def run(j: str, body: dict = Body(...)):
    x = job(j)
    if not any(p["l"] == 1 for p in body["points"]):
        raise HTTPException(400, "Click the object you want to remove first.")
    if not LOCK.acquire(blocking=False):
        raise HTTPException(409, "Another task is running.")
    x.update(status="running", progress=1, stage="Starting")
    threading.Thread(target=work, args=(x, body["points"], body["options"]), daemon=True).start()
    return {"ok": True}

@app.get("/api/status/{j}")
def status(j: str):
    x = job(j)
    return {k: x.get(k) for k in ("status", "progress", "stage", "insight")}

@app.get("/api/video/{j}/{which}")
def video(j: str, which: str):
    x = job(j)
    path = x["src"] if which == "input" else f"{x['dir']}/{'honesty' if which == 'honesty' else 'output'}.mp4"
    return FileResponse(path, filename=os.path.basename(path))

app.mount("/", StaticFiles(directory=f"{engine.ROOT}/app/static", html=True))

if __name__ == "__main__":
    import uvicorn
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    port = int(os.environ.get("PORT", 7860))
    if not os.environ.get("NO_BROWSER"):
        threading.Timer(2, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
