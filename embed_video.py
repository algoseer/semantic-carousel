"""Embed video keyframes with SigLIP2 -> emb_vsiglip.db (vframes: one row per frame, with timestamp).
One frame every VSTEP seconds (default 5; long videos are capped at MAXF frames). Resumable per video.
Env: THREADS (torch), VSTEP, MAXF, LIMIT (only first N pending videos, for timing tests)."""
import os, io, math, queue, sqlite3, subprocess, threading, time
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from common import meta, ROOT, HERE
torch.set_num_threads(int(os.environ.get("THREADS", 6)))
from transformers import AutoModel, AutoProcessor
STEP, MAXF = float(os.environ.get("VSTEP", 5)), int(os.environ.get("MAXF", 120))
NAME = "google/siglip2-base-patch16-224"
VT = os.path.join(HERE, "vthumbs"); os.makedirs(VT, exist_ok=True)
vdb = sqlite3.connect(os.path.join(HERE, "emb_vsiglip.db"), timeout=60)
vdb.execute("CREATE TABLE IF NOT EXISTS vframes (fid INTEGER PRIMARY KEY AUTOINCREMENT, vid INTEGER, t REAL, vec BLOB)")
vdb.execute("CREATE TABLE IF NOT EXISTS vdone (vid INTEGER PRIMARY KEY, nframes INTEGER)")
vdb.execute("CREATE INDEX IF NOT EXISTS vf_vid ON vframes(vid)")
done = {r[0] for r in vdb.execute("SELECT vid FROM vdone")}
todo = [r for r in meta().execute("SELECT id, path, duration FROM videos WHERE failed=0 ORDER BY id") if r[0] not in done]
if os.environ.get("LIMIT"): todo = todo[:int(os.environ["LIMIT"])]
model = AutoModel.from_pretrained(NAME).eval(); proc = AutoProcessor.from_pretrained(NAME)
SCALE = "scale='if(gt(iw,ih),min(768,iw),-2)':'if(gt(iw,ih),-2,min(768,ih))'"

def stamps(d):
    if d <= STEP: return [max(d / 2, 0.0)]
    step = max(STEP, d / MAXF); n = math.ceil(d / step)
    return [min((k + 0.5) * step, d - 0.1) for k in range(n)]
def grab(path, t):
    try:
        out = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1", "-vf", SCALE,
                              "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "3", "pipe:1"], capture_output=True, timeout=180).stdout
        return Image.open(io.BytesIO(out)).convert("RGB") if out else None
    except Exception: return None

Q = queue.Queue(maxsize=3)
def producer():                                   # extraction overlaps with embedding of the previous video
    with ThreadPoolExecutor(3) as ex:
        for vid, rel, d in todo:
            ts = stamps(d); path = os.path.join(ROOT, rel)
            frames = [(t, im) for t, im in zip(ts, ex.map(lambda t: grab(path, t), ts)) if im is not None]
            Q.put((vid, frames))
    Q.put(None)
threading.Thread(target=producer, daemon=True).start()

t0 = time.time(); nv = nf = 0
while (item := Q.get()) is not None:
    vid, frames = item; nv += 1
    if frames:
        vecs = []
        for i in range(0, len(frames), 16):
            with torch.no_grad():
                f = model.get_image_features(**proc(images=[im for _, im in frames[i:i + 16]], return_tensors="pt"))
            f = getattr(f, "pooler_output", f); vecs.append(torch.nn.functional.normalize(f, dim=-1).numpy().astype(np.float32))
        vecs = np.concatenate(vecs)
        for (t, im), v in zip(frames, vecs):
            cur = vdb.execute("INSERT INTO vframes (vid, t, vec) VALUES (?,?,?)", (vid, float(t), v.tobytes()))
            th = im.copy(); th.thumbnail((256, 256)); th.save(os.path.join(VT, f"{cur.lastrowid}.jpg"), "JPEG", quality=80)
    vdb.execute("INSERT OR REPLACE INTO vdone VALUES (?,?)", (vid, len(frames))); vdb.commit()
    nf += len(frames)
    if nv % 10 == 0 or nv == len(todo):
        el = time.time() - t0
        print(f"video {nv}/{len(todo)}  {nf} frames  {el/max(nf,1):.2f}s/frame  eta {(len(todo)-nv)*el/nv/3600:.2f}h", flush=True)
print("video indexing finished", nv, "videos", nf, "frames", f"{time.time()-t0:.0f}s")
