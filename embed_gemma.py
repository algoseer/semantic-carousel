import os, sys, time, torch, numpy as np
from common import meta, emb_db, load_image, ROOT
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("google/embeddinggemma-2", model_kwargs={"torch_dtype": torch.float32})
m[0].processor.image_processor.max_soft_tokens = 70
_m = meta()
try:   # if a queue exists, embed only the queued ids, in queue order
    rows = _m.execute("SELECT i.id, i.path FROM gemma_queue q JOIN images i ON i.id = q.id ORDER BY q.ord").fetchall()
except Exception:
    rows = _m.execute("SELECT id, path FROM images ORDER BY id").fetchall()
db = emb_db("gemma")
done = {r[0] for r in db.execute("SELECT id FROM emb")}
todo = [r for r in rows if r[0] not in done]
print(f"gemma: {len(done)} done, {len(todo)} to go", flush=True)
t0 = time.time(); n = 0
for i, p in todo:
    try:
        v = m.encode({"image": load_image(os.path.join(ROOT, p))}, truncate_dim=256, normalize_embeddings=True).astype(np.float32)
    except Exception as e:
        print("skip", p, str(e)[:80], flush=True); continue
    db.execute("INSERT OR REPLACE INTO emb VALUES (?,?)", (i, v.tobytes())); n += 1
    if n % 20 == 0:
        db.commit(); el = time.time() - t0
        print(f"gemma {len(done)+n}/{len(rows)}  {el/n:.2f}s/img  eta {(len(todo)-n)*el/n/3600:.1f}h", flush=True)
db.commit(); print("gemma finished")
