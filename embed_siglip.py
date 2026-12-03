import os, time, torch, numpy as np
from common import meta, emb_db, load_image, ROOT
torch.set_num_threads(int(os.environ.get("THREADS", 2)))
from transformers import AutoModel, AutoProcessor
NAME = "google/siglip2-base-patch16-224"
model = AutoModel.from_pretrained(NAME, torch_dtype=torch.float32).eval()
proc = AutoProcessor.from_pretrained(NAME)
rows = meta().execute("SELECT id, path FROM images ORDER BY id").fetchall()
db = emb_db("siglip")
done = {r[0] for r in db.execute("SELECT id FROM emb")}
todo = [r for r in rows if r[0] not in done]
print(f"siglip: {len(done)} done, {len(todo)} to go", flush=True)
t0 = time.time(); n = 0
for i, p in todo:
    try:
        im = load_image(os.path.join(ROOT, p), 512)
        with torch.no_grad():
            f = model.get_image_features(**proc(images=im, return_tensors="pt"))
        f = getattr(f, "pooler_output", f)
        v = torch.nn.functional.normalize(f, dim=-1)[0].numpy().astype(np.float32)
    except Exception as e:
        print("skip", p, str(e)[:80], flush=True); continue
    db.execute("INSERT OR REPLACE INTO emb VALUES (?,?)", (i, v.tobytes())); n += 1
    if n % 50 == 0:
        db.commit(); el = time.time() - t0
        print(f"siglip {len(done)+n}/{len(rows)}  {el/n:.2f}s/img  eta {(len(todo)-n)*el/n/3600:.1f}h", flush=True)
db.commit(); print("siglip finished")
