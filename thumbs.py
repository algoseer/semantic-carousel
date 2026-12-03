import os
from common import meta, THUMBS, ROOT, load_image
os.makedirs(THUMBS, exist_ok=True)
rows = meta().execute("SELECT id, path FROM images").fetchall()
bad = 0
for n, (i, p) in enumerate(rows):
    out = os.path.join(THUMBS, f"{i}.jpg")
    if os.path.exists(out): continue
    try:
        im = load_image(os.path.join(ROOT, p), 256); im.save(out + ".tmp", "JPEG", quality=80); os.replace(out + ".tmp", out)
    except Exception as e:
        bad += 1; print("fail", p, e)
    if n % 500 == 0: print(n, len(rows), flush=True)
print("done, failures:", bad)
