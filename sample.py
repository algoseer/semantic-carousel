import os, random, sqlite3
from collections import defaultdict
from common import ROOT, META
EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".heic", ".bmp", ".tif", ".tiff"}
SKIP = {"$RECYCLE.BIN", "System Volume Information"}
FRAC, SEED = 0.20, 42
by_dir = defaultdict(list)
for dp, dn, fn in os.walk(ROOT):
    dn[:] = [d for d in dn if d not in SKIP and not d.startswith(".")]
    for f in fn:
        if f.startswith(".") or os.path.splitext(f)[1].lower() not in EXT: continue
        by_dir[dp].append(os.path.join(dp, f))
rng = random.Random(SEED)
picked = []
for d in sorted(by_dir):
    files = sorted(by_dir[d])
    k = max(1, round(FRAC * len(files)))
    picked += rng.sample(files, k)
rng.shuffle(picked)  # random order => partial index is still a uniform sample
if os.path.exists(META): os.remove(META)
db = sqlite3.connect(META)
db.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, path TEXT UNIQUE, folder TEXT, size INTEGER, mtime REAL)")
for i, p in enumerate(picked):
    st = os.stat(p)
    db.execute("INSERT INTO images VALUES (?,?,?,?,?)", (i, os.path.relpath(p, ROOT), os.path.relpath(os.path.dirname(p), ROOT), st.st_size, st.st_mtime))
db.commit()
tot = sum(len(v) for v in by_dir.values())
print(f"total images {tot} in {len(by_dir)} dirs; sampled {len(picked)} ({100*len(picked)/tot:.1f}%)")
