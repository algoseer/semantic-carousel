import os, random, sqlite3
from common import ROOT, META
EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".heic", ".bmp", ".tif", ".tiff"}
SKIP = {"$RECYCLE.BIN", "System Volume Information"}
db = sqlite3.connect(META)
have = {r[0] for r in db.execute("SELECT path FROM images")}
nxt = db.execute("SELECT MAX(id) FROM images").fetchone()[0] + 1
new = []
for dp, dn, fn in os.walk(ROOT):
    dn[:] = [d for d in dn if d not in SKIP and not d.startswith(".")]
    for f in fn:
        if f.startswith(".") or os.path.splitext(f)[1].lower() not in EXT: continue
        rel = os.path.relpath(os.path.join(dp, f), ROOT)
        if rel not in have: new.append(rel)
new.sort(); random.Random(7).shuffle(new)   # shuffled so partial progress stays representative
for k, rel in enumerate(new):
    st = os.stat(os.path.join(ROOT, rel))
    db.execute("INSERT INTO images VALUES (?,?,?,?,?)", (nxt + k, rel, os.path.dirname(rel), st.st_size, st.st_mtime))
db.commit()
print(f"existing {len(have)}, added {len(new)}, total {db.execute('SELECT COUNT(*) FROM images').fetchone()[0]}")
