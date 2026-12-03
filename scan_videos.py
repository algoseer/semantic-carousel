"""Scan ROOT for videos into meta.db (table `videos`): path, folder, size, mtime, duration, codec."""
import os, json, sqlite3, subprocess
from concurrent.futures import ThreadPoolExecutor
from common import ROOT, META
VEXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm", ".mts", ".m2ts", ".3gp", ".wmv", ".mpg", ".mpeg"}
SKIP = {"$RECYCLE.BIN", "System Volume Information"}
db = sqlite3.connect(META)
db.execute("""CREATE TABLE IF NOT EXISTS videos (id INTEGER PRIMARY KEY, path TEXT UNIQUE, folder TEXT, size INTEGER,
              mtime REAL, duration REAL, codec TEXT, failed INTEGER DEFAULT 0)""")
have = {r[0] for r in db.execute("SELECT path FROM videos")}
new = []
for dp, dn, fn in os.walk(ROOT):
    dn[:] = [d for d in dn if d not in SKIP and not d.startswith(".")]
    for f in fn:
        if f.startswith(".") or os.path.splitext(f)[1].lower() not in VEXT: continue
        rel = os.path.relpath(os.path.join(dp, f), ROOT)
        if rel not in have: new.append(rel)
new.sort()
def probe(rel):
    try:
        o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name:format=duration",
                            "-of", "json", os.path.join(ROOT, rel)], capture_output=True, timeout=60).stdout
        j = json.loads(o); return float(j["format"]["duration"]), j["streams"][0]["codec_name"]
    except Exception: return None, None
with ThreadPoolExecutor(4) as ex: res = list(ex.map(probe, new))
nxt = (db.execute("SELECT MAX(id) FROM videos").fetchone()[0] or -1) + 1
for k, (rel, (d, c)) in enumerate(zip(new, res)):
    st = os.stat(os.path.join(ROOT, rel))
    db.execute("INSERT INTO videos VALUES (?,?,?,?,?,?,?,?)", (nxt + k, rel, os.path.dirname(rel), st.st_size, st.st_mtime, d, c, 0 if d else 1))
db.commit()
n, bad, h = db.execute("SELECT COUNT(*), SUM(failed), COALESCE(SUM(duration),0)/3600 FROM videos").fetchone()
print(f"added {len(new)}; total {n} videos, {bad} unreadable, {h:.1f} h")
print(db.execute("SELECT codec, COUNT(*) FROM videos GROUP BY codec ORDER BY 2 DESC").fetchall())
