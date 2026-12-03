import os, json, sqlite3, numpy as np
from PIL import Image, ImageOps
HERE = os.path.dirname(os.path.abspath(__file__))
# Local settings live in config.json (gitignored; see config.example.json). MEDIA_ROOT env overrides "root".
CONFIG = json.load(open(os.path.join(HERE, "config.json"))) if os.path.exists(os.path.join(HERE, "config.json")) else {}
ROOT = os.environ.get("MEDIA_ROOT") or CONFIG.get("root") or "/media"
META = os.path.join(HERE, "meta.db")
THUMBS = os.path.join(HERE, "thumbs")
try:
    import pillow_heif; pillow_heif.register_heif_opener()
except Exception: pass

def meta():
    return sqlite3.connect(META)

def load_image(path, max_side=768):
    im = Image.open(path)
    im.draft("RGB", (max_side * 2, max_side * 2))  # fast JPEG downscale on decode
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((max_side, max_side))
    return im

def emb_db(name):
    db = sqlite3.connect(os.path.join(HERE, f"emb_{name}.db"), timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS emb (id INTEGER PRIMARY KEY, vec BLOB)")
    return db

def load_matrix(name):
    db = emb_db(name)
    rows = db.execute("SELECT id, vec FROM emb ORDER BY id").fetchall()
    if not rows: return np.zeros(0, dtype=np.int64), np.zeros((0, 1), dtype=np.float32)
    ids = np.array([r[0] for r in rows], dtype=np.int64)
    mat = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
    return ids, mat
