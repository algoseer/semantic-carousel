import io, os, sqlite3, functools, threading, collections, numpy as np, torch
from urllib.parse import urlencode
from flask import Flask, request, send_file, abort, render_template_string, session, redirect
from PIL import Image, ImageOps
from common import meta, load_matrix, ROOT, THUMBS, emb_db, HERE, CONFIG
torch.set_num_threads(2)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

# ---- private profiles (no password: this is a view filter, not security) ----
# Each profile owns one mobile-backup folder. Logged out = public only; a profile = public + own folder.
# Configure in config.json: {"profiles": {"id": {"label": "Name", "folder": "path/relative/to/root"}}}
PROFILES = {k: (v["label"], v["folder"].strip("/")) for k, v in CONFIG.get("profiles", {}).items()}
CODE = {k: n + 1 for n, k in enumerate(PROFILES)}          # owner code per image: 0 = public
LABEL = {CODE[k]: v[0] for k, v in PROFILES.items()}
_KEY = os.path.join(HERE, ".secret_key")
if not os.path.exists(_KEY):
    with open(_KEY, "w") as f: f.write(os.urandom(32).hex())
    os.chmod(_KEY, 0o600)
app.secret_key = open(_KEY).read().strip()
app.config.update(SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_HTTPONLY=True)

_owner = [None, None]
def owners():
    db = meta(); n = db.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    if _owner[0] != n:
        arr = np.zeros(db.execute("SELECT MAX(id) FROM images").fetchone()[0] + 1, dtype=np.int8)
        for i, fol in db.execute("SELECT id, folder FROM images"):
            for k, (_, pre) in PROFILES.items():
                if fol == pre or fol.startswith(pre + "/"): arr[i] = CODE[k]
        _owner[0], _owner[1] = n, arr
    return _owner[1]
def viewer():
    p = session.get("profile"); return p if p in PROFILES else None
def visible(ids, v):
    o = owners()[ids]; return (o == 0) | (o == CODE.get(v, -1))
def can_see(i, v):
    o = owners(); return 0 <= i < len(o) and (o[i] == 0 or o[i] == CODE.get(v, -1))

@app.after_request
def _nocache(resp):
    if resp.mimetype == "text/html": resp.headers["Cache-Control"] = "no-store"   # pages may contain private results
    return resp
TOPK = 24
SIGLIP = "google/siglip2-base-patch16-224"
_models, _lock = {}, threading.Lock()

# ---- index (reloaded when the embedders add rows) ----
_idx = {}
def index(name):
    n = emb_db(name).execute("SELECT COUNT(*) FROM emb").fetchone()[0]
    c = _idx.get(name)
    if c is None or c[0] != n:
        ids, mat = load_matrix(name); _idx[name] = c = (n, ids, mat)
    return c
def info(ids):
    db = meta(); out = {}
    for i in ids:
        r = db.execute("SELECT path, folder FROM images WHERE id=?", (int(i),)).fetchone()
        out[int(i)] = r
    return out
def total(): return meta().execute("SELECT COUNT(*) FROM images").fetchone()[0]

# ---- models (lazy) ----
def siglip():
    with _lock:
        if "siglip" not in _models:
            from transformers import AutoModel, AutoProcessor
            _models["siglip"] = (AutoModel.from_pretrained(SIGLIP).eval(), AutoProcessor.from_pretrained(SIGLIP))
        return _models["siglip"]
def gemma(full):
    key = "gemma_full" if full else "gemma_text"
    with _lock:
        if key not in _models:
            from sentence_transformers import SentenceTransformer
            kw = {} if full else {"config_kwargs": {"vision_config": None, "audio_config": None}}
            m = SentenceTransformer("google/embeddinggemma-2", model_kwargs={"torch_dtype": torch.float32}, **kw)
            if full: m[0].processor.image_processor.max_soft_tokens = 70
            _models[key] = m
        return _models[key]

def feat(t):
    return getattr(t, "pooler_output", t)
@functools.lru_cache(maxsize=64)                     # image and video searches share one text embedding
def _siglip_text(text):
    m, p = siglip()
    with torch.no_grad():
        f = feat(m.get_text_features(**p(text=[text.lower()], padding="max_length", max_length=64, return_tensors="pt")))
    return torch.nn.functional.normalize(f, dim=-1)[0].numpy().astype(np.float32)
def embed_siglip(text=None, image=None):
    if text is not None: return _siglip_text(text)
    m, p = siglip()
    with torch.no_grad():
        f = feat(m.get_image_features(**p(images=image, return_tensors="pt")))
    return torch.nn.functional.normalize(f, dim=-1)[0].numpy().astype(np.float32)
def embed_gemma(text=None, image=None):
    if text is not None:
        v = gemma(False).encode(text, prompt_name="SearchQuery", truncate_dim=256, normalize_embeddings=True)
    else:
        v = gemma(True).encode({"image": image}, truncate_dim=256, normalize_embeddings=True)
    return np.asarray(v, dtype=np.float32)
EMBED = {"siglip": embed_siglip, "gemma": embed_gemma}

def rank(name, qvec, v, exclude=None):
    n, ids, mat = index(name)
    if len(ids) == 0: return []
    s = mat @ qvec
    s[~visible(ids, v)] = -9                      # private folders of anyone else never enter the ranking
    if exclude is not None: s[ids == exclude] = -9
    k = min(TOPK * 3, len(s)); top = np.argpartition(-s, k - 1)[:k]; top = top[np.argsort(-s[top])]
    return [(int(ids[i]), float(s[i])) for i in top if s[i] > -9]

def fuse(lists):
    sc, raw = {}, {}
    for name, lst in lists.items():
        for r, (i, s) in enumerate(lst):
            sc[i] = sc.get(i, 0) + 1 / (60 + r); raw.setdefault(i, {})[name] = s
    return [(i, v, raw[i]) for i, v in sorted(sc.items(), key=lambda x: -x[1])]

def search(model, text=None, image=None, like=None):
    v = viewer()
    names = ["siglip", "gemma"] if model == "both" else [model]
    lists = {}
    for nm in names:
        if like is not None:
            n, ids, mat = index(nm); w = np.where(ids == like)[0]
            if len(w) == 0: continue          # source image not embedded by this model yet
            q = mat[w[0]]
        else:
            q = EMBED[nm](text=text, image=image)
        lists[nm] = rank(nm, q, v, exclude=like)
    if len(lists) == 1:
        nm, lst = next(iter(lists.items())); res = [(i, s, {nm: s}) for i, s in lst]
    else:
        res = fuse(lists)
    return res[:TOPK]

# ---- videos: keyframes embedded with SigLIP2 (embed_video.py); same privacy rules as images ----
VDB = os.path.join(HERE, "emb_vsiglip.db"); VTHUMBS = os.path.join(HERE, "vthumbs")
def vdb():
    db = sqlite3.connect(VDB, timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS vframes (fid INTEGER PRIMARY KEY AUTOINCREMENT, vid INTEGER, t REAL, vec BLOB)")
    db.execute("CREATE TABLE IF NOT EXISTS vdone (vid INTEGER PRIMARY KEY, nframes INTEGER)")
    return db
_vi = [None, None]
def vindex():                                         # (fid, vid, t, matrix) per embedded frame; reloads as the embedder adds videos
    db = vdb(); n = db.execute("SELECT COUNT(*) FROM vframes").fetchone()[0]
    if _vi[0] != n:
        rows = db.execute("SELECT fid, vid, t, vec FROM vframes ORDER BY fid").fetchall()
        if rows:
            _vi[1] = (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]),
                      np.stack([np.frombuffer(r[3], dtype=np.float32) for r in rows]))
        else:
            _vi[1] = (np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros((0, 1), np.float32))
        _vi[0] = n
    return _vi[1]
_vown = [None, None]
def vowners():
    db = meta()
    try: n = db.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
    except sqlite3.OperationalError: return np.zeros(0, dtype=np.int8)
    if _vown[0] != n:
        arr = np.zeros((db.execute("SELECT MAX(id) FROM videos").fetchone()[0] + 1) if n else 0, dtype=np.int8)
        for i, fol in db.execute("SELECT id, folder FROM videos"): arr[i] = folder_code(fol)
        _vown[0], _vown[1] = n, arr
    return _vown[1]
def visible_v(ids, v):
    o = vowners()[ids]; return (o == 0) | (o == CODE.get(v, -1))
def can_see_v(i, v):
    o = vowners(); return 0 <= i < len(o) and (o[i] == 0 or o[i] == CODE.get(v, -1))
def fmt(sec):
    sec = int(sec or 0); return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"

def video_hits(text=None, image=None, k=8):           # best-matching moment per video, SigLIP2 only
    fids, vids, ts, mat = vindex()
    if not len(fids): return []
    s = mat @ embed_siglip(text=text, image=image)
    s[~visible_v(vids, viewer())] = -9                 # other people's private videos never enter the ranking
    out, seen = [], set()
    for j in np.argsort(-s):
        if s[j] <= -9: break
        vid = int(vids[j])
        if vid in seen: continue
        seen.add(vid); out.append((vid, int(fids[j]), float(ts[j]), float(s[j])))
        if len(out) >= k: break
    db, o, rows = meta(), vowners(), []
    for vid, fid, t, sc in out:
        path, folder, dur = db.execute("SELECT path, folder, duration FROM videos WHERE id=?", (vid,)).fetchone()
        rows.append((vid, fid, t, sc, path, folder, fmt(dur), LABEL.get(int(o[vid]))))
    return rows

HEAD = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Media Search</title>
<style>
:root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--card:#f3f3f3;--acc:#2f6fed;--bd:#ddd}
@media(prefers-color-scheme:dark){:root{--bg:#141414;--fg:#eee;--mut:#999;--card:#222;--acc:#6b9bff;--bd:#333}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px system-ui,sans-serif}
main{max-width:1200px;margin:0 auto;padding:16px}
form{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px}
input[type=text]{flex:1 1 300px;padding:10px;border:1px solid var(--bd);border-radius:8px;background:var(--card);color:var(--fg);font-size:16px}
button{padding:10px 18px;border:0;border-radius:8px;background:var(--acc);color:#fff;font-size:15px;cursor:pointer}
.opts{display:flex;flex-wrap:wrap;gap:14px;align-items:center;color:var(--mut);font-size:13px;margin-bottom:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px}
.card{background:var(--card);border-radius:8px;overflow:hidden;font-size:12px}
.card img{width:100%;aspect-ratio:1;object-fit:cover;display:block}
.card div{padding:6px 8px;color:var(--mut);overflow-wrap:anywhere}
.card a{color:var(--acc);text-decoration:none}
.prog{color:var(--mut);font-size:13px}.err{color:#d33}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:12px;color:var(--mut);font-size:13px}
.bar form{margin:0}.bar button{padding:6px 12px;font-size:13px;background:var(--card);color:var(--fg);border:1px solid var(--bd)}
.bar button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.lock{color:#c77a00}
.crumbs{color:var(--mut);font-size:13px;margin-bottom:6px;overflow-wrap:anywhere}.crumbs a{color:var(--acc);text-decoration:none}
.subs{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0 14px}
.sub{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:6px 10px;color:var(--fg);text-decoration:none;font-size:13px}
.sub small{color:var(--mut)}
.pager{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:12px 0;font-size:13px;color:var(--mut)}
.pager a{padding:5px 10px;border:1px solid var(--bd);border-radius:6px;color:var(--acc);text-decoration:none;background:var(--card)}
.pager b{padding:5px 10px}.sortbar a{color:var(--acc);text-decoration:none}.sortbar b{color:var(--fg)}
.card.hl{outline:3px solid var(--acc)}
.strip{display:flex;flex-wrap:wrap;gap:6px}.strip a{width:120px;font-size:11px;color:var(--mut);text-decoration:none}
.strip img{width:120px;height:80px;object-fit:cover;border-radius:6px;display:block}
.play{position:absolute;right:6px;top:6px;background:#000a;color:#fff;border-radius:4px;padding:1px 6px;font-size:11px}
.vc{position:relative}
</style><main>
<h2 style="margin:0 0 10px">Media Search</h2>
<div class=bar>Viewing as <b>{{ who or 'Public' }}</b>
 {% if viewer %}<form method=post action="/logout"><button>Log out</button></form>
 {% else %}{% for k,label in profiles.items() %}<form method=post action="/login"><input type=hidden name=profile value="{{k}}"><button>Log in as {{label}}</button></form>{% endfor %}{% endif %}
 {% if profiles %}<span>{{ '🔒 includes your private folder' if viewer else 'private folders hidden' }}</span>{% endif %}</div>
"""
PAGE = HEAD + """<form method=post enctype=multipart/form-data action="/">
 <input type=text name=q placeholder="Search by text, e.g. sunset over the bay" value="{{q}}" autofocus>
 <button>Search</button>
 <label>or image: <input type=file name=img accept="image/*"></label>
 <div class=opts style="width:100%;margin:0">Model:
  {% for v,l in [('siglip','SigLIP2 (fast)'),('gemma','EmbeddingGemma-2'),('both','Both (fused)')] %}
  <label><input type=radio name=model value={{v}} {{'checked' if model==v}}> {{l}}</label>{% endfor %}
 </div>
</form>
<div class=prog>Indexed: SigLIP2 {{n.siglip}}/{{total}} · Gemma {{n.gemma}}/{{total}} · Videos {{nv.done}}/{{nv.total}} · Gemma indexes a partial sample; SigLIP2 covers everything (reload to refresh)</div>
{% if err %}<p class=err>{{err}}</p>{% endif %}
{% if title %}<h3>{{title}}</h3>{% endif %}
{% if videos %}<h4 style="margin:10px 0 6px">🎬 Videos <span class=prog>best-matching moment per video</span></h4>
<div class=grid style="margin-bottom:14px">
{% for vid,fid,t,s,path,folder,dur,priv in videos %}
 <div class=card><a class=vc href="/watch/{{vid}}?t={{t|int}}"><img loading=lazy src="/vthumb/{{fid}}"><span class=play>▶ {{'%d:%02d'|format(t//60, t%60)}}</span></a>
 <div>{% if priv %}<span class=lock>🔒 {{priv}} private</span><br>{% endif %}{{path.split('/')[-1]}}<br>{{folder}} · {{dur}}<br>siglip {{'%.3f'|format(s)}}
 <br><a href="/watch/{{vid}}?t={{t|int}}">▶ play at this moment</a> · <a href="/folder?p={{folder|urlencode}}">📁 folder</a></div></div>
{% endfor %}</div>{% elif vnote %}<p class=prog>🎬 Videos are indexed with SigLIP2 only. Pick SigLIP2 or Both to include them.</p>{% endif %}
{% if videos or results %}{% if videos and results %}<h4 style="margin:10px 0 6px">🖼 Images</h4>{% endif %}{% endif %}
<div class=grid>
{% for i,s,raw,path,folder,priv in results %}
 <div class=card><a href="/img/{{i}}" target=_blank><img loading=lazy src="/thumb/{{i}}"></a>
 <div>{% if priv %}<span class=lock>🔒 {{priv}} private</span><br>{% endif %}{{path.split('/')[-1]}}<br>{{folder}}<br>{% for k,v in raw.items() %}{{k}} {{'%.3f'|format(v)}} {% endfor %}
 <br><a href="/similar/{{i}}?model={{model}}">more like this</a> · <a href="/folder?p={{folder|urlencode}}&hl={{i}}#img{{i}}">📁 browse folder</a></div></div>
{% endfor %}</div></main>"""

def render(results, q="", model="siglip", title=None, err=None, videos=None, vnote=False):
    v = viewer()
    inf = info([r[0] for r in results]); o = owners()
    rows = [(i, s, raw, *inf[i], LABEL.get(int(o[i]))) for i, s, raw in results]
    n = {}                                          # counts only cover what this viewer may see
    for k in ("siglip", "gemma"):
        ids = index(k)[1]; n[k] = int(visible(ids, v).sum()) if len(ids) else 0
    tot = int(visible(np.arange(len(o)), v).sum())
    vo = vowners(); okv = [r[0] for r in meta().execute("SELECT id FROM videos WHERE failed=0")] if len(vo) else []
    done = [r[0] for r in vdb().execute("SELECT vid FROM vdone")]
    nv = {"total": int(visible_v(np.array(okv, dtype=int), v).sum()) if okv else 0,
          "done": int(visible_v(np.array(done, dtype=int), v).sum()) if done else 0}
    return render_template_string(PAGE, results=rows, q=q, model=model, title=title, err=err, n=n, total=tot,
                                  videos=videos, vnote=vnote, nv=nv,
                                  viewer=v, who=PROFILES[v][0] if v else None,
                                  profiles={k: p[0] for k, p in PROFILES.items()})

@app.route("/", methods=["GET", "POST"])
def home():
    model = (request.values.get("model") or "siglip")
    if model not in ("siglip", "gemma", "both"): model = "siglip"
    q = (request.values.get("q") or "").strip()
    f = request.files.get("img")
    try:
        if f and f.filename:
            im = ImageOps.exif_transpose(Image.open(f.stream)).convert("RGB"); im.thumbnail((768, 768))
            vh = video_hits(image=im) if model != "gemma" else None
            return render(search(model, image=im), q, model, f"Matches for uploaded image {f.filename}", videos=vh, vnote=model == "gemma")
        if q:
            vh = video_hits(text=q) if model != "gemma" else None
            return render(search(model, text=q), q, model, f"Results for “{q}”", videos=vh, vnote=model == "gemma")
    except Exception as e:
        return render([], q, model, err=f"Search failed: {e}")
    return render([], q, model)

@app.route("/similar/<int:i>")
def similar(i):
    model = request.args.get("model", "siglip")
    model = model if model in ("siglip", "gemma", "both") else "siglip"
    if not can_see(i, viewer()): abort(404)        # hidden looks the same as nonexistent
    return render(search(model, like=i), "", model, f"More like image #{i}")

def _path(i):
    r = meta().execute("SELECT path FROM images WHERE id=?", (i,)).fetchone()
    if not r or not can_see(i, viewer()): abort(404)
    return r[0]
def _serve(i, p):
    resp = send_file(p)
    if owners()[i] != 0: resp.headers["Cache-Control"] = "private, no-store"   # never cached after logout
    return resp
@app.route("/thumb/<int:i>")
def thumb(i):
    _path(i); p = os.path.join(THUMBS, f"{i}.jpg")
    return _serve(i, p) if os.path.exists(p) else abort(404)
@app.route("/img/<int:i>")
def full(i):
    return _serve(i, os.path.join(ROOT, _path(i)))

# ---- video endpoints (hidden videos 404 exactly like nonexistent ones) ----
NOPLAY = {"hevc", "mpeg1video", "mpeg2video", "mjpeg", "wmv3", "vc1"}      # codecs many browsers can't decode
def _vrow(vid):
    r = meta().execute("SELECT path, folder, duration, codec FROM videos WHERE id=? AND failed=0", (vid,)).fetchone()
    if not r or not can_see_v(vid, viewer()): abort(404)
    return r
def _vserve(vid, p, **kw):
    resp = send_file(p, conditional=True, **kw)        # conditional => HTTP Range, so seeking works
    if vowners()[vid] != 0: resp.headers["Cache-Control"] = "private, no-store"
    return resp
@app.route("/video/<int:vid>")
def video(vid):
    return _vserve(vid, os.path.join(ROOT, _vrow(vid)[0]), as_attachment=bool(request.args.get("download")))
@app.route("/vthumb/<int:fid>")
def vthumb(fid):
    r = vdb().execute("SELECT vid FROM vframes WHERE fid=?", (fid,)).fetchone()
    if not r or not can_see_v(r[0], viewer()): abort(404)
    p = os.path.join(VTHUMBS, f"{fid}.jpg")
    return _vserve(r[0], p) if os.path.exists(p) else abort(404)

WATCH = HEAD + """
<div class=crumbs><a href="/">🔎 Search</a> › <a href="/folder?p={{folder|urlencode}}">📁 {{folder}}</a></div>
<h3 style="margin:6px 0">{{name}} <span class=prog>{{dur}}{% if priv %} · <span class=lock>🔒 {{priv}} private</span>{% endif %}</span></h3>
<video id=pl controls preload=metadata src="/video/{{vid}}" style="width:100%;max-height:70vh;background:#000;border-radius:8px"></video>
<p class=prog id=msg>{% if warn %}⚠ This file uses {{codec}}, which many browsers can't play. {% endif %}<a href="/video/{{vid}}?download=1" style="color:var(--acc)">Download original</a></p>
{% if frames %}<h4>Moments <span class=prog>click to jump</span></h4>
<div class=strip>{% for fid,t in frames %}<a href="#" onclick="seek({{t}});return false"><img loading=lazy src="/vthumb/{{fid}}">{{'%d:%02d'|format(t//60, t%60)}}</a>{% endfor %}</div>{% endif %}
<script>
const pl=document.getElementById('pl'), t0={{t}};
pl.addEventListener('loadedmetadata',()=>{ if(t0>0) pl.currentTime=t0; });
pl.addEventListener('error',()=>{ document.getElementById('msg').insertAdjacentHTML('afterbegin','⚠ Your browser could not play this file; download it instead. '); });
function seek(t){ pl.currentTime=t; pl.play(); window.scrollTo({top:0,behavior:'smooth'}); }
</script></main>"""
@app.route("/watch/<int:vid>")
def watch(vid):
    path, folder, dur, codec = _vrow(vid); v = viewer()
    frames = vdb().execute("SELECT fid, t FROM vframes WHERE vid=? ORDER BY t", (vid,)).fetchall()
    return render_template_string(WATCH, vid=vid, name=os.path.basename(path), folder=folder, dur=fmt(dur), codec=codec, warn=codec in NOPLAY,
                                  frames=frames, t=request.args.get("t", 0, type=float), priv=LABEL.get(folder_code(folder)),
                                  viewer=v, who=PROFILES[v][0] if v else None, profiles={k: x[0] for k, x in PROFILES.items()})

# ---- folder browser ----
PER = 120
_folders = [None, None]
def folders():
    db = meta(); n = db.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    if _folders[0] != n:
        _folders[0], _folders[1] = n, dict(db.execute("SELECT folder, COUNT(*) FROM images GROUP BY folder"))
    return _folders[1]
def folder_code(f):
    for k, (_, pre) in PROFILES.items():
        if f == pre or f.startswith(pre + "/"): return CODE[k]
    return 0
def folder_ok(f, v):
    c = folder_code(f); return c == 0 or c == CODE.get(v, -1)
_vfolders = [None, None]
def vfolders():
    db = meta()
    try: n = db.execute("SELECT COUNT(*) FROM videos WHERE failed=0").fetchone()[0]
    except sqlite3.OperationalError: return {}
    if _vfolders[0] != n:
        _vfolders[0], _vfolders[1] = n, dict(db.execute("SELECT folder, COUNT(*) FROM videos WHERE failed=0 GROUP BY folder"))
    return _vfolders[1]

FOLDER = HEAD + """
<div class=crumbs><a href="/">🔎 Search</a> › <a href="/folder">drive</a>{% for name,path in crumbs %} › <a href="/folder?p={{path|urlencode}}">{{name}}</a>{% endfor %}</div>
<h3 style="margin:6px 0">{{ crumbs[-1][0] if crumbs else 'All folders' }}
 <span class=prog>{{here}} image{{'' if here==1 else 's'}}{% if here_v %}, {{here_v}} video{{'' if here_v==1 else 's'}}{% endif %} here{% if priv %} · <span class=lock>🔒 {{priv}} private</span>{% endif %}</span></h3>
{% if subs %}<div class=subs>{% for name,c,path in subs %}<a class=sub href="/folder?p={{path|urlencode}}">📁 {{name}} <small>({{c}})</small></a>{% endfor %}</div>{% endif %}
{% if vrows %}<h4 style="margin:6px 0">🎬 Videos</h4><div class=grid style="margin-bottom:14px">
{% for i,path,dur,fid in vrows %}<div class=card><a class=vc href="/watch/{{i}}">{% if fid %}<img loading=lazy src="/vthumb/{{fid}}">{% else %}<div style="aspect-ratio:1;display:flex;align-items:center;justify-content:center;font-size:40px">🎬</div>{% endif %}<span class=play>▶ {{dur}}</span></a>
 <div>{{path.split('/')[-1]}}</div></div>{% endfor %}</div>{% endif %}
{% if here %}
<div class=sortbar>Sort: {% if sort=='name' %}<b>name</b>{% else %}<a href="{{base}}&sort=name">name</a>{% endif %} ·
 {% if sort=='date' %}<b>newest first</b>{% else %}<a href="{{base}}&sort=date">newest first</a>{% endif %}</div>
{% macro pager() %}<div class=pager>
 {% if page>0 %}<a href="{{base}}&sort={{sort}}&page=0">« first</a><a href="{{base}}&sort={{sort}}&page={{page-1}}">‹ prev</a>{% endif %}
 <b>page {{page+1}} of {{pages}}</b>
 {% if page<pages-1 %}<a href="{{base}}&sort={{sort}}&page={{page+1}}">next ›</a><a href="{{base}}&sort={{sort}}&page={{pages-1}}">last »</a>{% endif %}
</div>{% endmacro %}
{{ pager() }}
<div class=grid>
{% for i,path in rows %}
 <div class="card{{' hl' if i==hl}}" id="img{{i}}"><a href="/img/{{i}}" target=_blank><img loading=lazy src="/thumb/{{i}}" onerror="this.style.opacity=.2"></a>
 <div>{{path.split('/')[-1]}}<br><a href="/similar/{{i}}?model=siglip">more like this</a></div></div>
{% endfor %}</div>
{{ pager() }}
{% endif %}</main>"""

@app.route("/folder")
def folder():
    v = viewer(); p = (request.args.get("p") or "").strip("/")
    sort = "date" if request.args.get("sort") == "date" else "name"
    fl = {f: c for f, c in folders().items() if folder_ok(f, v)}      # other people's private folders don't exist here
    vfl = {f: c for f, c in vfolders().items() if folder_ok(f, v)}
    here, here_v = fl.get(p, 0), vfl.get(p, 0)
    subc = collections.Counter()
    for f, c in list(fl.items()) + list(vfl.items()):               # subfolder counts = images + videos
        if p == "" or f.startswith(p + "/"):
            rest = f[len(p) + 1:] if p else f
            if rest: subc[rest.split("/")[0]] += c
    if p and not here and not here_v and not subc: abort(404)
    db = meta(); pages = max(1, -(-here // PER)); hl = request.args.get("hl", type=int); page = request.args.get("page", type=int)
    if page is None:
        page = 0
        if hl is not None and here:                              # jump to the page holding the image we came from
            r = db.execute("SELECT path, mtime FROM images WHERE id=? AND folder=?", (hl, p)).fetchone()
            if r:
                if sort == "name":
                    pos = db.execute("SELECT COUNT(*) FROM images WHERE folder=? AND path COLLATE NOCASE < ?", (p, r[0])).fetchone()[0]
                else:
                    pos = db.execute("SELECT COUNT(*) FROM images WHERE folder=? AND (mtime > ? OR (mtime = ? AND path < ?))", (p, r[1], r[1], r[0])).fetchone()[0]
                page = pos // PER
    page = min(max(page, 0), pages - 1)
    order = "path COLLATE NOCASE" if sort == "name" else "mtime DESC, path"
    rows = db.execute(f"SELECT id, path FROM images WHERE folder=? ORDER BY {order} LIMIT ? OFFSET ?", (p, PER, page * PER)).fetchall() if here else []
    vrows = []
    if here_v and page == 0:                                        # videos listed once, above the first page of images
        vr = db.execute("SELECT id, path, duration FROM videos WHERE folder=? AND failed=0 ORDER BY path COLLATE NOCASE LIMIT 300", (p,)).fetchall()
        poster = dict(vdb().execute(f"SELECT vid, MIN(fid) FROM vframes WHERE vid IN ({','.join('?' * len(vr))}) GROUP BY vid", [r[0] for r in vr]).fetchall())
        vrows = [(i, pth, fmt(d), poster.get(i)) for i, pth, d in vr]
    parts = p.split("/") if p else []
    crumbs = [(parts[k], "/".join(parts[:k + 1])) for k in range(len(parts))]
    subs = [(n, c, f"{p}/{n}" if p else n) for n, c in sorted(subc.items(), key=lambda x: x[0].lower())]
    return render_template_string(FOLDER, rows=rows, crumbs=crumbs, subs=subs, here=here, here_v=here_v, vrows=vrows, sort=sort, page=page, pages=pages, hl=hl,
                                  base="/folder?" + urlencode({"p": p}), priv=LABEL.get(folder_code(p)),
                                  viewer=v, who=PROFILES[v][0] if v else None, profiles={k: x[0] for k, x in PROFILES.items()})

@app.route("/login", methods=["POST"])
def login():
    p = request.form.get("profile")
    if p in PROFILES: session["profile"] = p
    return redirect("/", 303)
@app.route("/logout", methods=["POST"])
def logout():
    session.pop("profile", None); return redirect("/", 303)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5057)), threaded=True)
