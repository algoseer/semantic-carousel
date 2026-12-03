import io, os, threading, collections, numpy as np, torch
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
def embed_siglip(text=None, image=None):
    m, p = siglip()
    with torch.no_grad():
        if text is not None:
            f = feat(m.get_text_features(**p(text=[text.lower()], padding="max_length", max_length=64, return_tensors="pt")))
        else:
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
<div class=prog>Indexed: SigLIP2 {{n.siglip}}/{{total}} · Gemma {{n.gemma}}/{{total}} · Gemma indexes a partial sample; SigLIP2 covers everything (reload to refresh)</div>
{% if err %}<p class=err>{{err}}</p>{% endif %}
{% if title %}<h3>{{title}}</h3>{% endif %}
<div class=grid>
{% for i,s,raw,path,folder,priv in results %}
 <div class=card><a href="/img/{{i}}" target=_blank><img loading=lazy src="/thumb/{{i}}"></a>
 <div>{% if priv %}<span class=lock>🔒 {{priv}} private</span><br>{% endif %}{{path.split('/')[-1]}}<br>{{folder}}<br>{% for k,v in raw.items() %}{{k}} {{'%.3f'|format(v)}} {% endfor %}
 <br><a href="/similar/{{i}}?model={{model}}">more like this</a> · <a href="/folder?p={{folder|urlencode}}&hl={{i}}#img{{i}}">📁 browse folder</a></div></div>
{% endfor %}</div></main>"""

def render(results, q="", model="siglip", title=None, err=None):
    v = viewer()
    inf = info([r[0] for r in results]); o = owners()
    rows = [(i, s, raw, *inf[i], LABEL.get(int(o[i]))) for i, s, raw in results]
    n = {}                                          # counts only cover what this viewer may see
    for k in ("siglip", "gemma"):
        ids = index(k)[1]; n[k] = int(visible(ids, v).sum()) if len(ids) else 0
    tot = int(visible(np.arange(len(o)), v).sum())
    return render_template_string(PAGE, results=rows, q=q, model=model, title=title, err=err, n=n, total=tot,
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
            return render(search(model, image=im), q, model, f"Matches for uploaded image {f.filename}")
        if q:
            return render(search(model, text=q), q, model, f"Results for “{q}”")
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

FOLDER = HEAD + """
<div class=crumbs><a href="/">🔎 Search</a> › <a href="/folder">drive</a>{% for name,path in crumbs %} › <a href="/folder?p={{path|urlencode}}">{{name}}</a>{% endfor %}</div>
<h3 style="margin:6px 0">{{ crumbs[-1][0] if crumbs else 'All folders' }}
 <span class=prog>{{here}} image{{'' if here==1 else 's'}} here{% if priv %} · <span class=lock>🔒 {{priv}} private</span>{% endif %}</span></h3>
{% if subs %}<div class=subs>{% for name,c,path in subs %}<a class=sub href="/folder?p={{path|urlencode}}">📁 {{name}} <small>({{c}})</small></a>{% endfor %}</div>{% endif %}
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
    here = fl.get(p, 0)
    subc = collections.Counter()
    for f, c in fl.items():
        if p == "" or f.startswith(p + "/"):
            rest = f[len(p) + 1:] if p else f
            if rest: subc[rest.split("/")[0]] += c
    if p and not here and not subc: abort(404)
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
    parts = p.split("/") if p else []
    crumbs = [(parts[k], "/".join(parts[:k + 1])) for k in range(len(parts))]
    subs = [(n, c, f"{p}/{n}" if p else n) for n, c in sorted(subc.items(), key=lambda x: x[0].lower())]
    return render_template_string(FOLDER, rows=rows, crumbs=crumbs, subs=subs, here=here, sort=sort, page=page, pages=pages, hl=hl,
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
