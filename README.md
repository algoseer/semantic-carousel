# semantic-carousel

Search a photo library by **text or by example image**, running entirely on a laptop CPU (no GPU).
Images are embedded once with [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224) and/or
[EmbeddingGemma-2](https://huggingface.co/google/embeddinggemma-2); a small Flask app does brute-force
cosine search over the stored vectors and lets you browse the folder each result came from.

> The original Streamlit + FAISS prototype is kept in [`legacy/`](legacy/).

## Features
- Text search, image-upload search, and "more like this" on any result
- Models: SigLIP2 (fast), EmbeddingGemma-2, or both (reciprocal-rank fusion)
- **Folder browser**: jump from a result to its folder, paged, sortable, with subfolder navigation
- **Private profiles**: per-person private folders hidden from everyone else (see the caveat below)
- **Video search**: videos are indexed as keyframes (one every ~5 s) so a text query lands on the matching *moment*; a player page opens at that timestamp, with a clickable strip of moments
- Resumable, incremental indexing; the index is just SQLite + float32 vectors (no vector DB needed at this scale)

## Quick start
```bash
python -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

cp config.example.json config.json        # set "root" to your photo directory
python sample.py                          # scan + pick a 20% per-folder sample (or extend.py to add the rest)
python thumbs.py                          # 256px thumbnails for the UI
THREADS=4 python embed_siglip.py          # resumable; run in the background
python app.py                             # http://localhost:5057  (PORT=... to change)

# optional: videos (needs ffmpeg/ffprobe on PATH)
python scan_videos.py                     # find videos, record duration + codec
THREADS=6 python embed_video.py           # SigLIP2 keyframes -> emb_vsiglip.db (resumable; VSTEP=5 seconds per frame)
```
Index everything: run `python extend.py` after `sample.py` (adds all remaining images, shuffled, keeping existing ids).
EmbeddingGemma-2 is much slower: `python queue_gemma.py 20` queues another 20% of each folder, then `python embed_gemma.py`.

| Script | Purpose |
|---|---|
| `sample.py` / `extend.py` | build `meta.db` (path, folder, size, mtime); sample 20% per folder / add the rest |
| `thumbs.py` | 256px JPEG thumbnails |
| `embed_siglip.py` | SigLIP2 image embeddings -> `emb_siglip.db` (768-d) |
| `embed_gemma.py`, `queue_gemma.py` | EmbeddingGemma-2 embeddings (budget 70 tokens, 256-d) -> `emb_gemma.db` |
| `scan_videos.py` | scan videos into `meta.db` (duration, codec) via `ffprobe` |
| `embed_video.py` | extract keyframes with `ffmpeg`, embed with SigLIP2, save per-frame thumbnails (`vthumbs/`) |
| `app.py` | search UI, profiles, folder browser, video search + player |

## Configuration (`config.json`, gitignored)
```json
{"root": "/path/to/media",
 "profiles": {"alice": {"label": "Alice", "folder": "relative/private/folder"}}}
```
`MEDIA_ROOT` env var overrides `root`. Logged out you see everything except profile folders; a profile sees
public images plus its own folder. Hidden images and folders return 404 everywhere (search, similar, thumbnails,
full images, folder pages).

> **Profiles are a view filter, not security.** There is no password: anyone who can reach the server can click
> any profile. The app binds to `0.0.0.0`. Put it behind a reverse proxy / VPN / firewall, or add auth, before
> exposing it beyond a trusted network.

## Measured on a Ryzen 5 3550H (4 cores, AVX2, no GPU)
| | SigLIP2 base | EmbeddingGemma-2 (budget 70, 256-d) |
|---|---|---|
| Image embedding | ~0.6-1.0 s | ~3-4 s (~15 s at the default 280-token budget) |
| Indexing RAM | ~1.4 GB | ~3.8 GB |
| Text query | ~0.5 s (loaded machine) | ~0.4 s |
| Image query | ~1 s | ~6.7 s |
| Brute-force search (~6k vectors) | 7 ms (768-d) | 0.7 ms (256-d) |

On a small hand-judged comparison (9 folder-labelled and 12 visually judged queries) neither model was
clearly better: SigLIP2 was better on literal scenes (sunsets, beaches), EmbeddingGemma-2 on loose categories
("cat" -> big cats). SigLIP2 is the recommended default; it is ~3x cheaper to index.
Not tested: multilingual queries, full-budget Gemma, SigLIP2 `so400m`.

## Videos
One frame every `VSTEP` seconds (default 5; capped at 120 frames per video) is embedded with SigLIP2 at about 0.65-0.75 s per
frame on the CPU above, so ~7.6 hours of footage (~5.4k frames) is about an hour of indexing. Videos are searched with SigLIP2 only;
the player streams the original file with HTTP Range support. HEVC, MJPEG and MPEG-1 files are flagged because many browsers
can't decode them (a download link is always shown). Private-profile folders apply to videos too.

## Notes
- The embedding models are downloaded from Hugging Face on first use and are subject to their own licenses
  (see the Gemma terms of use for EmbeddingGemma-2).
- Photos, thumbnails, embeddings, logs and `config.json` are gitignored on purpose.
