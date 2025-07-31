import os
import fnmatch
import requests
import faiss
import pickle
from PIL import Image
import cv2
import numpy as np
from tqdm import tqdm

# Server URL
import os
SERVER_URL = os.environ.get("SERVER_URL", "http://localhost:8000/embed-image/")

# Supported file types
IMAGE_EXTENSIONS = ['*.jpg', '*.jpeg', '*.png']
VIDEO_EXTENSIONS = ['*.mp4', '*.mov', '*.avi', '*.mkv']

def find_files(directory, patterns):
    """Recursively finds files matching patterns."""
    for root, dirs, files in os.walk(directory):
        for pattern in patterns:
            for filename in fnmatch.filter(files, pattern):
                if not filename.startswith('.'):
                    yield os.path.join(root, filename)

def list_all_images_and_videos(directory):
    images = list(find_files(directory, IMAGE_EXTENSIONS))
    videos = list(find_files(directory, VIDEO_EXTENSIONS))
    return images, videos

def extract_video_frames(video_path, num_frames=3):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_indices = [int(total_frames * x / (num_frames+1)) for x in range(1, num_frames+1)]
    frames = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(rgb)
            frames.append(img_pil)
    cap.release()
    return frames

def embed_image(img_pil):
    buf = io.BytesIO()
    img_pil.save(buf, format='PNG')

    files = {'file': ('image.png', buf.getvalue(), 'image/png')}
    r = requests.post(SERVER_URL, files=files)
    r.raise_for_status()
    emb = r.json()["embedding"]
    return np.array(emb, dtype="float32")

def process_and_store(directory, faiss_db_path="faiss.index", meta_path="faiss_meta.pkl"):
    images, videos = list_all_images_and_videos(directory)
    all_embs = []
    metadata = []

    for img_path in tqdm(images, desc="Processing images"):
        try:
            img_pil = Image.open(img_path).convert("RGB")
            emb = embed_image(img_pil)
            all_embs.append(emb)
            metadata.append({"type": "image", "path": img_path})
        except Exception as e:
            print(f"Image error: {img_path}, {e}")

    for video_path in tqdm(videos, desc="Processing videos"):
        try:
            frames = extract_video_frames(video_path, num_frames=3)
            for i, frame_img in enumerate(frames):
                emb = embed_image(frame_img)
                all_embs.append(emb)
                metadata.append({"type": "video", "video_path": video_path, "frame_idx": i, "parent": os.path.basename(video_path)})
        except Exception as e:
            print(f"Video error: {video_path}, {e}")

    if len(all_embs) == 0:
        print("Nothing processed.")
        return

    dims = all_embs[0].shape[0]
    index = faiss.IndexFlatIP(dims)
    index.add(np.stack(all_embs))
    faiss.write_index(index, faiss_db_path)
    with open(meta_path, "wb") as f:
        pickle.dump(metadata, f)
    print(f"Wrote FAISS db ({faiss_db_path}) and metadata ({meta_path}), total entries: {len(metadata)}")

if __name__ == "__main__":
    import argparse
    import io

    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=str)
    parser.add_argument("--faiss_db", default="faiss.index")
    parser.add_argument("--meta", default="faiss_meta.pkl")
    args = parser.parse_args()

    process_and_store(args.directory, args.faiss_db, args.meta)