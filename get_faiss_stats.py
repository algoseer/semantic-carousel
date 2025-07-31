import argparse
import pickle
from collections import defaultdict
import os
import faiss

def load_metadata(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def main(faiss_db_path="faiss.index", meta_path="faiss_meta.pkl"):
    # Load metadata PKL
    if not os.path.exists(meta_path) or not os.path.exists(faiss_db_path):
        print(meta_path)
        print("Meta or FAISS db file does not exist.")
        return

    metadata = load_metadata(meta_path)
    print(f"Read metadata entries: {len(metadata)}")

    # Load FAISS index
    index = faiss.read_index(faiss_db_path)
    print(f"FAISS index entries: {index.ntotal}")

    total_images = 0
    total_videos = 0

    # Folder stats: {folder_path: {'images': int, 'videos': int}}
    folder_stats = defaultdict(lambda: {'images': 0, 'videos': 0})

    for m in metadata:
        if m.get("type") == "image":
            total_images += 1
            file_folder = os.path.dirname(m.get("path"))
            folder_stats[file_folder]['images'] += 1
        elif m.get("type") == "video":
            total_videos += 1
            file_folder = os.path.dirname(m.get("video_path"))
            folder_stats[file_folder]['videos'] += 1

    print("\nSummary:")
    print(f"  Total images   : {total_images}")
    print(f"  Total video frames: {total_videos}")
    print(f"  Total FAISS entries: {index.ntotal}")

    print("\nBreakdown by folder:")
    for folder, stats in sorted(folder_stats.items()):
        print(f"  {folder or '.'}: images={stats['images']}, video-frames={stats['videos']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--faiss_db", default="faiss.index")
    parser.add_argument("--meta", default="faiss_meta.pkl")
    args = parser.parse_args()
    main(args.faiss_db, args.meta)