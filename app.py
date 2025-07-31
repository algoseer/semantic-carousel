import os
import pickle
import json
from pathlib import Path

import streamlit as st
from streamlit_carousel import carousel
from PIL import Image
import faiss
import numpy as np
from transformers import AutoModel, AutoProcessor

# CONFIG -- set paths inside docker
FAISS_INDEX_PATH = os.environ.get("FAISS_DB_PATH", "faiss.index")
META_PATH = os.environ.get("META_PATH", "faiss_meta.json")
MEDIA_ROOT = os.environ.get("MEDIA_ROOT", "/media")  # point to folder volume containing the data

MODEL_NAME = "google/siglip-base-patch16-224"


#util function for extracting frames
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

# SIGLIP Setup
@st.cache_resource()
def get_siglip_processor_and_model():
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()
    return processor, model

# FAISS and metadata
@st.cache_resource()
def load_faiss_and_metadata():
    index = faiss.read_index(FAISS_INDEX_PATH)
    if META_PATH.endswith('.json'):
        with open(META_PATH, "r") as f:
            meta = json.load(f)
    else:
        with open(META_PATH, "rb") as f:
            meta = pickle.load(f)
    return index, meta

# Text embedding
def get_text_embedding(text, processor, model, device="cpu"):
    inputs = processor(text=[text], return_tensors="pt")
    with torch.no_grad():
        embeds = model.get_text_features(**inputs)
        embeds = embeds / embeds.norm(dim=-1, keepdim=True)
    return embeds.detach().cpu().numpy().astype("float32")[0]

# ---- Streamlit UI
def main():

    print("Started app...", flush=True)
    st.set_page_config(page_title="SIGLIP Semantic Search", layout="wide")
    st.title("SIGLIP Image/Video Semantic Search")

    # Load index & metadata
    index, metadata = load_faiss_and_metadata()
    processor, model = get_siglip_processor_and_model()

    user_query = st.text_input("Enter a text query (e.g. 'cat on a sofa'):")

    if user_query:
        with st.spinner("Embedding and searching..."):
            emb = get_text_embedding(user_query, processor, model)
            D, I = index.search(np.expand_dims(emb, 0), 5)
            I = I[0]
            D = D[0]

        results = []
        for idx, score in zip(I, D):
            if idx < 0 or idx >= len(metadata):
                continue
            meta = metadata[idx]
            if meta["type"] == "image":
                image_path = meta["path"]
                full_path = os.path.join(MEDIA_ROOT, os.path.relpath(image_path, MEDIA_ROOT))
                results.append(
                    {
                        "type": "image",
                        "title": Path(image_path).name,
                        "caption": f"Score: {score:.3f}",
                        "img_file": full_path,
                        "video_file": None
                    }
                )
            elif meta["type"] == "video":
                video_path = meta["video_path"]
                frame_idx = meta.get("frame_idx")
                parent = meta.get("parent", "")
                image_file = None
                # Try to find the parent frame thumbnail (if stored)
                for cand_path in [
                    os.path.join(MEDIA_ROOT, os.path.relpath(video_path, MEDIA_ROOT)),
                    video_path
                ]:
                    if os.path.exists(cand_path):
                        video_file = cand_path
                        break
                else:
                    video_file = video_path # fallback

                frame_title = f"{Path(parent).name} [Frame {frame_idx}]"
                # Try to locate a still image frame for display, if you saved those as files
                results.append(
                    {
                        "type": "video",
                        "title": frame_title,
                        "caption": f"Score: {score:.3f}",
                        "img_file": None,
                        "video_file": video_file
                    }
                )

        st.markdown(f"## Top Results for: `{user_query}`")
        carousel_items = []
        for res in results:
            if res["type"] == "image" and os.path.exists(res["img_file"]):
                carousel_items.append({
                    "title": res["title"],
                    "img": res["img_file"],
                    "text": "image",
                    "caption": res["caption"],
                })
            elif res["type"] == "video":
                # Try to extract and show the frame as a thumbnail if possible (beyond scope), else show video
                if os.path.exists(res["video_file"]):
                    carousel_items.append({
                        "title": res["title"],
                        "img": "/app/thumbnails/video.png",
                        "text": "video",
                        "caption": res["caption"] + f"\n[Download video]({res['video_file']})",
                    })

        if carousel_items:
            carousel(carousel_items)
        else:
            st.info("No results or unable to find local files for display.")

        # Option: Richer display under the carousel
        for res in results:
            st.write("---")
            st.write(f"**{res['title']}**")
            st.write(res["caption"])
        #     if res["type"] == "image" and os.path.exists(res["img_file"]):
        #         st.image(res["img_file"])
            if res["type"] == "video":
                if os.path.exists(res["video_file"]):
                    st.video(res["video_file"])
                else:
                    st.warning(f"Video file not found: {res['video_file']}")

if __name__ == "__main__":
    import torch, io
    main()