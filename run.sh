docker run --rm -ti \
  -v /mnt/usb:/media \
  -v $PWD:/app \
  -v $PWD/faiss_data:/client/output \
  -e FAISS_DB_PATH=/client/output/faiss.index \
  -e META_PATH=/client/output/faiss_meta.pkl \
  -e MEDIA_ROOT=/media \
  -p 8501:8501 \
  carousel:latest \
  streamlit run /app/app.py --server.port 8501 --server.address 0.0.0.0