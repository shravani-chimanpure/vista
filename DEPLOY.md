# Train -> Deploy (Render)

## 1. Train the detector (once, on Google Colab, free T4 GPU)
1. Download DsPCBSD+ from the Figshare link in the Scientific Data paper (2024). Needs `Data_YOLO/` inside.
2. Open Colab, set runtime to T4 GPU, upload the dataset zip and `training/train_colab.py`.
3. Edit `DATA_ZIP` in the script, then run:
   ```
   !pip install -q ultralytics onnx onnxslim onnxruntime
   !python train_colab.py
   ```
4. Check the printed class-id counts against the paper (Spur most frequent, Short fewer). If wrong, reorder `NAMES`.
5. It downloads `best.onnx` and `classes.json`. Put both in this repo's `models/` folder.

## 2. Test locally
```
pip install -r requirements-dev.txt
python -m pytest -q
gunicorn webapp.main:app --bind 127.0.0.1:8000     # open http://127.0.0.1:8000
```

## 3. Deploy on Render
1. Push this folder to a GitHub repo (`models/best.onnx` must be committed; yolov8s ~43 MB is fine for GitHub).
2. Render dashboard -> New -> Blueprint -> pick the repo (it reads `render.yaml`). Or New -> Web Service with:
   - Build: `pip install -r requirements.txt`
   - Start: `gunicorn webapp.main:app --workers 1 --threads 2 --timeout 120 --bind 0.0.0.0:$PORT`
   - Env var `PYTHON_VERSION=3.12.3`
3. Deploy. Open the `.onrender.com` URL. `/healthz` shows `model: loaded` or `missing`.

Free-tier notes: the service sleeps after ~15 min idle (first request takes ~30-60 s), 512 MB RAM, filesystem is not persistent.

## Tuning
- `DETECT_CONF` env var (default 0.25): detector threshold. The RAG still abstains below 0.40 (`pcbrag/config.py`).
- Add/replace documents in `data/docs/` (same front matter) to change the troubleshooting knowledge.
