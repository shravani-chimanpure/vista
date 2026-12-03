import base64
import os
import threading

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

from pcbrag.pipeline import Diagnostician
from .detector import Detector, ModelMissing, annotate

MAX_FILES = 5
MAX_SIDE = 2000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

_lock = threading.Lock()
_state = {}


def get_detector():
    with _lock:
        if "det" not in _state:
            _state["det"] = Detector(conf=float(os.environ.get("DETECT_CONF", "0.25")))
        return _state["det"]


def get_rag():
    with _lock:
        if "rag" not in _state:
            _state["rag"] = Diagnostician(audit_path=None)
        return _state["rag"]


def decode(file_storage):
    data = np.frombuffer(file_storage.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    s = max(img.shape[:2])
    if s > MAX_SIDE:
        r = MAX_SIDE / s
        img = cv2.resize(img, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
    return img


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/healthz")
def healthz():
    try:
        get_detector()
        return jsonify(status="ok", model="loaded")
    except ModelMissing as e:
        return jsonify(status="degraded", model="missing", detail=str(e)), 200


@app.post("/api/diagnose")
def diagnose():
    files = request.files.getlist("images")[:MAX_FILES]
    if not files or not any(f.filename for f in files):
        return jsonify(error="Upload at least one image."), 400
    try:
        det, rag = get_detector(), get_rag()
    except ModelMissing as e:
        return jsonify(error=str(e)), 503
    results = []
    for f in files:
        img = decode(f)
        name = os.path.basename(f.filename or "image")
        if img is None:
            results.append({"image_id": name, "error": "Not a readable image file."})
            continue
        dets = det.detect(img)
        reports = rag.diagnose_payload({"image_id": name, "detections": dets})
        ok, buf = cv2.imencode(".jpg", annotate(img, dets), [cv2.IMWRITE_JPEG_QUALITY, 88])
        results.append({"image_id": name, "n_detections": len(dets),
                        "annotated": "data:image/jpeg;base64," + base64.b64encode(buf).decode(),
                        "reports": reports})
    return jsonify(results=results)


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="Upload too large (limit 20 MB total)."), 413
