"""Web pipeline test using a tiny synthetic ONNX 'detector' that always finds one mouse_bite."""
import io
import json

import cv2
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from webapp import main as web
from webapp.detector import Detector


def make_fake_model(path, nc=9):
    out = np.zeros((1, 4 + nc, 8400), np.float32)
    out[0, :4, 100] = [320, 320, 100, 80]      # cx, cy, w, h in 640 letterbox space
    out[0, 4 + 4, 100] = 0.9                   # class index 4 = mouse_bite
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])
    o = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + nc, 8400])
    node = helper.make_node("Constant", [], ["output0"], value=numpy_helper.from_array(out))
    g = helper.make_graph([node], "fake", [inp], [o])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, str(path))


@pytest.fixture()
def client(tmp_path):
    p = tmp_path / "best.onnx"
    make_fake_model(p)
    web._state["det"] = Detector(model_path=p)
    web._state["rag"] = None
    web._state.pop("rag")
    return web.app.test_client()


def png(w=640, h=480):
    ok, buf = cv2.imencode(".png", np.full((h, w, 3), 90, np.uint8))
    return io.BytesIO(buf.tobytes())


def test_detector_maps_box_back_to_original(client):
    dets = web._state["det"].detect(np.zeros((480, 640, 3), np.uint8))
    assert len(dets) == 1 and dets[0]["class"] == "mouse_bite"
    x1, y1, x2, y2 = dets[0]["bbox"]
    assert (x1, y1, x2, y2) == (270.0, 200.0, 370.0, 280.0)


def test_end_to_end_upload(client):
    r = client.post("/api/diagnose", data={"images": (png(), "board.png")}, content_type="multipart/form-data")
    assert r.status_code == 200
    res = r.get_json()["results"][0]
    assert res["annotated"].startswith("data:image/jpeg;base64,")
    rep = res["reports"][0]
    assert rep["status"] == "answered" and rep["defect"]["defect_class"] == "mouse_bite"
    assert rep["causes"] and all(x["chunk_id"] for x in rep["causes"])


def test_rejects_non_image_and_empty(client):
    r = client.post("/api/diagnose", data={"images": (io.BytesIO(b"hello"), "x.png")}, content_type="multipart/form-data")
    assert "error" in r.get_json()["results"][0]
    assert client.post("/api/diagnose", data={}).status_code == 400


def test_missing_model_gives_clear_error(monkeypatch):
    web._state.clear()
    monkeypatch.setattr(web, "Detector", lambda **k: Detector(model_path="/nonexistent.onnx"))
    c = web.app.test_client()
    r = c.post("/api/diagnose", data={"images": (png(), "a.png")}, content_type="multipart/form-data")
    assert r.status_code == 503 and "Model file not found" in r.get_json()["error"]
    assert c.get("/healthz").get_json()["status"] == "degraded"
