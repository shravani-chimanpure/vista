"""YOLO (Ultralytics) ONNX inference without torch: letterbox -> onnxruntime -> NMS."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "best.onnx"))
CLASSES_PATH = Path(os.environ.get("CLASSES_PATH", ROOT / "models" / "classes.json"))


class ModelMissing(RuntimeError):
    pass


class Detector:
    def __init__(self, model_path=MODEL_PATH, classes_path=CLASSES_PATH,
                 conf=0.25, iou=0.45):
        if not Path(model_path).exists():
            raise ModelMissing(f"Model file not found: {model_path}. Train it and place best.onnx in models/.")
        self.names = json.loads(Path(classes_path).read_text())
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        self.size = int(h) if isinstance(h, int) else 640
        self.conf, self.iou = conf, iou

    def _letterbox(self, img):
        h, w = img.shape[:2]
        r = self.size / max(h, w)
        nh, nw = round(h * r), round(w * r)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, r, left, top

    def detect(self, img_bgr):
        h0, w0 = img_bgr.shape[:2]
        canvas, r, left, top = self._letterbox(img_bgr)
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.input_name: np.ascontiguousarray(x)})[0][0]
        nc = len(self.names)
        if out.shape[0] == 4 + nc:      # (4+nc, N) -> (N, 4+nc)
            out = out.T
        boxes, scores = out[:, :4], out[:, 4:4 + nc]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(scores)), cls]
        keep = conf >= self.conf
        boxes, conf, cls = boxes[keep], conf[keep], cls[keep]
        if len(boxes) == 0:
            return []
        xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                         boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], 1)
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - left) / r
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - top) / r
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w0)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h0)
        wh = np.stack([xyxy[:, 0], xyxy[:, 1], xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]], 1)
        idx = cv2.dnn.NMSBoxes(wh.tolist(), conf.tolist(), self.conf, self.iou)
        idx = np.array(idx).reshape(-1)
        return [{"class": self.names[int(cls[i])], "confidence": round(float(conf[i]), 4),
                 "bbox": [round(float(v), 1) for v in xyxy[i]]} for i in idx]


def annotate(img_bgr, detections):
    out = img_bgr.copy()
    t = max(1, round(max(out.shape[:2]) / 400))
    for i, d in enumerate(detections, 1):
        x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), t)
        label = f"D{i:02d} {d['class']} {d['confidence']:.2f}"
        cv2.putText(out, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * t, (0, 0, 255), t, cv2.LINE_AA)
    return out
