"""
Train YOLO on DsPCBSD+ and export best.onnx + classes.json for the web app.

Run on Google Colab (Runtime > Change runtime type > T4 GPU), one cell at a time or as a script:
    !pip install -q ultralytics onnx onnxslim onnxruntime
    !python train_colab.py

Before running: download the DsPCBSD+ archive from the Figshare link in the Scientific Data paper
("A dataset for deep learning based detection of printed circuit board surface defect", 2024),
upload it to Colab, and set DATA_ZIP below. It must contain Data_YOLO/images/{train,val} and
Data_YOLO/labels/{train,val}.
"""
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

DATA_ZIP = "/content/DsPCBSD_plus.zip"      # <-- edit
WORK = Path("/content/pcb")
MODEL = "yolov8s.pt"                         # yolov8n.pt = smaller/faster, yolov8m.pt = more accurate
EPOCHS, IMGSZ, BATCH = 100, 640, 32

# Order MUST match the class ids in the dataset's label .txt files (checked below).
NAMES = ["short", "spur", "spurious_copper", "open", "mouse_bite",
         "hole_breakage", "conductor_scratch", "conductor_foreign_object",
         "base_material_foreign_object"]

WORK.mkdir(parents=True, exist_ok=True)
if not (WORK / "extracted").exists():
    with zipfile.ZipFile(DATA_ZIP) as z:
        z.extractall(WORK / "extracted")
yolo_dir = next((WORK / "extracted").rglob("Data_YOLO"))
print("dataset:", yolo_dir)

# --- sanity check: class-id histogram. Paper: Spur has the MOST instances, Short relatively few.
hist = Counter(int(l.split()[0]) for p in (yolo_dir / "labels" / "train").glob("*.txt")
               for l in p.read_text().splitlines() if l.strip())
for i, n in enumerate(NAMES):
    print(f"id {i} {n:30s} {hist.get(i, 0)}")
assert set(hist) <= set(range(len(NAMES))), "label ids outside 0..8: check NAMES / dataset"
print("Compare the counts with the paper (also check the COCO categories json if unsure) "
      "before trusting the class names.")

(WORK / "data.yaml").write_text(
    f"path: {yolo_dir}\ntrain: images/train\nval: images/val\nnames:\n"
    + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))

from ultralytics import YOLO  # noqa: E402

model = YOLO(MODEL)
model.train(data=str(WORK / "data.yaml"), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
            patience=25, cos_lr=True, project=str(WORK / "runs"), name="pcb", exist_ok=True)
metrics = model.val()
print("mAP50:", metrics.box.map50, "mAP50-95:", metrics.box.map)

best = YOLO(WORK / "runs" / "pcb" / "weights" / "best.pt")
onnx_path = best.export(format="onnx", imgsz=IMGSZ, opset=12, simplify=True, dynamic=False)

out = WORK / "deploy"
out.mkdir(exist_ok=True)
shutil.copy(onnx_path, out / "best.onnx")
(out / "classes.json").write_text(json.dumps([best.names[i] for i in range(len(best.names))]))
print("Download /content/pcb/deploy/best.onnx and classes.json into the repo's models/ folder.")
try:  # Colab only
    from google.colab import files
    files.download(str(out / "best.onnx"))
    files.download(str(out / "classes.json"))
except ImportError:
    pass
