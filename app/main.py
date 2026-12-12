"""Food-101 classifier service (FA23-BCS-006).
GET  /accuracy -> metrics of the model that is packaged in this image (metrics.json)
POST /predict  -> multipart field "image" -> {"label": ..., "confidence": ...}
"""
import io, json, os
from pathlib import Path
import torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException

HERE = Path(__file__).parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", HERE / "model"))
torch.set_num_threads(max(1, os.cpu_count() or 1))

METRICS = json.loads((MODEL_DIR / "metrics.json").read_text())
_ck = torch.load(MODEL_DIR / "model.pt", map_location="cpu")
CLASSES = _ck["classes"]
MODEL = models.resnet50(weights=None)
MODEL.fc = nn.Linear(MODEL.fc.in_features, len(CLASSES))
MODEL.load_state_dict(_ck["state_dict"])
MODEL.eval()
del _ck
TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
FIELDS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")

app = FastAPI(title="Food-101 classifier FA23-BCS-006")


@app.get("/")
def root():
    return {"service": "food101", "student_id": METRICS["student_id"], "model_version": METRICS["model_version"],
            "endpoints": ["GET /accuracy", "POST /predict (multipart field 'image')"]}


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in FIELDS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="field 'image' must be an image file")
    with torch.inference_mode():
        p = torch.softmax(MODEL(TF(img).unsqueeze(0)), dim=1)[0]
    conf, idx = p.max(0)
    return {"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)}
