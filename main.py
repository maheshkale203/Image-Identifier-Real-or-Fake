import base64
import io
import os
import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import transforms

from gradcam import GradCAM, overlay_heatmap
from model import AIImageDetector

# --------------------------------------------------------------------------
# Paths & constants
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, "weights", "model.pth")
FRONTEND_DIR = os.path.normpath(os.path.join(BASE_DIR, "frontend"))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["Real", "AI-Generated"]
IMG_SIZE = 224

PREPROCESS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# --------------------------------------------------------------------------
# App setup
# --------------------------------------------------------------------------
app = FastAPI(title="AI-Generated Image Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model: AIImageDetector = None
gradcam: GradCAM = None
MODEL_IS_TRAINED = False


@app.on_event("startup")
def load_model():
    global model, gradcam, MODEL_IS_TRAINED

    model = AIImageDetector(pretrained=False)

    if os.path.exists(WEIGHTS_PATH):
        state = torch.load(WEIGHTS_PATH, map_location=DEVICE)
        model.load_state_dict(state)
        MODEL_IS_TRAINED = True
        print(f"[INFO] Loaded trained weights from: {WEIGHTS_PATH}")
    else:
        MODEL_IS_TRAINED = False
        print(f"[WARNING] No trained weights found at: {WEIGHTS_PATH}")
        print("[WARNING] The server will still run, but predictions come from an")
        print("[WARNING] UNTRAINED head and are meaningless until you run train.py.")
        print("[WARNING] See README.md -> 'Train the model'.")

    model.to(DEVICE)
    model.eval()
    gradcam = GradCAM(model, model.target_layer)


def _encode_png_base64(image_bgr: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode image to PNG.")
    return base64.b64encode(buffer).decode("utf-8")


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "model_trained": MODEL_IS_TRAINED,
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file (PNG, JPG, etc).")

    raw_bytes = await file.read()
    try:
        pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read that file. Is it a valid image?")

    input_tensor = PREPROCESS(pil_image).unsqueeze(0).to(DEVICE)

    # Run inference + Grad-CAM together (Grad-CAM needs its own forward/backward pass).
    cam, probs, class_idx = gradcam.generate(input_tensor)

    # Build the heatmap on top of the SAME resized image the model actually saw,
    # so the highlighted regions line up pixel-for-pixel with the input.
    resized_rgb = np.array(pil_image.resize((IMG_SIZE, IMG_SIZE)))
    resized_bgr = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2BGR)
    overlay_bgr, heatmap_bgr = overlay_heatmap(cam, resized_bgr)

    label = CLASS_NAMES[class_idx]
    confidence = float(probs[class_idx]) * 100.0

    return JSONResponse(content={
        "label": label,
        "confidence": round(confidence, 2),
        "probabilities": {
            CLASS_NAMES[0]: round(float(probs[0]) * 100.0, 2),
            CLASS_NAMES[1]: round(float(probs[1]) * 100.0, 2),
        },
        "original_image": _encode_png_base64(resized_bgr),
        "heatmap_image": _encode_png_base64(heatmap_bgr),
        "overlay_image": _encode_png_base64(overlay_bgr),
        "model_trained": MODEL_IS_TRAINED,
    })


# --------------------------------------------------------------------------
# Static frontend (must be mounted LAST so it doesn't shadow /api routes)
# --------------------------------------------------------------------------
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
