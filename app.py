from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import time

# -----------------------
# APP INIT
# -----------------------
app = FastAPI(title="Age Gender Predictor API")

# -----------------------
# CORS (Frontend connect)
# -----------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # production me domain specify karna
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------
# LOAD MODEL (ONCE)
# -----------------------
MODEL_PATH = "model.h5"

try:
    model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False,
    safe_mode=False
)

    print("✅ Model Loaded Successfully")
except Exception as e:
    raise RuntimeError(f"❌ Model load failed: {e}")

IMG_SIZE = 128

# -----------------------
# PREPROCESS FUNCTION
# -----------------------
def preprocess(image: Image.Image):
    image = image.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(image)/255.0
    img = np.expand_dims(img, axis=0)
    return img

# -----------------------
# ROOT ENDPOINT
# -----------------------
@app.get("/")
def home():
    return {"status": "API running"}

# -----------------------
# PREDICTION ENDPOINT
# -----------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if not file.content_type.startswith("image"):
        raise HTTPException(status_code=400, detail="File must be image")

    try:
        start = time.time()

        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        img = preprocess(image)

        age, gender = model.predict(img)

        inference_time = round(time.time() - start, 3)

        return {
            "success": True,
            "age": round(float(age[0][0]),2),
            "gender": "Female" if gender[0][0] > 0.5 else "Male",
            "confidence": round(float(gender[0][0]),3),
            "inference_time_sec": inference_time
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


import uvicorn
import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)
