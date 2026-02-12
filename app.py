from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import time
import os

# -----------------------
# APP INIT
# -----------------------
app = FastAPI(title="Age Gender Predictor API")

# -----------------------
# CORS
# -----------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------
# PATCH FOR OLD MODELS
# -----------------------
from keras.layers import InputLayer

class PatchedInputLayer(InputLayer):
    def __init__(self, *args, **kwargs):
        kwargs.pop("batch_shape", None)
        super().__init__(*args, **kwargs)

# -----------------------
# LOAD MODEL
# -----------------------
MODEL_PATH = "model.h5"

try:
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
        custom_objects={"InputLayer": PatchedInputLayer}
    )
    print("✅ Model Loaded Successfully")

except Exception as e:
    raise RuntimeError(f"❌ Model load failed: {e}")

IMG_SIZE = 128

# -----------------------
# PREPROCESS
# -----------------------
def preprocess(image: Image.Image):
    image = image.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(image)/255.0
    img = np.expand_dims(img, axis=0).astype("float32")
    return img

# -----------------------
# ROOT
# -----------------------
@app.get("/")
def home():
    return {"status": "API running"}

# -----------------------
# PREDICT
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

        # faster inference than predict()
        age, gender = model(img, training=False)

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


# -----------------------
# SERVER START
# -----------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=port)
