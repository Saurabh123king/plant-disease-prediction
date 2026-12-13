import json
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from io import BytesIO

app = FastAPI()

# Allow your local frontend to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = tf.keras.models.load_model("model.keras")

with open("class_names.json", "r") as file:
    class_names = json.load(file)


@app.get("/")
def home():
    return {"message": "Plant disease prediction API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(status_code=400, detail="Please upload a JPG, PNG, or WebP image.")

    try:
        image_bytes = await file.read()
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        image = image.resize((224, 224))

        image_array = np.array(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)[0]
        best_index = int(np.argmax(predictions))

        return {
            "prediction": class_names[best_index],
            "confidence": round(float(predictions[best_index]) * 100, 2),
        }
    except Exception as error:
        raise HTTPException(status_code=400, detail=f"Could not process the image: {error}")