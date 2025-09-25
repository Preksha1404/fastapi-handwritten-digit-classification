import io
import pickle
import numpy as np
import pandas as pd
from PIL import Image
from PIL import ImageOps

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

with open("mnist_model.pkl", "rb") as f:
    model = pickle.load(f)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "Welcome to Handwritten Digit Classifier API!"}

@app.post("/predict-image/")
async def predict_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("L")
    image = ImageOps.invert(image)
    image = image.resize((28, 28))
    image_array = np.array(image).reshape(1, -1)

    df = pd.DataFrame(image_array, columns=model.feature_names_in_)

    prediction = model.predict(df)
    return {"digit": int(prediction[0])}