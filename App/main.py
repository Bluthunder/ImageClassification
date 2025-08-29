# App/main.py
from fastapi import FastAPI, UploadFile, File
import shutil, os
from App.inference import InferencePipeline

app = FastAPI()

# Option A: local weights
pipeline = InferencePipeline(num_classes=10, local_weights_path="Models/model_final.pth")

# Option B: MLflow (uncomment and set correct URI)
# pipeline = InferencePipeline(num_classes=10, mlflow_model_uri="models:/ImageClassifier/Production")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    os.makedirs("temp", exist_ok=True)
    temp_path = f"temp/{file.filename}"
    with open(temp_path, "wb") as buf:
        shutil.copyfileobj(file.file, buf)
    pred = pipeline.predict(temp_path)
    os.remove(temp_path)
    return {"filename": file.filename, "prediction": pred}
