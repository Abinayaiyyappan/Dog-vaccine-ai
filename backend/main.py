from fastapi import FastAPI, UploadFile, File
import shutil

from ai_model.preprocess import preprocess_image
from ai_model.model import extract_embedding

app = FastAPI()
@app.get("/")
def root():
    return {"message": "Dog Vaccination AI Backend is running"}

@app.post("/test_upload")
async def test_upload(file: UploadFile = File(...)):
    file_path = f"temp_{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    img = preprocess_image(file_path)
    embedding = extract_embedding(img)

    return {
        "message": "Image processed successfully",
        "embedding_length": len(embedding)
    }
    return {
    "status": "success",
    "embedding_length": len(embedding),
    "message": "Dog nose embedding generated successfully"
}

