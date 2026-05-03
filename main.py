import io
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

app = FastAPI(title="BLIP Image Captioning API")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading model to {device}...")

MODEL_PATH = './model_weights'
processor = BlipProcessor.from_pretrained(MODEL_PATH)
model = BlipForConditionalGeneration.from_pretrained(MODEL_PATH).to(device)

# Schema for the incoming JSON request
class ImageRequest(BaseModel):
    image_url: str

@app.post("/caption")
async def generate_caption(request: ImageRequest):
    try:
        # Fetch image from URL
        response = requests.get(request.image_url, stream=True, timeout=10)
        response.raise_for_status()
        raw_image = Image.open(io.BytesIO(response.content)).convert('RGB')

        # Process image
        inputs = processor(raw_image, return_tensors="pt").to(device)

        # Generate Caption
        out = model.generate(**inputs)
        caption = processor.decode(out[0], skip_special_tokens=True)

        return {"caption": caption, "status": "success"}

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "healthy"}
