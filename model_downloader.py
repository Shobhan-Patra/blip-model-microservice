from transformers import BlipProcessor, BlipForConditionalGeneration
import os

model_name = "Salesforce/blip-image-captioning-base"
save_path = "./model_weights"

if not os.path.exists(save_path):
    print("Downloading Model Weights...")

    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name)

    processor.save_pretrained(save_path)
    model.save_pretrained(save_path)