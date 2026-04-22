from transformers import BlipProcessor, BlipForConditionGeneration
import os

model_name = "Salesforce/blip-image-captioning-base"
save_path = "./model_weights"

if not os.path.exists(save_path):
    print("Downloading Model Weights...")

    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionGeneration.from_pretrained(model_name)

    processor.save_pretrained(save_path)
    model.save_pretrained(save_path)