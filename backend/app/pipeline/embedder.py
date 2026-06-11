import torch
from transformers import CLIPProcessor, CLIPModel

# Ingest underlying deep learning model layers and weights
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def compute_image_embedding(pil_image) -> list:
    # Convert image format matrices into tensors fit for transformer networks
    inputs = processor(images=pil_image, return_tensors="pt")
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)
    # Cast PyTorch numeric tensor graphs into simple float values inside a list array
    return image_features.detach().numpy()[0].tolist()

def compute_text_embedding(search_phrase: str) -> list:
    # Process written input descriptions into aligned dimensional parameters
    inputs = processor(text=search_phrase, return_tensors="pt", padding=True)
    with torch.no_grad():
        text_features = model.get_text_features(**inputs)
    return text_features.detach().numpy()[0].tolist()