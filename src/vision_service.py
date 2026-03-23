"""Vision service for image description using BLIP model."""

import logging
from typing import Dict, List, Tuple
from io import BytesIO

import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

from config import Config

logger = logging.getLogger(__name__)


class VisionService:
    """Service for generating image descriptions and tags."""
    
    _instance = None
    _model = None
    _processor = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._model is None:
            self._load_model()
    
    def _load_model(self):
        """Load the BLIP model and processor."""
        logger.info(f"Loading vision model: {Config.VISION_MODEL}")
        
        self._processor = BlipProcessor.from_pretrained(Config.VISION_MODEL)
        self._model = BlipForConditionalGeneration.from_pretrained(
            Config.VISION_MODEL,
            torch_dtype=torch.float32
        )
        
        if torch.cuda.is_available():
            self._model = self._model.to("cuda")
            logger.info("Vision model loaded on GPU")
        else:
            logger.info("Vision model loaded on CPU")
    
    def _preprocess_image(self, image_data: bytes) -> Image.Image:
        """Preprocess image data into PIL Image."""
        image = Image.open(BytesIO(image_data))
        
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        return image
    
    def generate_caption(self, image_data: bytes) -> str:
        """Generate a caption for an image."""
        image = self._preprocess_image(image_data)
        
        inputs = self._processor(image, return_tensors="pt")
        
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        
        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_length=50,
                num_beams=5,
                early_stopping=True
            )
        
        caption = self._processor.decode(output[0], skip_special_tokens=True)
        return caption
    
    def generate_tags(self, image_data: bytes, num_tags: int = 3) -> List[str]:
        """Generate tags/keywords for an image using conditional generation."""
        image = self._preprocess_image(image_data)
        
        prompts = [
            "this image contains",
            "the main subject is",
            "this is a photo of"
        ]
        
        all_words = []
        
        for prompt in prompts:
            inputs = self._processor(image, text=prompt, return_tensors="pt")
            
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
            with torch.no_grad():
                output = self._model.generate(
                    **inputs,
                    max_length=20,
                    num_beams=3
                )
            
            text = self._processor.decode(output[0], skip_special_tokens=True)
            words = text.lower().replace(prompt.lower(), "").strip().split()
            all_words.extend(words)
        
        stop_words = {'a', 'an', 'the', 'is', 'are', 'of', 'in', 'on', 'with', 'and', 'or', 'to'}
        filtered_words = [w for w in all_words if w not in stop_words and len(w) > 2]
        
        word_counts = {}
        for word in filtered_words:
            word_counts[word] = word_counts.get(word, 0) + 1
        
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        tags = [word for word, _ in sorted_words[:num_tags]]
        
        if len(tags) < num_tags:
            for word in filtered_words:
                if word not in tags:
                    tags.append(word)
                if len(tags) >= num_tags:
                    break
        
        return tags[:num_tags]
    
    def describe_image(self, image_data: bytes) -> Dict:
        """
        Generate a complete description of an image.
        
        Returns:
            Dict with 'caption' and 'tags'
        """
        caption = self.generate_caption(image_data)
        tags = self.generate_tags(image_data)
        
        return {
            "caption": caption,
            "tags": tags
        }
    
    def describe_image_from_file(self, file_path: str) -> Dict:
        """Generate description from a file path."""
        with open(file_path, "rb") as f:
            image_data = f.read()
        return self.describe_image(image_data)
