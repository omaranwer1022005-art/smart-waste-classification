from pathlib import Path
from typing import Union

import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from src.data.dataloader import load_class_mapping
from src.data.transforms import build_transforms
from src.models.waste_cnn import WasteCNN
from src.training.checkpoint import load_checkpoint
from src.utils.config import load_config, project_path
from src.utils.device import get_device

ImageInput = Union[str, Path, Image.Image]


class WastePredictor:
    """Load the trained waste classifier once and run single-image inference."""

    def __init__(self, config_path=None, checkpoint_path=None, device=None):
        self.config = load_config(config_path)
        self.device = torch.device(device) if device is not None else get_device()
        self.mapping = load_class_mapping()
        self.names = [name for name, _ in sorted(self.mapping.items(), key=lambda item: item[1])]

        self.model = WasteCNN(num_classes=len(self.mapping))
        path = Path(checkpoint_path) if checkpoint_path else project_path(self.config["model"]["checkpoint"])
        if not path.is_absolute():
            path = project_path(path)
        self.checkpoint = load_checkpoint(path, self.model, self.device)

        saved_mapping = self.checkpoint.get("class_to_idx")
        if saved_mapping and saved_mapping != self.mapping:
            raise ValueError("Checkpoint and configured class mappings differ.")

        _, self.transform = build_transforms(int(self.config["data"].get("image_size", 224)))
        self.model.eval()

    def _open_image(self, image: ImageInput) -> Image.Image:
        try:
            if isinstance(image, Image.Image):
                opened = image.copy()
            else:
                path = Path(image)
                if not path.is_file():
                    raise FileNotFoundError(f"Image not found: {path}")
                with Image.open(path) as source:
                    opened = source.copy()
            return ImageOps.exif_transpose(opened).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("The uploaded file is not a valid, readable image.") from exc

    @torch.inference_mode()
    def predict(self, image: ImageInput) -> dict:
        pil_image = self._open_image(image)
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        confidence, index = probabilities.max(dim=0)
        entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum().item()

        inference_cfg = self.config.get("inference", {})
        min_confidence = float(inference_cfg.get("min_confidence", 0.0))
        max_entropy = float(inference_cfg.get("max_entropy", float("inf")))
        accepted = float(confidence) >= min_confidence and entropy <= max_entropy
        candidate = self.names[int(index)]

        return {
            "accepted": bool(accepted),
            "label": candidate if accepted else None,
            "candidate": candidate,
            "confidence": float(confidence),
            "entropy": float(entropy),
            "probabilities": {name: float(probabilities[i]) for i, name in enumerate(self.names)},
            "message": (
                "Prediction passed the configured confidence/entropy heuristic."
                if accepted
                else "The prediction did not pass the configured uncertainty heuristic. The top class is shown as a candidate, not a confirmed result."
            ),
        }
