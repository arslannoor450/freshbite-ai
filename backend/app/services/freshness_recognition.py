import base64
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[3]
WEIGHTS_PATH = (
    PROJECT_ROOT
    / "models"
    / "freshness"
    / "freshness_mobilenetv2_state_dict.pth"
)

FRESHNESS_LABELS = ["fresh", "stale"]


class FreshnessRecognizer:
    def __init__(self):
        if not WEIGHTS_PATH.is_file():
            raise FileNotFoundError(
                f"Freshness model weights not found: {WEIGHTS_PATH}"
            )

        self.device = torch.device("cpu")

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self.model = models.mobilenet_v2(weights=None)
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.model.last_channel, 2),
        )

        state_dict = torch.load(
            WEIGHTS_PATH,
            map_location="cpu",
            weights_only=True,
        )

        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

        self._activations = None
        self.model.features[-1].register_forward_hook(
            self._capture_activations
        )

    def _capture_activations(self, module, inputs, output):
        self._activations = output

    def _create_gradcam(self, image, predicted_index):
        self.model.zero_grad(set_to_none=True)
        gradients = {}

        with torch.enable_grad():
            tensor = self.transform(image).unsqueeze(0).to(self.device)
            logits = self.model(tensor)
            activation = self._activations

            if activation is None:
                raise RuntimeError("Grad-CAM activation was not captured.")

            activation.register_hook(
                lambda gradient: gradients.update({"value": gradient})
            )

            logits[0, predicted_index].backward()

            gradient = gradients.get("value")
            if gradient is None:
                raise RuntimeError("Grad-CAM gradients were not captured.")

            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))

            cam = F.interpolate(
                cam,
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
            )[0, 0]

            cam = cam.detach().cpu().numpy()
            cam -= cam.min()

            maximum = cam.max()
            if maximum > 0:
                cam /= maximum

        return self._encode_heatmap(image, cam)

    @staticmethod
    def _encode_heatmap(image, cam):
        size = image.size
        original = np.asarray(
            image.resize((224, 224)),
            dtype=np.float32,
        )

        values = np.clip(cam, 0, 1)

        red = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
        green = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
        blue = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)

        heatmap = np.stack([red, green, blue], axis=-1) * 255
        overlay = np.clip(
            original * 0.55 + heatmap * 0.45,
            0,
            255,
        ).astype(np.uint8)

        output = Image.fromarray(overlay).resize(size)

        buffer = BytesIO()
        output.save(buffer, format="PNG")

        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    def predict(self, image: Image.Image):
        image = image.convert("RGB")

        with torch.enable_grad():
            tensor = self.transform(image).unsqueeze(0).to(self.device)
            self.model.zero_grad(set_to_none=True)
            logits = self.model(tensor)
            probabilities = torch.softmax(logits.detach(), dim=1)[0]
            predicted_index = int(torch.argmax(probabilities))

        heatmap_url = self._create_gradcam(image, predicted_index)

        return {
            "condition": FRESHNESS_LABELS[predicted_index],
            "confidence": round(
                float(probabilities[predicted_index]),
                4,
            ),
            "class_probabilities": {
                label: round(float(probabilities[index]), 4)
                for index, label in enumerate(FRESHNESS_LABELS)
            },
            "model": "MobileNetV2-Fruit-Vegetable-Freshness",
            "assessment_type": "visual_estimate_with_gradcam",
            "condition_explanation": (
                "The image's overall visual pattern was closer to examples "
                "labelled stale during model training. Changes in colour, "
                "texture, or surface appearance can be relevant visual cues, "
                "but this model cannot identify which specific change occurred "
                "or determine when or how the produce became stale."
                if predicted_index == 1
                else
                "The image's overall visual pattern was closer to examples "
                "labelled fresh during model training. This is only a visual "
                "classification and does not establish that the food is safe "
                "to eat."
            ),
            "heatmap_url": heatmap_url,
            "explanation": (
                "Highlighted regions show image areas that influenced "
                "the model's prediction. They are not confirmed spoilage "
                "or mold locations."
            ),
            "safety_notice": (
                "Visual appearance cannot establish food safety."
            ),
        }


@lru_cache(maxsize=1)
def get_freshness_recognizer():
    return FreshnessRecognizer()
