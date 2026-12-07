from functools import lru_cache
from pathlib import Path

import timm
import torch
from PIL import Image
from safetensors.torch import load_file
from torch import nn
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[3]
WEIGHTS_PATH = PROJECT_ROOT / "models" / "ingredient_recognition" / "model.safetensors"

INGREDIENT_LABELS = [
    "almond", "apple", "asparagus", "avocado", "banana",
    "beans", "biscuit", "bread", "broccoli", "cabbage",
    "cake", "carrot", "cashew", "cauliflower", "celery stick",
    "cheese butter", "chicken duck", "chocolate", "cilantro mint",
    "coffee", "corn", "crab", "cucumber", "date", "egg",
    "eggplant", "fish", "french fries", "garlic", "ginger",
    "grape", "ice cream", "juice", "kiwi", "lamb",
    "lemon", "lettuce", "mango", "meat", "melon",
    "milk", "mushroom", "noodle", "okra", "olives",
    "onion", "orange", "pasta", "peach", "peanut",
    "pear", "peas", "pepper", "pineapple", "pizza",
    "pork", "potato", "pumpkin", "rice", "salad",
    "sauce", "sausage", "seaweed", "shellfish", "shrimp",
    "soup", "spring onion", "sprouts", "steak", "strawberry",
    "tea", "tofu", "tomato", "watermelon", "wonton dumplings",
]


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attention = self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        return self.sigmoid(attention) * x


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(
            2, 1, kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        average = torch.mean(x, dim=1, keepdim=True)
        maximum, _ = torch.max(x, dim=1, keepdim=True)
        attention = self.conv(torch.cat([average, maximum], dim=1))
        return self.sigmoid(attention) * x


class CBAM(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channel_attention = ChannelAttention(channels)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        return self.spatial_attention(self.channel_attention(x))


class GeM(nn.Module):
    def __init__(self, p: float = 3, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return (
            x.clamp(min=self.eps)
            .pow(self.p)
            .mean(dim=[2, 3])
            .pow(1.0 / self.p)
        )


class CustomHead(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        hidden: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.cbam = CBAM(in_channels)
        self.pool = GeM(p=3)
        self.fc1 = nn.Linear(in_channels, hidden)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, num_classes)

    def forward(self, x):
        x = self.cbam(x)
        x = self.pool(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        return self.fc2(x)


class IngredientRecognizer:
    def __init__(self):
        if not WEIGHTS_PATH.is_file():
            raise FileNotFoundError(
                f"Ingredient model weights not found: {WEIGHTS_PATH}"
            )

        self.device = torch.device("cpu")
        self.transform = transforms.Compose([
            transforms.Resize((640, 640)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self.model = timm.create_model(
            "convnext_tiny",
            pretrained=False,
        )

        self.model.head = CustomHead(
            in_channels=self.model.num_features,
            num_classes=len(INGREDIENT_LABELS),
        )

        state_dict = load_file(str(WEIGHTS_PATH), device="cpu")
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def _get_inference_views(self, image: Image.Image):
        width, height = image.size
        side = min(width, height)
        max_offset = max(width, height) - side

        views = [("full_image", image)]

        if max_offset > 0:
            offsets = sorted({
                0,
                max_offset // 2,
                max_offset,
            })

            for index, offset in enumerate(offsets, start=1):
                if width > height:
                    crop = image.crop(
                        (offset, 0, offset + side, side)
                    )
                else:
                    crop = image.crop(
                        (0, offset, side, offset + side)
                    )

                views.append((f"square_crop_{index}", crop))

        return views

    @torch.inference_mode()
    def predict(self, image: Image.Image, threshold: float = 0.5):
        image = image.convert("RGB")
        views = self._get_inference_views(image)

        tensors = torch.stack([
            self.transform(view)
            for _, view in views
        ]).to(self.device)

        logits = self.model(tensors)
        view_probabilities = torch.sigmoid(logits)
        probabilities = view_probabilities.mean(dim=0)

        def get_top_candidates(scores, limit=5):
            indices = torch.argsort(scores, descending=True)[:limit]
            return [
                {
                    "name": INGREDIENT_LABELS[index],
                    "confidence": round(float(scores[index]), 4),
                }
                for index in indices
            ]

        predictions = [
            {
                "name": INGREDIENT_LABELS[index],
                "confidence": round(float(probabilities[index]), 4),
            }
            for index in range(len(INGREDIENT_LABELS))
            if float(probabilities[index]) >= threshold
        ]

        predictions.sort(
            key=lambda item: item["confidence"],
            reverse=True,
        )

        return {
            "predictions": predictions,
            "top_candidates": get_top_candidates(probabilities),
            "threshold": threshold,
            "model": "ConvNeXt-Food-CLF-75",
            "inference": {
                "strategy": "full_image+square_crops",
                "views": len(views),
                "view_predictions": [
                    {
                        "view": name,
                        "top_candidates": get_top_candidates(scores),
                    }
                    for (name, _), scores in zip(views, view_probabilities)
                ],
            },
        }



@lru_cache(maxsize=1)
def get_ingredient_recognizer():
    return IngredientRecognizer()
