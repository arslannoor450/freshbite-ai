import torch
import os
import sys
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
from .model import create_classifier


def predict_ingredients(image_tensor, model, ingredient_list, threshold=0.5, device="cuda"):
    """
    Run inference on a batch of images and return predicted ingredient names.

    Args:
        image_tensor: Tensor of shape (B, C, H, W) with normalized images.
        model: Trained classifier model.
        ingredient_list: List of ingredient class names ordered by model output index.
        threshold: Probability threshold for binary prediction (default 0.5).
        device: Torch device to run inference on.

    Returns:
        List of lists, where each inner list contains the predicted ingredient names for one image.
    """
    model.eval()
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        logits = model(image_tensor)
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).long().cpu().numpy()

    result = []
    for pred in preds:
        ingredients = [ingredient_list[i] for i, v in enumerate(pred) if v == 1]
        result.append(ingredients)
    return result


def load_model_and_vocab(checkpoint_path, device):
    """
    Load a trained model and ingredient vocabulary from a checkpoint file.

    The checkpoint is expected to contain the key 'ingredient_list' (a list of class names).
    If the key is missing, falls back to loading an external ingredient_dict.pkl file
    located in the same directory as the checkpoint (for backward compatibility).

    Args:
        checkpoint_path: Path to the saved model checkpoint (.pth or .pth.tar).
        device: Torch device to load the model onto.

    Returns:
        model: The loaded model in evaluation mode.
        ingredient_list: List of ingredient class names.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Extract vocabulary directly from the checkpoint if available
    if "ingredient_list" in checkpoint:
        ingredient_list = checkpoint["ingredient_list"]
    else:
        # Fallback: try to load from ingredient_dict.pkl next to the checkpoint
        import pickle
        import warnings
        vocab_path = os.path.join(os.path.dirname(checkpoint_path), "ingredient_dict.pkl")
        if not os.path.exists(vocab_path):
            raise FileNotFoundError(
                "ingredient_list not found in checkpoint and ingredient_dict.pkl not found "
                f"at {vocab_path}. Please provide a checkpoint that contains 'ingredient_list'."
            )
        with open(vocab_path, "rb") as f:
            vocab = pickle.load(f)
        ingredient_list = vocab["ingredient_list"]
        warnings.warn("Using ingredient list from external .pkl file; consider updating your checkpoint.")

    num_classes = len(ingredient_list)

    # Create model with the correct number of output classes and load weights
    model = create_classifier(num_ingredients=num_classes, checkpoint_path=None)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device)
    model.eval()
    return model, ingredient_list


def get_default_transform(img_size=640):
    """
    Return a torchvision transform that resizes, converts to tensor, and normalizes
    using ImageNet statistics (same as training).
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


def predict_from_path(image_path, model, ingredient_list, device, threshold=0.5):
    """
    Predict ingredients for a single image file.

    Args:
        image_path: Path to the input image.
        model: Trained model.
        ingredient_list: List of ingredient names.
        device: Torch device.
        threshold: Confidence threshold.

    Returns:
        Tuple of (predicted_ingredients, probabilities_array, original_PIL_image).
    """
    transform = get_default_transform()
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits).cpu().numpy()[0]

    preds = [ingredient_list[i] for i, p in enumerate(probs) if p > threshold]
    return preds, probs, img

def draw_predictions_on_image(image, ingredients, probs, ingredient_list, threshold=0.5):
    """
    Create a new image with a white footer area below the original photo.
    Predicted ingredients are listed in the footer with a large, readable font.
    If none are above the threshold, the top‑5 probabilities are shown instead.
    """
    # Prepare text lines
    if not ingredients:
        top_indices = probs.argsort()[-5:][::-1]
        lines = [
            "No ingredients above threshold. Top predictions:",
            ", ".join(f"{ingredient_list[i]} ({probs[i]:.2f})" for i in top_indices)
        ]
    else:
        lines = [", ".join(f"{ingr} ({probs[ingredient_list.index(ingr)]:.2f})" for ingr in ingredients)]

    # Font settings – try to get a nice TrueType font, fallback to default
    font_size = 24
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    # Calculate required height for the footer
    # We'll use one line height per predicted line plus padding
    line_height = font_size + 8
    footer_height = line_height * len(lines) + 40  # 20px padding top & bottom

    # Create a new white canvas
    new_width = image.width
    new_height = image.height + footer_height
    canvas = Image.new("RGB", (new_width, new_height), color=(255, 255, 255))
    # Paste original image at the top
    canvas.paste(image, (0, 0))

    # Draw text on the white footer
    draw = ImageDraw.Draw(canvas)
    y = image.height + 20
    for line in lines:
        draw.text((10, y), line, fill=(0, 0, 0), font=font)
        y += line_height

    return canvas

def get_image_files(path):
    """
    If path is a directory, return a sorted list of image file paths inside it.
    If path is a file, return a list containing that single path.
    """
    if os.path.isdir(path):
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
        files = []
        for fname in os.listdir(path):
            ext = os.path.splitext(fname)[1].lower()
            if ext in exts:
                files.append(os.path.join(path, fname))
        return sorted(files)
    elif os.path.isfile(path):
        return [path]
    else:
        raise FileNotFoundError(f"Path not found: {path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Food ingredient classifier inference")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to an input image or a folder of images")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to the model checkpoint (contains ingredient_list)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Confidence threshold for positive prediction")
    parser.add_argument("--mode", type=str, choices=["text", "image"], default="text",
                        help="'text' prints ingredients, 'image' saves annotated photo(s)")
    parser.add_argument("--output_dir", type=str, default="predictions",
                        help="Directory for annotated images (only used with --mode image)")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run inference on: 'cuda' or 'cpu'")
    args = parser.parse_args()

    # 1. Load model and ingredient list from checkpoint
    device = torch.device(args.device)
    model, ingredient_list = load_model_and_vocab(args.checkpoint, device)

    # 2. Gather images to process
    image_paths = get_image_files(args.image)
    if not image_paths:
        print("No images found.")
        sys.exit(1)

    # 3. Process each image
    for img_path in image_paths:
        preds, probs, image = predict_from_path(img_path, model, ingredient_list, device, args.threshold)

        if args.mode == "text":
            print(f"{img_path}: {', '.join(preds) if preds else 'No ingredients detected'}")
        else:  # image mode
            os.makedirs(args.output_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            out_path = os.path.join(args.output_dir, f"{base_name}_pred.jpg")
            annotated = draw_predictions_on_image(image, preds, probs, ingredient_list, args.threshold)
            annotated.save(out_path)
            print(f"Annotated image saved to {out_path}")