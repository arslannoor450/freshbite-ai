from io import BytesIO
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from backend.app.services.freshness_recognition import get_freshness_recognizer
from backend.app.services.ingredient_recognition import (
    get_ingredient_recognizer,
)
from backend.app.services.recipe_generation import (
    OLLAMA_MODEL,
    generate_freshness_explanation,
)

router = APIRouter(prefix="/ingredients", tags=["Ingredients"])

MAX_IMAGE_SIZE = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000

SUPPORTED_FORMATS = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}


@router.post("/analyze-image")
async def analyze_ingredient_image(
    file: Annotated[UploadFile, File()],
):
    content = await file.read(MAX_IMAGE_SIZE + 1)

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    if len(content) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image must not exceed 10 MB.",
        )

    try:
        with Image.open(BytesIO(content)) as image:
            image_format = image.format

            if image_format not in SUPPORTED_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Only JPEG, PNG and WEBP images are supported.",
                )

            width, height = image.size

            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions exceed the allowed limit.",
                )

            image.verify()

        with Image.open(BytesIO(content)) as image:
            inference_image = image.convert("RGB")

    except HTTPException:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
    ):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image.",
        ) from None

    try:
        recognizer = get_ingredient_recognizer()
    except (FileNotFoundError, OSError, RuntimeError, ValueError):
        raise HTTPException(
            status_code=503,
            detail="Ingredient recognition model is unavailable.",
        ) from None

    try:
        result = await run_in_threadpool(
            recognizer.predict,
            inference_image,
        )
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(
            status_code=500,
            detail="Ingredient recognition failed.",
        ) from None

    return {
        "filename": file.filename,
        "format": image_format,
        "content_type": SUPPORTED_FORMATS[image_format],
        "width": width,
        "height": height,
        "size_bytes": len(content),
        "analysis_status": "completed",
        "ingredients": result["predictions"],
        "top_candidates": result["top_candidates"],
        "threshold": result["threshold"],
        "model": result["model"],
        "message": "Ingredient recognition completed successfully.",
    }



@router.post("/analyze-freshness")
async def analyze_freshness(
    file: Annotated[UploadFile, File()],
):

    content = await file.read(MAX_IMAGE_SIZE + 1)

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    if len(content) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image must not exceed 10 MB.",
        )

    try:
        with Image.open(BytesIO(content)) as image:
            image_format = image.format

            if image_format not in SUPPORTED_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Only JPEG, PNG and WEBP images are supported.",
                )

            width, height = image.size

            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions exceed the allowed limit.",
                )

            image.verify()

        with Image.open(BytesIO(content)) as image:
            inference_image = image.convert("RGB")

    except HTTPException:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
    ):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image.",
        ) from None

    try:
        recognizer = get_freshness_recognizer()
    except (FileNotFoundError, OSError, RuntimeError, ValueError):
        raise HTTPException(
            status_code=503,
            detail="Freshness recognition model is unavailable.",
        ) from None

    try:
        result = await run_in_threadpool(
            recognizer.predict,
            inference_image,
        )
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(
            status_code=500,
            detail="Freshness assessment failed.",
        ) from None

    explanation = await run_in_threadpool(
        generate_freshness_explanation,
        result["condition"],
        result["confidence"],
        result["class_probabilities"],
    )

    if explanation:
        result["condition_explanation"] = explanation
        result["explanation_model"] = OLLAMA_MODEL

    return {
        "filename": file.filename,
        "format": image_format,
        "content_type": SUPPORTED_FORMATS[image_format],
        "width": width,
        "height": height,
        "size_bytes": len(content),
        "analysis_status": "completed",
        "freshness": result,
        "message": "Visual freshness assessment completed.",
    }
