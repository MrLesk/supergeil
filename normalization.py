"""Transfer lighting from a local generative edit to the source portrait."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from reconstruction import MODELS, PreviewError, detect_photos, photo_mask

EDITOR = MODELS / "normalizer-env" / "bin" / "mflux-generate-flux2-edit"
WEIGHTS = MODELS / "flux2-klein-4b-q4"
CROP_SIZE = 512
ANCHORS = [33, 133, 362, 263, 168, 1, 4, 61, 291, 172, 397, 152]
PROMPT = (
    "Relight this exact portrait with soft, even, neutral white studio light. "
    "Lift heavy shadows and reduce harsh highlights on the face. Keep the same person, "
    "skin tone, skin texture, expression, hair, head angle, perspective, and framing. "
    "Keep all facial features and details in their original positions. Photographic, subtle lighting correction."
)


def available():
    assets = (
        "text_encoder/0.safetensors", "text_encoder/1.safetensors", "text_encoder/model.safetensors.index.json",
        "transformer/0.safetensors", "transformer/1.safetensors", "transformer/model.safetensors.index.json",
        "vae/0.safetensors", "vae/model.safetensors.index.json", "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
    )
    return EDITOR.is_file() and all((WEIGHTS / asset).is_file() for asset in assets)


def crop_box(photo):
    xy = photo.points[:, :2]
    low, high = xy.min(axis=0), xy.max(axis=0)
    width, height = photo.image.size
    side = min(int(np.ceil(1.65 * (high - low).max())), width, height)
    left, top = np.clip(np.rint((low + high - side) / 2), 0, [width - side, height - side]).astype(int)
    return int(left), int(top), int(left + side), int(top + side)


def run_editor(crop):
    with TemporaryDirectory(prefix="supergeil-relight-") as temporary:
        source = Path(temporary) / "portrait.png"
        output = Path(temporary) / "lighting.png"
        crop.save(source)
        command = [
            str(EDITOR), "--model", str(WEIGHTS), "--base-model", "flux2-klein-4b",
            "--image-paths", str(source), "--prompt", PROMPT, "--steps", "4", "--seed", "42",
            "--width", str(CROP_SIZE), "--height", str(CROP_SIZE), "--low-ram", "--no-exif",
            "--output", str(output),
        ]
        env = os.environ | {
            "HF_HOME": str(MODELS / "huggingface"),
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
        try:
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=180, env=env)
        except subprocess.TimeoutExpired as error:
            raise PreviewError("Local normalization took too long. You can try again or use the original photo.") from error
        except (OSError, subprocess.CalledProcessError) as error:
            # Keep diagnostics in the server terminal and private paths out of the web response.
            print((getattr(error, "stderr", None) or str(error))[-3000:], flush=True)
            raise PreviewError("The local image editor could not finish this photo. See the server terminal for details.") from error
        if not output.is_file():
            raise PreviewError("The local image editor did not return a photo.")
        try:
            return detect_photos([output])[0]
        except PreviewError as error:
            raise PreviewError("The edited lighting reference lost the face. Use the original for this view.") from error


def transfer_lighting(photo, crop, box, guide):
    left, top, right, bottom = box
    model_size = (CROP_SIZE, CROP_SIZE)
    target = (photo.points[ANCHORS, :2] - [left, top]) * (CROP_SIZE / (right - left))
    edited = guide.points[ANCHORS, :2]
    align, _ = cv2.estimateAffinePartial2D(edited, target, ransacReprojThreshold=8)
    if align is None:
        raise PreviewError("The lighting reference shifted the pose. Use the original for this view.")
    aligned_points = edited @ align[:, :2].T + align[:, 2]
    if np.median(np.linalg.norm(aligned_points - target, axis=1)) > 12:
        raise PreviewError("The lighting reference shifted the pose. Use the original for this view.")

    reference = cv2.warpAffine(np.asarray(guide.image), align, model_size, borderMode=cv2.BORDER_REPLICATE)
    # Transfer only broad changes in brightness. Pixel positions, details and color stay with the original.
    source_gray = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2GRAY).astype(np.float32)
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY).astype(np.float32)
    source_light = cv2.GaussianBlur(source_gray, (0, 0), 22)
    reference_light = cv2.GaussianBlur(reference_gray, (0, 0), 22)
    gain = np.clip((reference_light + 18) / (source_light + 18), 0.76, 1.27)
    gain = cv2.resize(gain, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)
    mask = photo_mask(photo)[top:bottom, left:right]
    pixels = np.array(photo.image)
    region = pixels[top:bottom, left:right]
    region[:] = np.rint(region * (1 + mask * (gain - 1))[..., None]).clip(0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


def normalize_portrait(upload):
    photo = detect_photos([upload])[0]
    box = crop_box(photo)
    crop = photo.image.crop(box).resize((CROP_SIZE, CROP_SIZE), Image.Resampling.LANCZOS)
    guide = run_editor(crop)
    # Use the same decoder convention as the head pipeline for pixels and EXIF orientation.
    return photo.image, transfer_lighting(photo, crop, box, guide)
