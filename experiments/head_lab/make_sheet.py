"""Build a visual comparison sheet pairing ground-truth normalized selfies with 3D renders."""

import sys
from pathlib import Path
from PIL import Image, ImageDraw


def load_on_studio_bg(path: Path, size: int = 640) -> Image.Image:
    im = Image.open(path).convert("RGBA")
    im.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (240, 242, 247, 255))
    ox = (size - im.width) // 2
    oy = (size - im.height) // 2
    canvas.alpha_composite(im, (ox, oy))
    return canvas.convert("RGB")


def crop_zoom(path: Path, size: int = 640) -> Image.Image:
    im = Image.open(path).convert("RGBA")
    w, h = im.size
    # Crop around eyes, nose bridge, and cheek pores
    box = (int(w * 0.24), int(h * 0.26), int(w * 0.76), int(h * 0.78))
    cropped = im.crop(box).resize((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (240, 242, 247, 255))
    canvas.alpha_composite(cropped, (0, 0))
    return canvas.convert("RGB")


def main():
    render_dir = Path(sys.argv[1]).resolve()
    out_path = Path(sys.argv[2]).resolve()
    root = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else Path("/Users/alex/projects/supergeil")
    tile = 560
    pad = 16
    header = 34

    top_row = [
        ("GT Front (Normalized)", load_on_studio_bg(root / "selfie_front_normalized.png", tile)),
        ("GT Left +29 deg", load_on_studio_bg(root / "selfie_left_normalized.png", tile)),
        ("GT Right -31 deg", load_on_studio_bg(root / "selfie_right_normalized.png", tile)),
        ("GT Face/Eye Zoom", crop_zoom(root / "selfie_front_normalized.png", tile)),
        ("3D Back 135 deg", load_on_studio_bg(render_dir / "back_quarter.png", tile)),
    ]
    bot_row = [
        ("3D Render Front", load_on_studio_bg(render_dir / "front.png", tile)),
        ("3D Render Left +29 deg", load_on_studio_bg(render_dir / "left.png", tile)),
        ("3D Render Right -31 deg", load_on_studio_bg(render_dir / "right.png", tile)),
        ("3D Render Face/Eye Zoom", load_on_studio_bg(render_dir / "zoom_eyes.png", tile)),
    ]

    cols = 5
    width = cols * tile + (cols + 1) * pad
    height = 2 * (tile + header) + 3 * pad
    sheet = Image.new("RGB", (width, height), (24, 26, 32))
    draw = ImageDraw.Draw(sheet)

    for col, (label, img) in enumerate(top_row):
        x = pad + col * (tile + pad)
        y = pad
        draw.text((x + 6, y + 8), label, fill=(225, 230, 240))
        sheet.paste(img, (x, y + header))

    for col, (label, img) in enumerate(bot_row):
        x = pad + col * (tile + pad)
        y = 2 * pad + tile + header
        draw.text((x + 6, y + 8), label, fill=(140, 220, 180))
        sheet.paste(img, (x, y + header))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=95)
    print(f"Saved comparison sheet to {out_path}")


if __name__ == "__main__":
    main()
