"""Run the Supergeil preview on the local Mac."""

import argparse
import base64
import io
import os
from pathlib import Path
from threading import Lock

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent
(ROOT / "models").mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "models" / "matplotlib"))

from reconstruction import (
    EMBEDDING, LANDMARKER, PreviewError, detect_photos, face_preview, find_flame,
    fit_head, load_flame, read_photo, textured_head,
)
from normalization import available as normalization_available, normalize_portrait

app = Flask(__name__, static_folder="preview", static_url_path="/preview")
app.config.update(MAX_CONTENT_LENGTH=65 * 1024 * 1024, TRUSTED_HOSTS=["127.0.0.1", "localhost"])
normalization_lock = Lock()


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/three/<path:filename>")
def three(filename):
    return send_from_directory(ROOT / "node_modules" / "three", filename)


@app.get("/api/status")
def status():
    return jsonify(
        mediapipe=LANDMARKER.is_file(),
        flame=find_flame() is not None,
        mapping=EMBEDDING.is_file(),
        normalization=normalization_available(),
    )


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify(error="The selected photos exceed 65 MB total. Try smaller copies."), 413


def encoded_image(image, format):
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return base64.b64encode(buffer.getbuffer()).decode("ascii")


@app.post("/api/normalize")
def normalize():
    if request.headers.get("X-Supergeil-Local") != "preview":
        return jsonify(error="Open the local preview to submit photos."), 403
    files = request.files.getlist("photo")
    if len(files) != 1:
        return jsonify(error="Choose one photo to normalize."), 400
    if not normalization_available():
        return jsonify(error="The local image editor is not ready. See the README for setup."), 503
    if not normalization_lock.acquire(blocking=False):
        return jsonify(error="Another photo is being normalized. Try again when it finishes."), 409
    try:
        original, normalized = normalize_portrait(files[0])
    except PreviewError as error:
        return jsonify(error=str(error)), 422
    finally:
        normalization_lock.release()
    original.thumbnail((512, 512))
    response = jsonify(original=encoded_image(original, "JPEG"), normalized=encoded_image(normalized, "PNG"))
    response.headers["Cache-Control"] = "no-store"
    return response


@app.post("/api/head")
def generate_head():
    if request.headers.get("X-Supergeil-Local") != "preview":
        return jsonify(error="Open the local preview to submit photos."), 403
    files = request.files.getlist("photo")
    mode = request.form.get("mode")
    if mode not in {"flame", "face"} or not 1 <= len(files) <= 3 or (mode == "face" and len(files) != 1):
        return jsonify(error="Choose one front photo and up to two additional angles for FLAME."), 400
    path = find_flame() if mode == "flame" else None
    if mode == "flame" and path is None:
        return jsonify(error="Download FLAME 2023 Open and leave FLAME2023Open.zip in Downloads or models."), 422
    try:
        # Fit landmarks on the source uploads. Normalized images supply only texture pixels.
        photos = detect_photos(files)
        for index, photo in enumerate(photos):
            texture = request.files.get(f"texture-{index}")
            if texture is not None:
                image = read_photo(texture, index + 1)
                if image.size != photo.image.size:
                    raise PreviewError("A normalized photo has the wrong size. Normalize the current photo again.")
                photo.image = image
        if mode == "face":
            model = face_preview(photos[0])
        else:
            vertices, faces, basis = load_flame(path, path.stat().st_mtime_ns)
            fitted, views = fit_head(vertices, faces, basis, photos)
            model = textured_head(fitted, faces, photos, views)
    except PreviewError as error:
        return jsonify(error=str(error)), 422
    return app.response_class(model, mimetype="model/gltf-binary", headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7760)
    app.run(host="127.0.0.1", port=parser.parse_args().port)
