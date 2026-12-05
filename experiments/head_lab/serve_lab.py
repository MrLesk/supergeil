"""Serve the interactive Three.js Photorealistic Head Lab on http://127.0.0.1:7765."""

from pathlib import Path
from flask import Flask, send_from_directory

ROOT = Path("/Users/alex/projects/supergeil")
LAB = ROOT / "experiments" / "head_lab"

app = Flask(__name__)


@app.get("/")
def index():
    return send_from_directory(LAB, "mirror_preview.html")


@app.get("/three/<path:filename>")
def three_files(filename):
    return send_from_directory(ROOT / "node_modules" / "three", filename)


@app.get("/lab_out/<path:filename>")
def lab_out(filename):
    return send_from_directory(LAB / "out", filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7765)
