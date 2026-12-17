"""Flask web application for the Melanoma Detection Using CNN educational prototype."""

from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path
from typing import Any

from flask import Flask, render_template, request
from PIL import UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from src.predict import predict_image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "melanoma_cnn_model.keras"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_MB = 10

# Standard HAM10000 7-class diagnostic category labels matching src/predict.py order.
HAM10000_LABELS: dict[str, str] = {
    "akiec": "Actinic Keratoses / Intraepithelial Carcinoma",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis-like Lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


def is_allowed_file(filename: str) -> bool:
    """Return True if the filename has an allowed image extension."""
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def encode_image_data_uri(image_bytes: bytes, suffix: str) -> str:
    """Encode uploaded image bytes as a base64 data URI for inline preview."""
    mime_type = "image/png" if suffix.lower() == ".png" else "image/jpeg"
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def run_prediction(image_bytes: bytes, suffix: str) -> dict[str, Any]:
    """Save image bytes temporarily, call src/predict.py, and format results for display."""
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(image_bytes)
            temp_path = Path(temp_file.name)

        raw_result = predict_image(image_path=temp_path, model_path=MODEL_PATH)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()

    predicted_code = raw_result["predicted_class"]
    confidence = float(raw_result["confidence"])

    sorted_scores = [
        {
            "code": code,
            "name": HAM10000_LABELS.get(code, code),
            "probability": float(prob),
            "percentage": f"{float(prob) * 100:.2f}%",
            "bar_width": round(float(prob) * 100, 2),
        }
        for code, prob in sorted(
            raw_result["probabilities"].items(),
            key=lambda item: item[1],
            reverse=True,
        )
    ]

    return {
        "predicted_code": predicted_code,
        "predicted_name": HAM10000_LABELS.get(predicted_code, predicted_code),
        "confidence": confidence,
        "confidence_pct": f"{confidence * 100:.2f}%",
        "scores": sorted_scores,
    }


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error: RequestEntityTooLarge) -> tuple[str, int]:
    """Return a friendly message when an uploaded image exceeds MAX_UPLOAD_MB."""
    return (
        render_template(
            "index.html",
            error=f"Uploaded file is too large. Maximum allowed size is {MAX_UPLOAD_MB} MB.",
        ),
        413,
    )


@app.route("/", methods=["GET", "POST"])
def index() -> str:
    """Render the upload form and handle skin lesion image predictions."""
    if request.method == "GET":
        return render_template("index.html")

    uploaded_file = request.files.get("image")
    if uploaded_file is None or not uploaded_file.filename:
        return render_template("index.html", error="Please select an image file to upload.")

    filename = secure_filename(uploaded_file.filename)
    if not filename or not is_allowed_file(filename):
        return render_template(
            "index.html",
            error="Unsupported file format. Please upload a JPG, JPEG, or PNG image.",
        )

    image_bytes = uploaded_file.read()
    if not image_bytes:
        return render_template("index.html", error="The uploaded file is empty.")

    suffix = Path(filename).suffix.lower()
    try:
        prediction = run_prediction(image_bytes=image_bytes, suffix=suffix)
    except UnidentifiedImageError:
        return render_template(
            "index.html",
            error="Could not read the uploaded file as a valid image.",
        )
    except FileNotFoundError as exc:
        return render_template("index.html", error=str(exc))
    except Exception as exc:  # pragma: no cover - safeguard for unexpected runtime errors
        return render_template("index.html", error=f"Prediction failed: {exc}")

    return render_template(
        "index.html",
        prediction=prediction,
        image_data_uri=encode_image_data_uri(image_bytes, suffix),
        filename=filename,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT") or 5000)
    print(f"Starting Melanoma Detection Flask app using model: {MODEL_PATH}")
    print(f"Listening on http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
