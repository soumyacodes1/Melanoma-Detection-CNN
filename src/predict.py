"""Inference script for classifying skin lesion images with a trained CNN model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import tensorflow as tf

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "melanoma_cnn_model.keras"
DEFAULT_CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
DEFAULT_IMG_SIZE = (128, 128)


def load_and_preprocess_image(image_path: Path, target_size: tuple[int, int]) -> np.ndarray:
    """Load an image from disk, resize it, and normalize pixel values to [0, 1]."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with Image.open(image_path) as img:
        resized = img.convert("RGB").resize(target_size)

    image_array = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


def format_prediction(
    raw_output: np.ndarray,
    class_names: list[str],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Convert raw model output into a class prediction and confidence breakdown."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Threshold must be between 0.0 and 1.0, got {threshold}.")

    scores = np.squeeze(raw_output)

    if scores.ndim == 0 or scores.size == 1:
        if len(class_names) != 2:
            raise ValueError("Binary model output requires exactly 2 class names.")
        positive_prob = float(np.ravel(scores)[0])
        predicted_idx = int(positive_prob >= threshold)
        probabilities = {
            class_names[0]: 1.0 - positive_prob,
            class_names[1]: positive_prob,
        }
        return {
            "predicted_class": class_names[predicted_idx],
            "confidence": probabilities[class_names[predicted_idx]],
            "probabilities": probabilities,
        }

    probs = np.ravel(scores).astype(float)
    if len(class_names) != probs.size:
        raise ValueError(
            f"Expected {probs.size} class names for model output, got {len(class_names)}."
        )

    # Apply softmax only if the model output is not already a probability distribution.
    if np.any(probs < 0.0) or not np.isclose(np.sum(probs), 1.0, atol=1e-3):
        exp_scores = np.exp(probs - np.max(probs))
        probs = exp_scores / np.sum(exp_scores)

    predicted_idx = int(np.argmax(probs))
    probabilities = {name: float(prob) for name, prob in zip(class_names, probs)}
    return {
        "predicted_class": class_names[predicted_idx],
        "confidence": float(probs[predicted_idx]),
        "probabilities": probabilities,
    }


def predict_image(
    image_path: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    target_size: tuple[int, int] = DEFAULT_IMG_SIZE,
    class_names: list[str] | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Load a trained Keras model and predict the class of a single skin lesion image."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    labels = class_names or DEFAULT_CLASS_NAMES
    model = tf.keras.models.load_model(model_path)
    image_batch = load_and_preprocess_image(image_path, target_size)
    raw_output = model.predict(image_batch, verbose=0)
    return format_prediction(raw_output, labels, threshold=threshold)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for skin lesion inference."""
    parser = argparse.ArgumentParser(description="Predict skin lesion class using a trained CNN.")
    parser.add_argument("--image", type=Path, required=True, help="Path to the input image.")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to the trained Keras model (.keras or .h5). Default: {DEFAULT_MODEL_PATH}",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        default=DEFAULT_IMG_SIZE,
        metavar=("WIDTH", "HEIGHT"),
        help=(
            "Target image size (width height) expected by the model. "
            f"Default: {DEFAULT_IMG_SIZE[0]} {DEFAULT_IMG_SIZE[1]}"
        ),
    )
    parser.add_argument(
        "--class-names",
        nargs="+",
        default=DEFAULT_CLASS_NAMES,
        help=(
            "Ordered class labels matching model output. "
            f"Default: {' '.join(DEFAULT_CLASS_NAMES)}"
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold for single-output binary models. Default: 0.5",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for running image prediction."""
    args = parse_args()
    result = predict_image(
        image_path=args.image,
        model_path=args.model,
        target_size=(args.img_size[0], args.img_size[1]),
        class_names=args.class_names,
        threshold=args.threshold,
    )
    print(f"Predicted Class: {result['predicted_class']} ({result['confidence']:.2%})")
    for label, prob in result["probabilities"].items():
        print(f"  {label}: {prob:.4f}")


if __name__ == "__main__":
    main()
