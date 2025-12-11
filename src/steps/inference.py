from __future__ import annotations

import base64
import io
import json
import logging
import os
from typing import Any, Dict, List, Tuple

import torch
from flask import Flask, jsonify, request
from PIL import Image

#######################################################
# Optional: replace this with your own multimodal model loader (e.g., GroundingDINO, CLIP, etc.)
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None
########################################################
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# --------------------------
# Global Model Holder
# --------------------------
model = None
device = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------------
# SageMaker Inference Contract
# --------------------------
def model_fn(model_dir: str) -> Any:
    """Load the multimodal detection model from /opt/ml/model.

    Args:
        model_dir: Path to model directory in SageMaker container.

    Returns:
        Loaded model object (e.g., YOLO, custom multimodal detector, etc.)
    """
    global model
    weights_path = os.path.join(model_dir, "model.pt")

    if YOLO:
        logger.info("Loading YOLO model from %s", weights_path)
        model = YOLO(weights_path)
        model.to(device)
        model.eval()
        logger.info("Model loaded successfully on %s", device)
        return model
    else:
        raise ImportError("Model framework not installed (e.g., ultralytics, groundingdino).")


def input_fn(request_body: bytes, content_type: str) -> Dict[str, Any]:
    """Deserialize incoming multimodal request.

    Args:
        request_body: Raw HTTP body.
        content_type: MIME type ('application/json', 'image/jpeg', etc.)

    Returns:
        Dictionary containing parsed inputs: {'image': PIL.Image, 'text': str or None, 'metadata': dict}
    """
    if content_type == "application/json":
        body = json.loads(request_body)
        img_b64 = body.get("image")
        if not img_b64:
            raise ValueError("Missing 'image' key in JSON payload.")
        img_bytes = base64.b64decode(img_b64)
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        text_prompt = body.get("text_prompt", None)
        metadata = body.get("metadata", {})
        return {"image": image, "text": text_prompt, "metadata": metadata}

    elif content_type in ["image/jpeg", "image/png"]:
        image = Image.open(io.BytesIO(request_body)).convert("RGB")
        return {"image": image, "text": None, "metadata": {}}

    else:
        raise ValueError(f"Unsupported content type: {content_type}")


def predict_fn(inputs: Dict[str, Any], model: Any) -> List[Dict[str, Any]]:
    """Run multimodal inference (image + text + metadata).

    Args:
        inputs: Dict containing 'image', optional 'text', and optional 'metadata'.
        model: Loaded detection model.

    Returns:
        List of detections with class, confidence, and bounding boxes.
    """
    image = inputs["image"]
    text_prompt = inputs.get("text")
    metadata = inputs.get("metadata", {})

    logger.info("Running multimodal inference with text prompt: %s", text_prompt)

    # Example logic: (adapt based on your model)
    # YOLOv8 currently doesn't take text, but you can extend this to GroundingDINO or CLIP-based models.
    results = model.predict(image, device=device, verbose=False)

    detections = []
    for r in results:
        for box in r.boxes:
            detections.append(
                {
                    "class": model.names[int(box.cls)],
                    "confidence": float(box.conf),
                    "bbox": [float(x) for x in box.xyxy[0].tolist()],
                    "text_prompt": text_prompt,
                    "metadata": metadata,
                }
            )
    logger.info("Inference complete: %d detections", len(detections))
    return detections


def output_fn(predictions: List[Dict[str, Any]], accept: str) -> str:
    """Serialize predictions.

    Args:
        predictions: Detection results.
        accept: Desired MIME type (usually application/json).

    Returns:
        JSON string of predictions.
    """
    if accept == "application/json":
        return json.dumps({"detections": predictions})
    else:
        raise ValueError(f"Unsupported accept type: {accept}")

#NOTE - why both? this is where stuff gets cool see README.md
# --------------------------
# Flask API Routes
# --------------------------
@app.route("/ping", methods=["GET"])
def ping() -> Tuple[str, int]:
    """Health check endpoint."""
    if model is None:
        return jsonify({"status": "model not loaded"}), 503
    return jsonify({"status": "healthy", "device": device}), 200


@app.route("/invocations", methods=["POST"])
def invocations() -> Tuple[str, int]:
    """SageMaker-compatible endpoint for multimodal object detection.

    Input Formats:
        - JSON: {"image": <base64>, "text_prompt": "find a dog", "metadata": {...}}
        - Raw image (image/jpeg or image/png)

    Returns:
        JSON with detections.
    """
    global model
    if model is None:
        model_fn("/opt/ml/model")

    try:
        inputs = input_fn(request.data, request.content_type)
        preds = predict_fn(inputs, model)
        response = output_fn(preds, "application/json")
        return response, 200
    except Exception as e:
        logger.exception("Inference failed: %s", e)
        return jsonify({"error": str(e)}), 500


@app.route("/visualize", methods=["POST"])
def visualize() -> Tuple[Any, int]:
    """Optional: visualize multimodal predictions (returns annotated image)."""
    global model
    if model is None:
        model_fn("/opt/ml/model")

    try:
        inputs = input_fn(request.data, request.content_type)
        results = model.predict(inputs["image"], device=device, verbose=False)
        annotated = results[0].plot()

        buf = io.BytesIO()
        Image.fromarray(annotated).save(buf, format="JPEG")
        b64_img = base64.b64encode(buf.getvalue()).decode("utf-8")

        return jsonify({
            "annotated_image": b64_img,
            "text_prompt": inputs.get("text"),
            "metadata": inputs.get("metadata", {})
        }), 200
    except Exception as e:
        logger.exception("Visualization failed: %s", e)
        return jsonify({"error": str(e)}), 500
