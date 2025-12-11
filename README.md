# MLOps Pipeline

A production-ready MLOps pipeline for machine learning workflows with AWS integration.

## Features

- Modular pipeline architecture with preprocessing, training, and evaluation steps
- AWS S3 integration for data storage
- Docker support with Amazon Linux for SOC2 compliance
- FastAPI-based inference service
- Comprehensive testing suite

## Project Structure

```text
mlops-pipeline/
├── pyproject.toml              # Project configuration and dependencies
├── README.md                   # This file
├── run_pipeline.py             # Main pipeline execution script
├── src/
│   ├── config/
│   │   └── sample.yaml         # Sample pipeline configuration
│   ├── pipelines/
│   │   └── build_pipeline.py   # Pipeline orchestration
│   ├── steps/
│   │   ├── preprocess.py       # Data preprocessing step
│   │   ├── train.py            # Model training step
│   │   └── evaluate.py         # Model evaluation step
│   └── utils/
│       ├── aws.py              # AWS utility functions
│       └── io.py               # I/O utility functions
├── docker/
│   └── Dockerfile.inference    # Docker image for model inference
└── tests/
    └── test_pipeline_smoke.py  # Smoke tests for pipeline
```

## Installation

```bash
pip install -e .
```

For development:

```bash
pip install -e ".[dev]"
```

For inference deployment:

```bash
pip install -e ".[inference]"
```

## Usage

### Running the Pipeline

```bash
python run_pipeline.py --config src/config/sample.yaml
```

### Running Tests

```bash
pytest tests/
```

### Building Docker Image

```bash
docker build -f docker/Dockerfile.inference -t mlops-pipeline:latest .
```

### Running Inference Service

```bash
docker run -p 8000:8000 mlops-pipeline:latest
```

### Inference Input Handling

The inference service (`/invocations` endpoint) supports multiple input formats to handle multimodal data flexibly:

1. **JSON Payload (Multimodal)**
   - **Content-Type**: `application/json`
   - **Structure**:

     ```json
     {
       "image": "<base64_encoded_string>",
       "text_prompt": "optional text prompt",
       "metadata": { "key": "value" }
     }
     ```

   - **Use Case**: When you need to send image data along with text prompts or metadata (e.g., for multimodal models like CLIP or GroundingDINO).

2. **Raw Image Bytes**
   - **Content-Type**: `image/jpeg` or `image/png`
   - **Structure**: Binary image data directly in the request body.
   - **Use Case**: Standard object detection or image classification where no additional metadata is needed.

The service also includes a `/visualize` endpoint that returns an annotated image with bounding boxes drawn, useful for debugging and demos.

## Configuration

Edit `src/config/sample.yaml` to customize pipeline parameters, data paths, and model settingsm - this is up to the ML engineer

