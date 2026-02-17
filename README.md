# IMDB Movie Reviews Sentiment Classifier

**MLOps Course Project**
girafe-ai, MIPT, fall 2025

## Project Description

This project implements a sentiment analysis classifier for IMDB movie reviews using deep learning and modern MLOps practices. The goal is to classify movie reviews as either positive or negative sentiment using a fine-tuned transformer model.

### Dataset

The project uses the [IMDB Movie Reviews dataset](https://huggingface.co/datasets/imdb), which contains:

- **50,000 training samples** and **25,000 test samples**
- Binary classification labels: `0` (negative) and `1` (positive)
- Balanced distribution (50/50 positive/negative)
- Text reviews of varying lengths
- Dataset size: ~80MB when processed

The dataset is stored using DVC (Data Version Control) and can be automatically downloaded from Hugging Face if not available locally.

### Model Architecture

The project uses a **DistilBERT** model (`distilbert-base-uncased`) fine-tuned for sequence classification:

- Pre-trained transformer model from Hugging Face Transformers
- Fine-tuned on IMDB reviews for binary sentiment classification
- Implemented using PyTorch Lightning for training orchestration
- Metrics tracked: accuracy, F1-score, and loss curves

### Key Features

- **Modern MLOps Stack**: DVC for data versioning, Hydra for configuration management, MLflow for experiment tracking
- **Production Ready**: ONNX and TensorRT export for optimized inference
- **Reproducible**: Git commit tracking, configuration management, dependency locking
- **Code Quality**: Pre-commit hooks, black, isort, flake8, prettier

## Setup

### Prerequisites

- Python 3.10-3.12
- Poetry (for dependency management)
- Git
- (Optional) CUDA-capable GPU for faster training

### Installation

1. **Clone the repository**:

   ```bash
   git clone <repository-url>
   cd imdb-sentiment-mlops
   ```

2. **Install Poetry** (if not already installed):

   ```bash
   # Windows (PowerShell)
   (Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | python -

   # Linux/Mac
   curl -sSL https://install.python-poetry.org | python3 -
   ```

3. **Install dependencies**:

   ```bash
   poetry install
   ```

   This installs all dependencies including dev dependencies (pre-commit, black, isort, flake8).

4. **Install pre-commit hooks**:

   ```bash
   poetry run pre-commit install
   ```

5. **Verify installation**:

   ```bash
   # Verify pre-commit hooks
   poetry run pre-commit run -a

   # Verify Python package can be imported
   poetry run python -c "import imdb_classifier; print('Package installed successfully')"
   ```

6. **Set up DVC** (if using remote storage):

   ```bash
   # If using Google Drive or S3, configure DVC remote:
   # dvc remote add -d myremote <remote-url>

   # Pull data from DVC (will download from Hugging Face if not available)
   poetry run dvc pull
   ```

### Environment Variables (Optional)

You can customize paths using environment variables:

- `IMDB_CACHE_DIR`: Hugging Face cache directory (default: `data/hf_cache`)
- `IMDB_DATA_DIR`: Dataset storage directory (default: `data/hf_datasets/imdb`)
- `IMDB_INFER_INPUT`: Input file for inference (default: `data/examples/texts.txt`)
- `IMDB_INFER_OUTPUT`: Output file for predictions (default: `outputs/predictions.jsonl`)
- `IMDB_ONNX_DIR`: ONNX export directory (default: `artifacts/onnx`)

## Train

### Basic Training

To train the model with default configuration:

```bash
poetry run python -m imdb_classifier.commands train
```

### Training with Configuration Overrides

You can override any configuration parameter using Hydra's override syntax:

```bash
# Train with custom batch size and epochs
poetry run python -m imdb_classifier.commands train train.max_epochs=5 data.train_batch_size=32

# Use different model
poetry run python -m imdb_classifier.commands train model.name=bert-base-uncased

# Disable MLflow logging
poetry run python -m imdb_classifier.commands train mlflow.enabled=false

# Override multiple parameters
poetry run python -m imdb_classifier.commands train \
    train.max_epochs=5 \
    data.train_batch_size=32 \
    data.val_batch_size=64 \
    model.lr=3e-5
```

### Training Pipeline

The training process includes:

1. **Data Loading**: Automatically downloads IMDB dataset from Hugging Face (or pulls from DVC if available)
2. **Preprocessing**: Tokenization using the model's tokenizer with configurable `max_length`
3. **Training**: PyTorch Lightning training loop with validation
4. **Checkpointing**: Best model saved based on validation loss
5. **Logging**: Metrics logged to MLflow (if enabled) and plots saved to `plots/` directory
6. **ONNX Export**: Model automatically exported to ONNX format (if configured)

### MLflow Tracking

To use MLflow for experiment tracking:

1. **Start MLflow server** (in a separate terminal):

   ```bash
   poetry run mlflow server --host 127.0.0.1 --port 8080
   ```

2. **Train with MLflow enabled** (enabled by default):

   ```bash
   poetry run python -m imdb_classifier.commands train
   ```

3. **View results**: Open http://127.0.0.1:8080 in your browser

The training logs:

- Hyperparameters (including git commit ID)
- Training/validation metrics (loss, accuracy, F1-score)
- Model checkpoints
- Training plots (loss curves, accuracy curves)

### Training Outputs

After training, you'll find:

- **Checkpoints**: `artifacts/checkpoints/` - Best and last model checkpoints
- **Plots**: `plots/` - Training curves (loss, accuracy, F1-score)
- **ONNX Model**: `artifacts/onnx/model.onnx` (if export enabled)
- **MLflow Artifacts**: Logged to MLflow server (if enabled)

## Production Preparation

### ONNX Export

The model is automatically exported to ONNX format after training (if `export.enabled=true` in config). You can also export manually:

```bash
# Export from a specific checkpoint
poetry run python -m imdb_classifier.commands export_onnx \
    export.checkpoint_path=artifacts/checkpoints/last.ckpt
```

The ONNX model will be saved to `artifacts/onnx/model.onnx` by default.

### TensorRT Conversion

To convert the ONNX model to TensorRT for optimized inference:

**Windows (PowerShell)**:

```powershell
poetry run python scripts/convert_to_tensorrt.py artifacts/onnx/model.onnx --output-dir=artifacts/tensorrt --precision=fp16
```

**Linux/Mac**:

```bash
poetry run python scripts/convert_to_tensorrt.py artifacts/onnx/model.onnx --output-dir=artifacts/tensorrt --precision=fp16
```

**Shell script** (Linux/Mac):

```bash
./scripts/convert_to_tensorrt.sh artifacts/onnx/model.onnx artifacts/tensorrt fp16
```

**PowerShell script** (Windows):

```powershell
.\scripts\convert_to_tensorrt.ps1 -OnnxPath artifacts/onnx/model.onnx -OutputDir artifacts/tensorrt -Precision fp16
```

**Parameters**:

- `onnx_path`: Path to ONNX model file
- `output_dir`: Directory to save TensorRT engine (default: `artifacts/tensorrt`)
- `precision`: `fp32`, `fp16`, or `int8` (default: `fp16`)
- `workspace_size`: Workspace size in MB (default: 4096)

**Note**: TensorRT conversion requires NVIDIA GPU and TensorRT library installed.

**Installing TensorRT**:
TensorRT is not available on standard PyPI. To install:

1. **Using pip** (recommended):

   ```bash
   pip install tensorrt
   ```

   Or install in Poetry environment:

   ```bash
   poetry run pip install tensorrt
   ```

2. **From NVIDIA**:
   - Download from: https://developer.nvidia.com/tensorrt
   - Follow NVIDIA's installation instructions for your platform

3. **Verify installation**:
   ```bash
   poetry run python -c "import tensorrt; print(tensorrt.__version__)"
   ```

### Model Artifacts

For production deployment, you need:

- **Model checkpoint** (`.ckpt`) or **ONNX model** (`.onnx`) or **TensorRT engine** (`.trt`)
- **Tokenizer files**: Automatically loaded from Hugging Face model name
- **Configuration files**: `configs/` directory (or exported config)

## Infer

### Basic Inference

To run inference on new text data:

```bash
poetry run python -m imdb_classifier.commands infer
```

This will:

1. Load texts from `data/examples/texts.txt` (default)
2. Use the best checkpoint from training
3. Generate predictions and save to `outputs/predictions.jsonl`

### Custom Input/Output

```bash
# Specify custom input file
poetry run python -m imdb_classifier.commands infer infer.input_path=my_texts.txt

# Specify custom output file
poetry run python -m imdb_classifier.commands infer \
    infer.input_path=my_texts.txt \
    infer.output_path=my_predictions.jsonl

# Use specific checkpoint
poetry run python -m imdb_classifier.commands infer \
    infer.checkpoint_path=artifacts/checkpoints/epoch_03-val_loss_0.234.ckpt
```

### Input Format

Input file should contain one text per line:

```
This movie was absolutely fantastic! I loved every minute of it.
Terrible movie, waste of time. Boring and poorly acted.
A decent film with some good moments but nothing special.
```

### Output Format

Predictions are saved as JSONL (one JSON object per line):

```json
{"text": "This movie was absolutely fantastic! I loved every minute of it.", "prediction": "positive", "confidence": 0.9876}
{"text": "Terrible movie, waste of time. Boring and poorly acted.", "prediction": "negative", "confidence": 0.9543}
{"text": "A decent film with some good moments but nothing special.", "prediction": "positive", "confidence": 0.6234}
```

### Inference Server

#### MLflow Serving

To serve the model using MLflow:

1. **Log model during training** (automatic if MLflow enabled)
2. **Serve the model**:

   ```bash
   poetry run mlflow models serve -m runs:/<run-id>/checkpoints --host 127.0.0.1 --port 5000
   ```

3. **Make predictions**:
   ```bash
   curl -X POST http://127.0.0.1:5000/invocations \
     -H "Content-Type: application/json" \
     -d '{"inputs": ["This movie was great!", "Terrible film."]}'
   ```

#### Triton Inference Server

For production deployment with Triton, you can use the ONNX or TensorRT models. See [Triton documentation](https://github.com/triton-inference-server/server) for setup instructions.

## Project Structure

```
imdb-sentiment-mlops/
├── configs/                 # Hydra configuration files
│   ├── config.yaml         # Main config
│   ├── data/               # Data configuration
│   ├── model/              # Model configuration
│   ├── train/              # Training configuration
│   ├── mlflow/             # MLflow configuration
│   ├── export/             # Export configuration
│   └── infer/              # Inference configuration
├── imdb_classifier/        # Main Python package
│   ├── __init__.py
│   ├── commands.py         # CLI entry point (Fire)
│   ├── train.py            # Training orchestration
│   ├── infer.py            # Inference code
│   ├── model.py            # PyTorch Lightning module
│   ├── datamodule.py       # Data loading module
│   ├── data.py             # Data utilities (DVC integration)
│   ├── export_onnx.py      # ONNX export
│   ├── callbacks.py        # Training callbacks
│   └── utils/              # Utility modules
├── scripts/                # Utility scripts
│   └── convert_to_tensorrt.py  # TensorRT conversion
├── data/                   # Data directory (DVC managed)
│   └── examples/           # Example input files
├── artifacts/              # Training outputs
│   ├── checkpoints/       # Model checkpoints
│   └── onnx/              # ONNX models
├── plots/                  # Training plots
├── outputs/                # Inference outputs
├── pyproject.toml          # Poetry dependencies
├── poetry.lock             # Locked dependencies
├── .pre-commit-config.yaml # Pre-commit hooks
└── README.md               # This file
```

## Dependencies

Dependencies are managed using Poetry and defined in `pyproject.toml`:

- **Core ML**: PyTorch, PyTorch Lightning, Transformers, Datasets
- **MLOps**: DVC, MLflow, Hydra
- **Utilities**: Fire (CLI), ONNX, ONNXRuntime
- **Code Quality**: Black, isort, flake8, pre-commit

All dependencies are locked in `poetry.lock` for reproducibility.

## Code Quality

The project uses pre-commit hooks for code quality:

- **pre-commit hooks**: YAML validation, end-of-file fixes, trailing whitespace
- **black**: Code formatting
- **isort**: Import sorting
- **flake8**: Linting
- **prettier**: Markdown/YAML/JSON formatting

Run all checks:

```bash
poetry run pre-commit run -a
```

## Configuration

All hyperparameters and settings are managed through Hydra configuration files in `configs/`:

- **Hierarchical configs**: Organized by component (data, model, train, etc.)
- **Override syntax**: `key=value` or `group.key=value`
- **No magic constants**: All values configurable via YAML

Example overrides:

```bash
# Change batch size (batch sizes are in data config)
data.train_batch_size=64
data.val_batch_size=128

# Use different model
model.name=bert-base-uncased

# Adjust learning rate
model.lr=2e-5

# Change training epochs
train.max_epochs=10
```

## Logging and Monitoring

### MLflow

- **Tracking URI**: `http://127.0.0.1:8080` (configurable)
- **Logged metrics**: Training/validation loss, accuracy, F1-score
- **Logged artifacts**: Model checkpoints, training plots
- **Hyperparameters**: All config values + git commit ID

### Training Plots

Plots are automatically generated and saved to `plots/`:

- Training/validation loss curves
- Training/validation accuracy curves
- Training/validation F1-score curves

## Development

### Running Tests

```bash
# Run pre-commit checks
poetry run pre-commit run -a

# Run code quality tools individually
poetry run black .
poetry run isort .
poetry run flake8 .
```

### Adding New Features

1. Follow the existing code structure
2. Add configuration in `configs/` if needed
3. Update this README if adding new commands
4. Ensure pre-commit hooks pass

## Troubleshooting

### MLflow Connection Issues

If MLflow server is not available, training will continue without logging. Start the server:

```bash
poetry run mlflow server --host 127.0.0.1 --port 8080
```

### DVC Data Issues

If DVC pull fails, data will be automatically downloaded from Hugging Face. Ensure you have internet connection.

### CUDA/GPU Issues

Training defaults to auto-detect devices. To force CPU:

```bash
poetry run python -m imdb_classifier.commands train train.accelerator=cpu
```

### Pre-commit Hooks Fail

If prettier fails (common in WSL), you can:

1. Install prettier globally: `npm install -g prettier`
2. Or temporarily comment out prettier in `.pre-commit-config.yaml`

### Poetry Check Warnings

If you see deprecation warnings when running `poetry check`, these are harmless. They indicate that Poetry is moving to PEP 621 format, but the current configuration still works. The warnings don't affect installation or functionality.

### Missing Dependencies

If you encounter `ModuleNotFoundError`:

1. Ensure you ran `poetry install` (not just `pip install`)
2. Verify you're using `poetry run` prefix for commands
3. For TensorRT, see installation instructions in the "Production Preparation" section

## License

This project is part of the MLOps course at MIPT (girafe-ai, fall 2025).

## References

- [IMDB Dataset](https://huggingface.co/datasets/imdb)
- [PyTorch Lightning](https://lightning.ai/docs/pytorch/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Hydra](https://hydra.cc/)
- [DVC](https://dvc.org/)
- [MLflow](https://mlflow.org/)
