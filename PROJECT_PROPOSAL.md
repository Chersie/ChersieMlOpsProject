# IMDB Movie Reviews Sentiment Classification

<Student Full Name>

## Problem Statement

The task consists of classifying movie reviews from the IMDB dataset as positive or negative sentiment. This is a binary text classification problem that serves as a fundamental task in natural language processing.

The usefulness of this project lies in demonstrating modern MLOps practices while solving a well-established NLP benchmark. Sentiment analysis has practical applications in recommendation systems, content moderation, and market research. The IMDB dataset is a standard benchmark that allows for comparison with existing solutions and serves as an excellent learning platform for implementing production-ready ML pipelines.

## Input and Output Data Format

**Input data**: Text reviews in English, variable length (typically 50-2000 words). Reviews are tokenized and truncated/padded to a maximum length of 256 tokens for model input.

**Output data**: Binary classification label:

- `0` - Negative sentiment
- `1` - Positive sentiment

Additionally, the model outputs confidence scores (probabilities) for each class, allowing for threshold-based decision making if needed.

The input format for inference is a text file with one review per line. The output format is JSONL (JSON Lines) with each line containing:

```json
{ "text": "...", "prediction": "positive", "confidence": 0.9876 }
```

## Metrics

For this binary classification task with balanced classes, we track multiple metrics:

- **Accuracy**: Overall classification correctness (target: >0.90)
- **F1-Score (macro)**: Harmonic mean of precision and recall, averaged across classes (target: >0.90)
- **Loss**: Cross-entropy loss for training monitoring

The dataset is balanced (50/50 positive/negative), so accuracy is a reliable metric. F1-score provides additional insight into per-class performance. We expect to achieve accuracy >0.90 and F1-score >0.90 based on DistilBERT's strong performance on this benchmark (reference: [Hugging Face Model Hub](https://huggingface.co/models?search=imdb)).

## Validation

The IMDB dataset from Hugging Face comes pre-split into:

- **Train set**: 25,000 samples
- **Test set**: 25,000 samples

For validation during training, we use the test set as our validation set (configured via `val_split_name: test`). This is a common practice with this benchmark dataset. The split is fixed and reproducible, ensuring consistent evaluation across experiments.

Training configuration:

- Fixed random seed: `42` (configured in `configs/train/default.yaml`)
- Validation check interval: every epoch (`val_check_interval: 1.0`)
- For quick testing, sample limits can be set (`limit_train_samples`, `limit_val_samples`), but full training uses all available data

All hyperparameters, random seeds, and data splits are logged to MLflow for full reproducibility. Git commit IDs are also tracked to link code versions with experiment results.

## Data

**Dataset**: [IMDB Movie Reviews Dataset](https://huggingface.co/datasets/imdb) from Hugging Face

**Dataset characteristics**:

- **Training samples**: 25,000 (from Hugging Face `train` split)
- **Test samples**: 25,000 (from Hugging Face `test` split, used as validation set)
- **Total size**: ~80MB when processed
- **Format**: Text reviews with binary labels (0=negative, 1=positive)
- **Balance**: 50% positive, 50% negative (balanced dataset)
- **Language**: English
- **Text length**: Variable, typically 50-2000 words per review
- **Additional splits**: The dataset also includes an `unsupervised` split (50,000 samples) which is not used in this project

**Data storage**:

- Managed with DVC (Data Version Control) for versioning
- Automatically downloaded from Hugging Face if not available locally
- Cached locally after first download for faster subsequent access

**Potential issues**:

- Long reviews may require truncation (handled via `max_length=256` tokens)
- Some reviews may contain HTML tags or special characters (handled by tokenizer)
- Dataset is well-curated, so minimal preprocessing needed

**Data source**: The dataset was originally created by Maas et al. (2011) and is widely used as a benchmark for sentiment analysis. It contains movie reviews from IMDB with binary sentiment labels.

## Modeling

### Baseline

For comparison purposes, we consider theoretical baselines:

- **Random baseline**: 50% accuracy (random guessing for balanced binary classification)
- **DistilBERT without fine-tuning**: Using the pre-trained model as a feature extractor (expected accuracy ~0.70-0.75)
- **Reference implementations**: Published results on IMDB dataset show that fine-tuned BERT/DistilBERT models typically achieve >0.90 accuracy

**Note**: This project focuses on MLOps practices rather than implementing multiple baseline models. The baseline comparison is theoretical and based on published benchmarks. The primary goal is to demonstrate a production-ready ML pipeline with proper tooling (DVC, Hydra, MLflow, ONNX export, etc.).

### Main Model

**Architecture**: DistilBERT (`distilbert-base-uncased`) fine-tuned for sequence classification

**Model details**:

- **Base model**: [DistilBERT](https://huggingface.co/distilbert-base-uncased) - a distilled version of BERT that is 60% faster and 60% smaller while retaining 97% of BERT's performance
- **Task head**: Sequence classification head with 2 output classes
- **Parameters**: ~67M trainable parameters
- **Input**: Tokenized text (max 256 tokens) with attention masks
- **Output**: Logits for 2 classes (negative, positive)

**Training method**:

- **Framework**: PyTorch Lightning for training orchestration
- **Optimizer**: AdamW with learning rate 2e-5, weight decay 0.01
- **Scheduler**: Linear warmup (6% of training steps) followed by linear decay
- **Regularization**:
  - Gradient clipping (max norm: 1.0)
  - Weight decay: 0.01
- **Training**: Full fine-tuning (not PEFT/LoRA) as the model size allows for this
- **Batch size**: 16 (train), 32 (validation) - configurable via `data.train_batch_size` and `data.val_batch_size`
- **Epochs**: Configurable via `train.max_epochs` (default: 1 for quick testing, typically 3-5 for full training)
- **Sample limits**: For quick testing, can limit samples via `train.limit_train_samples` and `train.limit_val_samples` (default: 2000 train, 1000 val for testing)

**Implementation details**:

- Uses Hugging Face Transformers library for model and tokenizer (`AutoModelForSequenceClassification`, `AutoTokenizer`)
- PyTorch Lightning (`LightningModule`, `LightningDataModule`) for distributed training support and experiment management
- MLflow for experiment tracking and model versioning (logs hyperparameters, metrics, checkpoints, plots)
- Git commit tracking for code versioning
- Hydra for configuration management (all hyperparameters in YAML configs)
- DVC for data versioning
- Automatic checkpointing (best model based on validation loss)

**Expected performance**:

- Accuracy: >0.90
- F1-Score: >0.90
- Training time: ~30-60 minutes on GPU (depending on epochs and hardware)

## Deployment

The model will be deployed in multiple formats to support different use cases:

### 1. Python Package/CLI

The model is packaged as a Python package (`imdb_classifier`) with CLI commands:

- `train`: Train the model
- `infer`: Run inference on text files
- `export_onnx`: Export model to ONNX format

**Usage**:

```bash
poetry run python -m imdb_classifier.commands infer infer.input_path=reviews.txt
```

### 2. ONNX Export

The model is exported to ONNX format for:

- Cross-platform deployment
- Optimized inference with ONNXRuntime
- Integration with production systems that prefer ONNX models

**Export**: Automatic after training (if configured) or manual via CLI

### 3. TensorRT Export (Optional)

For NVIDIA GPU deployments, the model can be converted to TensorRT for maximum inference speed:

- FP16 precision for 2x speedup
- Optimized for specific GPU architecture
- Lower latency for production inference

### 4. MLflow Serving

The model can be served via MLflow's built-in serving:

- REST API endpoint
- Automatic model versioning
- Easy integration with MLflow tracking

**Example**:

```bash
mlflow models serve -m runs:/<run-id>/checkpoints --host 127.0.0.1 --port 5000
```

### 5. Triton Inference Server (Production - Optional)

For production deployment, the exported ONNX or TensorRT models can be served via NVIDIA Triton Inference Server:

- Supports ONNX and TensorRT formats (models exported by this project)
- High throughput and low latency
- Multi-model serving capabilities
- Kubernetes-ready

**Note**: Triton setup is not included in this project but is a recommended path for production deployment. The exported ONNX/TensorRT models are compatible with Triton.

### Additional Components Required

**For inference**:

- Tokenizer files (automatically loaded from Hugging Face model name)
- Configuration files (Hydra configs in `configs/` directory)
- Model checkpoint or exported model (ONNX/TensorRT)

**For serving**:

- MLflow server (for MLflow serving)
- Triton Inference Server (for production deployment)
- Docker containers (for containerized deployment)

**Dependencies**:

- All Python dependencies managed via Poetry (`pyproject.toml`)
- TensorRT (optional, for GPU optimization) - requires separate installation
- CUDA (optional, for GPU training/inference)

The deployment pipeline supports both development (Python CLI) and production (ONNX/TensorRT serving) use cases, making it suitable for both experimentation and production deployment.
