# KOL Analyzer Package

Unified Python package for KOL detection and aspect-based sentiment analysis.

## Features

- **KOL Detection**: Detect and link 2,300+ KOLs
- **Aspect Analysis**: 8-dimensional sentiment analysis
- **Easy to Use**: Single unified API
- **Production Ready**: Optimized for inference

## Installation

### From source

```bash
# Install package
cd kol_analyzer_package
pip install .

# Install with dev dependencies
pip install .[dev]

# Download spacy model
python -m spacy download en_core_web_trf
```

### From wheel (recommended for Airflow)

```bash
# Build wheel
cd kol_analyzer_package
pip install build
python -m build

# This creates: dist/kol_analyzer-1.0.0-py3-none-any.whl

# Install wheel
pip install dist/kol_analyzer-1.0.0-py3-none-any.whl
python -m spacy download en_core_web_trf
```

## Usage

### Basic Usage

```python
from kol_analyzer import KOLAnalyzer

# Initialize (models loaded once)
analyzer = KOLAnalyzer()

# Analyze text
text = "Elon Musk is amazing! His content is always engaging."
result = analyzer.analyze(text)

print(result)
# Output:
# {
#   "text": "...",
#   "kols": [{"kol_name": "Elon Musk", "confidence": 0.95, ...}],
#   "aspects": {
#     "Personality": {"prediction": "Positive", "confidence": 0.87, ...},
#     ...
#   }
# }
```

### Batch Processing

```python
# Analyze multiple texts
texts = [
    "Taylor Swift is incredible!",
    "Ronaldo's skills are unmatched."
]

results = analyzer.analyze_batch(texts)
```

### Custom Model Paths

```python
# Use custom model files
analyzer = KOLAnalyzer(
    kol_model_path="/path/to/kols.json",
    aspect_model_path="/path/to/best_model.pt",
    device="cpu"
)
```

### In Airflow DAG

```python
from kol_analyzer import KOLAnalyzer

def analyze_mentions(**context):
    # Initialize once (singleton pattern)
    analyzer = KOLAnalyzer()

    # Get data
    texts = context['ti'].xcom_pull(key='texts')

    # Analyze
    results = analyzer.analyze_batch(texts)

    # Push results
    context['ti'].xcom_push(key='results', value=results)
```

## Package Structure

```
kol_analyzer/
├── __init__.py           # Package entry point
├── analyzer.py           # Main KOLAnalyzer class
├── kol_detection.py      # KOL detection logic
├── aspect_analysis.py    # Aspect analysis logic
├── kol_data/
│   └── kols.json        # KOL database (bundled)
└── aspect_model/
    ├── best_model.pt    # Trained model (bundled)
    └── config.json      # Model config (bundled)
```

## Model Files

The package includes:

1. **KOL Database** (`kols.json`): 2,300+ KOLs with metadata
2. **Aspect Model** (`best_model.pt`): DeBERTa-v3-base fine-tuned weights
3. **Model Config** (`config.json`): Model configuration

Total package size: ~800MB (due to model weights)

## API Reference

### KOLAnalyzer

```python
class KOLAnalyzer:
    def __init__(
        self,
        kol_model_path: Optional[str] = None,
        aspect_model_path: Optional[str] = None,
        device: Optional[str] = None,
        verbose: bool = False
    )

    def analyze(self, text: str) -> Dict

    def analyze_batch(self, texts: List[str]) -> List[Dict]

    def get_model_info(self) -> Dict
```

### Output Format

```python
{
    "text": str,              # Input text
    "kols": [                 # Detected KOLs
        {
            "mention": str,
            "kol_id": str,
            "kol_name": str,
            "confidence": float,
            "method": str
        }
    ],
    "aspects": {              # Aspect analysis
        "Personality": {
            "prediction": "Positive" | "Negative" | "Neutral",
            "confidence": float,
            "probabilities": {
                "Positive": float,
                "Negative": float,
                "Neutral": float
            }
        },
        # ... 7 more aspects
    }
}
```

## Requirements

- Python >= 3.8
- PyTorch >= 2.0.0
- Transformers >= 4.30.0
- Spacy >= 3.5.0 (with en_core_web_trf model)
- 4GB+ RAM
- 2GB+ disk space

## Performance

- **Inference**: ~30ms per text (CPU)
- **Throughput**: ~500 texts/minute (batch_size=32)
- **Accuracy**: 75.2% overall, 74.9% F1

## License

MIT License

## Support

For issues or questions, contact: data@company.com
