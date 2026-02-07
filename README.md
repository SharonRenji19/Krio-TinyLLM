# Medical TinyLM Explainer

A medical information system that leverages a small language model to provide accurate, educational explanations about diseases, symptoms, causes, and related medical information.

## Features

- **Flexible Input Processing**: Accept queries in various formats (keywords, sentences, paragraphs)
- **Medical Context Understanding**: Extract medical entities and intent from natural language
- **Educational Explanations**: Generate clear, factual medical information using TinyLM
- **Safety First**: Avoid diagnostic claims and harmful medical advice
- **Comprehensive Testing**: Both unit tests and property-based tests for robustness

## Project Structure

```
medical-tinylm-explainer/
├── src/                          # Source code
│   ├── __init__.py              # Package initialization
│   ├── data_models.py           # Core data structures
│   ├── exceptions.py            # Custom exceptions
│   ├── input_processor.py       # Input validation and normalization
│   ├── logging_config.py        # Logging configuration
│   ├── medical_entities.json    # Medical entity database
│   ├── medical_entity_database.py  # Database access layer
│   ├── medical_explainer.py     # Main orchestrator
│   ├── query_analyzer.py        # Query analysis component
│   ├── response_generator.py    # Response generation component
│   ├── tinylm_model.py          # TinyLM model wrapper
│   └── MEDICAL_ENTITIES_README.md  # Database documentation
├── tests/                        # Test suite
│   ├── __init__.py              # Test package initialization
│   ├── test_*.py                # Unit tests
│   └── test_*_properties.py     # Property-based tests
├── examples/                     # Example scripts
│   └── example_usage.py         # Example usage demonstration
├── .kiro/                        # Kiro specifications
│   └── specs/
│       └── medical-tinylm-explainer/
│           ├── requirements.md   # Requirements document
│           ├── design.md        # Design document
│           └── tasks.md         # Implementation tasks
├── cli.py                       # Command-line interface
├── pyproject.toml               # Project configuration
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository or navigate to the project directory

2. Install dependencies:
```bash
pip install -r requirements.txt
```

Or for development with optional dependencies:
```bash
pip install -e ".[dev]"
```

## Dependencies

### Core Dependencies

- **transformers** (>=4.35.0): HuggingFace library for loading and using language models
- **torch** (>=2.0.0): PyTorch for model inference
- **hypothesis** (>=6.90.0): Property-based testing framework
- **pytest** (>=7.4.0): Testing framework

### Development Dependencies

- **pytest-cov**: Test coverage reporting
- **black**: Code formatting
- **flake8**: Code linting
- **mypy**: Static type checking

## Usage

### Command-Line Interface

The Medical TinyLM Explainer provides a simple command-line interface for interacting with the system.

#### Interactive Mode (Default)

Run the CLI without arguments to enter interactive mode:

```bash
python cli.py
```

This will start an interactive session where you can enter multiple queries:

```
======================================================================
  Medical TinyLM Explainer - Command Line Interface
======================================================================

Initializing Medical TinyLM Explainer...
  Model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
  Device: cpu

✓ Medical Explainer initialized successfully!

Interactive Mode
======================================================================
Enter your medical queries (or 'quit' to exit)
Commands: 'quit', 'exit', 'q' - Exit the program
          'help' - Show usage information
======================================================================

Query: diabetes
----------------------------------------------------------------------
Response:
[Medical explanation about diabetes]
----------------------------------------------------------------------

Query: quit
Thank you for using Medical TinyLM Explainer. Goodbye!
```

#### Single Query Mode

Process a single query and exit:

```bash
python cli.py --query "what causes diabetes"
```

#### Custom Model and Device

Specify a different model or device:

```bash
# Use a different model
python cli.py --model microsoft/phi-2

# Use GPU acceleration
python cli.py --device cuda

# Combine options
python cli.py --model microsoft/phi-2 --device cuda --query "explain asthma"
```

#### Available Options

- `--query, -q`: Single query to process (if not provided, enters interactive mode)
- `--model, -m`: Path or HuggingFace ID of the TinyLM model (default: TinyLlama/TinyLlama-1.1B-Chat-v1.0)
- `--device, -d`: Device to run the model on: cpu, cuda, or mps (default: cpu)
- `--version, -v`: Show version information
- `--help, -h`: Show help message

#### Example Queries

- **Keyword**: `diabetes`
- **Question**: `what causes high blood pressure`
- **Description**: `explain the symptoms of asthma`
- **Paragraph**: `I have been experiencing headaches and fatigue for the past week`

### Python API

You can also use the Medical Explainer programmatically:

```python
from src.medical_explainer import MedicalExplainer

# Initialize the explainer
explainer = MedicalExplainer(
    model_path="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    device="cpu"
)

# Generate an explanation
response = explainer.explain("what causes diabetes")
print(response)
```

See `examples/example_usage.py` for more detailed examples.

## Testing

Run all tests:
```bash
pytest
```

Run tests with coverage:
```bash
pytest --cov=src --cov-report=html
```

Run property-based tests only:
```bash
pytest -k "property"
```

## Development

### Code Formatting

Format code with black:
```bash
black src/ tests/
```

### Linting

Check code style:
```bash
flake8 src/ tests/
```

### Type Checking

Run type checker:
```bash
mypy src/
```

## Architecture

The system follows a pipeline architecture with three main stages:

1. **Input Processing**: Validates and normalizes user input
2. **Query Analysis**: Extracts medical entities and intent
3. **Response Generation**: Generates educational explanations using TinyLM

### Medical Entity Database

The system includes a curated database of medical terminology (`src/medical_entities.json`) containing:
- **15+ diseases** (diabetes, hypertension, asthma, arthritis, etc.) with aliases
- **20+ symptoms** (fever, headache, fatigue, nausea, etc.) with aliases
- **30+ medical abbreviations** (BP→blood pressure, DM→diabetes mellitus, HTN→hypertension)

This database is used for entity recognition in the Query Analyzer and for generating test cases. See `src/MEDICAL_ENTITIES_README.md` for detailed documentation.

See `.kiro/specs/medical-tinylm-explainer/design.md` for detailed architecture documentation.

## Requirements

See `.kiro/specs/medical-tinylm-explainer/requirements.md` for complete requirements specification.

## License

MIT License

## Contributing

This project follows property-based testing principles. All new features should include:
- Unit tests for specific examples and edge cases
- Property-based tests for universal properties
- Documentation updates

## Status

🚧 **In Development** - Currently implementing core components
