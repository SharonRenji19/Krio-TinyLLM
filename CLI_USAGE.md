# Medical TinyLM Explainer - CLI Usage Guide

This guide provides detailed information about using the command-line interface (CLI) for the Medical TinyLM Explainer.

## Table of Contents

- [Quick Start](#quick-start)
- [Installation](#installation)
- [Usage Modes](#usage-modes)
- [Command-Line Options](#command-line-options)
- [Example Queries](#example-queries)
- [Error Handling](#error-handling)
- [Tips and Best Practices](#tips-and-best-practices)

## Quick Start

### Interactive Mode

```bash
python cli.py
```

This starts an interactive session where you can enter multiple queries.

### Single Query Mode

```bash
python cli.py --query "what causes diabetes"
```

This processes a single query and exits.

## Installation

Before using the CLI, ensure you have installed all dependencies:

```bash
pip install -r requirements.txt
```

You'll also need a TinyLM model. The CLI defaults to `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, which will be downloaded automatically from HuggingFace on first use.

## Usage Modes

### Interactive Mode (Default)

Interactive mode allows you to enter multiple queries in a single session:

```bash
python cli.py
```

**Features:**
- Enter multiple queries without restarting
- Type `help` to see usage information
- Type `quit`, `exit`, or `q` to exit
- Press `Ctrl+C` to exit at any time

**Example Session:**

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
Diabetes is a chronic metabolic disorder characterized by elevated blood 
glucose levels. It occurs when the body cannot produce enough insulin or 
cannot effectively use the insulin it produces...
----------------------------------------------------------------------

Query: what causes high blood pressure
----------------------------------------------------------------------
Response:
High blood pressure, or hypertension, can be caused by several factors...
----------------------------------------------------------------------

Query: quit
Thank you for using Medical TinyLM Explainer. Goodbye!
```

### Single Query Mode

Single query mode processes one query and exits:

```bash
python cli.py --query "explain asthma symptoms"
```

**Use Cases:**
- Scripting and automation
- Quick one-off queries
- Integration with other tools
- Batch processing (using shell scripts)

**Example:**

```bash
# Process a single query
python cli.py -q "what is arthritis"

# Save output to a file
python cli.py -q "diabetes symptoms" > output.txt

# Use in a script
for disease in diabetes hypertension asthma; do
    python cli.py -q "$disease" >> medical_info.txt
done
```

## Command-Line Options

### `--query, -q QUERY`

Specify a single query to process. If not provided, the CLI enters interactive mode.

```bash
python cli.py --query "what causes diabetes"
python cli.py -q "explain asthma"
```

### `--model, -m MODEL`

Specify the TinyLM model to use. Can be a HuggingFace model ID or a local path.

**Default:** `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

```bash
# Use a different HuggingFace model
python cli.py --model microsoft/phi-2

# Use a local model
python cli.py --model /path/to/local/model

# Short form
python cli.py -m microsoft/phi-2
```

**Supported Models:**
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (default)
- `microsoft/phi-2`
- `Qwen/Qwen-1_8B`
- Any compatible HuggingFace model

### `--device, -d DEVICE`

Specify the device to run the model on.

**Default:** `cpu`

**Options:** `cpu`, `cuda`, `mps`

```bash
# Use CPU (default)
python cli.py --device cpu

# Use NVIDIA GPU
python cli.py --device cuda

# Use Apple Silicon GPU
python cli.py --device mps

# Short form
python cli.py -d cuda
```

**Device Selection Guide:**
- `cpu`: Works on all systems, slower inference
- `cuda`: Requires NVIDIA GPU with CUDA support, fastest inference
- `mps`: For Apple Silicon Macs (M1/M2/M3), faster than CPU

### `--version, -v`

Show version information and exit.

```bash
python cli.py --version
```

### `--help, -h`

Show help message and exit.

```bash
python cli.py --help
```

## Example Queries

### Keyword Queries

Simple one-word queries about diseases or symptoms:

```bash
python cli.py -q "diabetes"
python cli.py -q "asthma"
python cli.py -q "hypertension"
python cli.py -q "fever"
```

### Question Queries

Natural language questions:

```bash
python cli.py -q "what causes high blood pressure"
python cli.py -q "why do people get arthritis"
python cli.py -q "how does diabetes affect the body"
python cli.py -q "what are the symptoms of asthma"
```

### Description Queries

Requests for detailed explanations:

```bash
python cli.py -q "explain the symptoms of diabetes"
python cli.py -q "describe the causes of hypertension"
python cli.py -q "tell me about arthritis risk factors"
```

### Paragraph Queries

Longer, more detailed queries:

```bash
python cli.py -q "I have been experiencing headaches and fatigue for the past week. What could be causing these symptoms?"
```

### Medical Abbreviations

The system recognizes common medical abbreviations:

```bash
python cli.py -q "what is HTN"  # Hypertension
python cli.py -q "explain DM"   # Diabetes Mellitus
python cli.py -q "what causes BP to rise"  # Blood Pressure
```

## Error Handling

The CLI provides clear error messages for various issues:

### Validation Errors

**Empty Input:**
```
✗ Validation Error: Input cannot be empty or contain only whitespace
```

**Solution:** Provide a non-empty query.

### Analysis Errors

**No Medical Context:**
```
✗ Analysis Error: I couldn't identify any medical terms or context in your query.
Please rephrase your question with specific medical terms, such as disease names,
symptoms, or medical conditions.
```

**Solution:** Include specific medical terms in your query.

### Model Errors

**Model Not Found:**
```
✗ Model Error: Failed to load the language model. Please check the model path
and ensure the model files are accessible.
```

**Solution:** 
- Check your internet connection (for HuggingFace models)
- Verify the model path is correct
- Ensure you have enough disk space for model download

### Generation Errors

**Quality Standards Not Met:**
```
✗ Generation Error: The generated response did not meet quality standards.
Please try rephrasing your query or ask a different question.
```

**Solution:** Try rephrasing your query or asking a different question.

## Tips and Best Practices

### 1. Be Specific

**Good:**
```bash
python cli.py -q "what causes type 2 diabetes"
```

**Less Effective:**
```bash
python cli.py -q "tell me about health"
```

### 2. Use Medical Terms

Include specific medical terms, disease names, or symptoms:

```bash
python cli.py -q "hypertension symptoms"
python cli.py -q "diabetes risk factors"
python cli.py -q "asthma causes"
```

### 3. Choose the Right Device

- **Development/Testing:** Use `cpu` (works everywhere)
- **Production/Performance:** Use `cuda` (NVIDIA GPU) or `mps` (Apple Silicon)

### 4. Model Selection

- **Fastest:** TinyLlama (1.1B parameters)
- **Best Quality:** Phi-2 (2.7B parameters)
- **Balanced:** Qwen-1.8B (1.8B parameters)

### 5. Interactive Mode for Exploration

Use interactive mode when:
- Exploring multiple related topics
- Refining queries based on responses
- Learning about medical conditions

### 6. Single Query Mode for Automation

Use single query mode when:
- Scripting or automation
- Batch processing multiple queries
- Integration with other tools

### 7. Save Responses

Redirect output to save responses:

```bash
# Save a single response
python cli.py -q "diabetes" > diabetes_info.txt

# Append multiple responses
python cli.py -q "diabetes" >> medical_info.txt
python cli.py -q "hypertension" >> medical_info.txt
```

### 8. Batch Processing

Process multiple queries using a shell script:

```bash
#!/bin/bash
# batch_queries.sh

queries=(
    "diabetes"
    "hypertension"
    "asthma"
    "arthritis"
)

for query in "${queries[@]}"; do
    echo "Processing: $query"
    python cli.py -q "$query" >> batch_results.txt
    echo "---" >> batch_results.txt
done
```

## Troubleshooting

### Issue: Model Download is Slow

**Solution:** The first time you use a HuggingFace model, it needs to be downloaded. This can take several minutes depending on your internet connection. Subsequent uses will be faster as the model is cached locally.

### Issue: Out of Memory Error

**Solution:** 
- Use a smaller model (TinyLlama instead of Phi-2)
- Use CPU instead of GPU
- Close other applications to free up memory

### Issue: CUDA Not Available

**Solution:**
- Ensure you have an NVIDIA GPU
- Install CUDA toolkit and PyTorch with CUDA support
- Use `--device cpu` as a fallback

### Issue: Slow Inference on CPU

**Solution:**
- Use GPU acceleration (`--device cuda` or `--device mps`)
- Use a smaller model
- Be patient - CPU inference is slower but still functional

## Advanced Usage

### Custom Model Fine-Tuning

If you have a fine-tuned model, specify its path:

```bash
python cli.py --model /path/to/fine-tuned-model
```

### Environment Variables

You can set default values using environment variables:

```bash
export MEDICAL_EXPLAINER_MODEL="microsoft/phi-2"
export MEDICAL_EXPLAINER_DEVICE="cuda"
```

### Integration with Other Tools

Use the CLI in pipelines:

```bash
# Pipe input from a file
cat queries.txt | while read query; do
    python cli.py -q "$query"
done

# Use with jq for JSON processing
python cli.py -q "diabetes" | jq -R -s '{"response": .}'
```

## Support

For issues, questions, or contributions, please refer to the main README.md file.

## License

MIT License - See LICENSE file for details.
