# LLM Fine-Tuning Dataset Generation

> Generate synthetic fine-tuning datasets (instruction and preference) from cleaned documents using GPT-4o-mini, with automatic train/test splitting and optional upload to HuggingFace Hub.

## Overview

### What is this?

A pipeline that takes cleaned text documents and produces structured training datasets for fine-tuning large language models. It uses GPT-4o-mini to read your documents and generate high-quality question-answer pairs that capture the knowledge and writing style contained in the source material.

### Why use this?

Creating fine-tuning datasets by hand is tedious and doesn't scale. This pipeline automates the process: you provide cleaned documents, and it produces ready-to-use training data in standard formats. It supports both supervised fine-tuning (SFT) with instruction-answer pairs and preference alignment (DPO) with chosen-rejected pairs, covering the two most common LLM training paradigms.

### When to use this?

Use this when you have a collection of cleaned text documents and need to produce fine-tuning data for an LLM. This sits between the feature engineering stage (where raw content is cleaned) and the model training stage.

**Example use cases:**
- Generate instruction-following datasets from technical blog posts for SFT training
- Create preference datasets from documentation for DPO alignment
- Produce domain-specific training data from a corpus of articles and code repositories
- Build an "LLM Twin" that writes in a specific author's style

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (or use `--mock` for testing without API calls)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-packtpublishing-llm-engineers-handbook-dataset-generation.git
cd workflow-packtpublishing-llm-engineers-handbook-dataset-generation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run in mock mode with sample documents (no API key needed)
python scripts/generate_dataset.py --mock --output output/dataset.json

# Generate an instruction dataset from your documents
export OPENAI_API_KEY="your-key-here"
python scripts/generate_dataset.py --input data/documents.json --output output/instruction_dataset.json

# Generate a preference dataset
python scripts/generate_dataset.py --input data/documents.json --dataset-type preference --output output/preference_dataset.json

# Use a config file
python scripts/generate_dataset.py --config config/instruction.yaml
```

---

## Project Structure

```
workflow-packtpublishing-llm-engineers-handbook-dataset-generation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default pipeline parameters
│   ├── instruction.yaml          # SFT dataset config
│   └── preference.yaml           # DPO dataset config
├── src/
│   ├── __init__.py
│   ├── data/                     # Domain models
│   │   ├── __init__.py
│   │   ├── documents.py          # CleanedDocument, DataCategory
│   │   ├── models.py             # Dataset samples, splits, HF conversion
│   │   └── prompts.py            # Prompt domain models
│   ├── generators/               # LLM-powered dataset generators
│   │   ├── __init__.py
│   │   ├── base.py               # Abstract DatasetGenerator
│   │   ├── instruction.py        # InstructionDatasetGenerator (SFT)
│   │   ├── preference.py         # PreferenceDatasetGenerator (DPO)
│   │   ├── output_parsers.py     # JSON array parser for LLM responses
│   │   └── constants.py          # Mock responses for testing
│   ├── postprocessing/           # Filtering, chunking, splitting
│   │   ├── __init__.py
│   │   ├── chunking.py           # Document text chunking
│   │   ├── filtering.py          # Quality filters for preference data
│   │   └── splitting.py          # Train/test split utilities
│   └── publishing/               # Dataset upload
│       ├── __init__.py
│       └── huggingface.py        # HuggingFace Hub upload
├── scripts/
│   ├── generate_dataset.py       # Main entry point
│   └── inspect_dataset.py        # View generated dataset contents
└── tests/
    ├── __init__.py
    └── test_postprocessing.py    # Tests for chunking, filtering, splitting
```

**Why this structure?** This is a data processing pipeline with distinct responsibilities: data models define the domain, generators handle LLM interaction, postprocessing handles quality control, and publishing handles output. Separating these concerns makes each component independently testable and replaceable.

---

## Configuration

Pipeline behavior is controlled via YAML config files or CLI arguments (CLI takes precedence).

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dataset_type` | `"instruction"` (SFT) or `"preference"` (DPO) | `"instruction"` |
| `test_split_size` | Fraction of data held out for testing | `0.1` |
| `mock` | Use fake LLM responses for testing | `false` |
| `push_to_huggingface` | Upload results to HuggingFace Hub | `false` |
| `dataset_id` | HuggingFace repository ID | `null` |
| `openai_model_id` | OpenAI model for generation | `"gpt-4o-mini"` |
| `openai_temperature` | Sampling temperature | `0.7` |
| `batch_size` | Number of prompts per API batch | `24` |
| `min_chunk_length` | Minimum document chunk size (chars) | `1000` |
| `max_chunk_length` | Maximum document chunk size (chars) | `2000` |
| `min_answer_length` | Minimum chosen answer length for preference filtering | `100` |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | OpenAI API key (required unless using `--mock`) |
| `HUGGINGFACE_ACCESS_TOKEN` | HuggingFace token (required for `--push-to-huggingface`) |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Input Documents

Create a JSON file with cleaned documents:

```json
[
    {
        "content": "Your cleaned document text here...",
        "category": "articles",
        "author_full_name": "Author Name"
    },
    {
        "content": "Another document...",
        "category": "posts",
        "author_full_name": "Author Name"
    }
]
```

Valid categories: `"articles"`, `"posts"`, `"repositories"`.

#### 2. Generate Instruction Dataset (SFT)

```bash
export OPENAI_API_KEY="sk-..."
python scripts/generate_dataset.py \
    --input data/documents.json \
    --dataset-type instruction \
    --test-split-size 0.1 \
    --output output/instruction_dataset.json
```

Each document chunk produces five instruction-answer pairs where:
- **Instruction**: A self-contained question about a topic in the document.
- **Answer**: A paragraph answering the question in the document's writing style.

#### 3. Generate Preference Dataset (DPO)

```bash
python scripts/generate_dataset.py \
    --input data/documents.json \
    --dataset-type preference \
    --test-split-size 0.05 \
    --output output/preference_dataset.json
```

Each document chunk produces five triples where:
- **Instruction**: A question about a topic in the document.
- **Rejected**: A model-generated answer (lower quality).
- **Chosen**: A verbatim excerpt from the source document (higher quality).

Preference datasets go through additional filtering:
- Answers shorter than 100 characters are removed.
- Answers not starting with uppercase or not ending with `.`, `!`, or `?` are removed.

#### 4. Inspect Results

```bash
python scripts/inspect_dataset.py output/instruction_dataset.json --samples 5
```

#### 5. Push to HuggingFace Hub

```bash
export HUGGINGFACE_ACCESS_TOKEN="hf_..."
python scripts/generate_dataset.py \
    --input data/documents.json \
    --push-to-huggingface \
    --dataset-id "your-username/my-dataset"
```

### Advanced Options

```bash
# See all CLI options
python scripts/generate_dataset.py --help
```

---

## Development

### Running Tests

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. Logging is handled via `loguru`.

---

## References

- [LLM Engineers Handbook](https://github.com/PacktPublishing/LLM-Engineers-Handbook) - Source repository
- [OpenAI API Documentation](https://platform.openai.com/docs/api-reference) - GPT-4o-mini API
- [HuggingFace Datasets](https://huggingface.co/docs/datasets) - Dataset format and Hub
- [LangChain Documentation](https://python.langchain.com/docs) - LLM chain orchestration

---

## License

This project is for educational purposes, based on the LLM Engineers Handbook by Packt Publishing.
