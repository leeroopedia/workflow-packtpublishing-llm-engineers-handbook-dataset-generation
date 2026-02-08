#!/usr/bin/env python3
"""
Generate fine-tuning datasets from cleaned documents using GPT-4o-mini.

Supports two dataset types:
  - instruction: Produces instruction-answer pairs for supervised fine-tuning (SFT).
  - preference: Produces instruction-chosen-rejected triples for DPO alignment.

Usage:
    # Generate instruction dataset in mock mode (no API calls)
    python scripts/generate_dataset.py --mock

    # Generate instruction dataset using OpenAI API
    python scripts/generate_dataset.py --config config/instruction.yaml

    # Generate preference dataset
    python scripts/generate_dataset.py --config config/preference.yaml

    # Generate from local JSON documents
    python scripts/generate_dataset.py --input data/documents.json --mock

    # Push to HuggingFace Hub
    python scripts/generate_dataset.py --config config/instruction.yaml --push-to-huggingface
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import yaml
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.documents import CleanedDocument, DataCategory
from src.data.models import DatasetType
from src.generators.base import get_dataset_generator
from src.publishing.huggingface import push_to_huggingface


def load_config(config_path: str) -> dict:
    """Load pipeline configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Configuration dictionary.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_documents_from_json(path: str) -> list[CleanedDocument]:
    """Load cleaned documents from a JSON file.

    Expected JSON format:
        [
            {"content": "...", "category": "articles", "author_full_name": "..."},
            ...
        ]

    Args:
        path: Path to the JSON file.

    Returns:
        List of CleanedDocument instances.
    """
    with open(path) as f:
        raw = json.load(f)

    documents = []
    for item in raw:
        documents.append(
            CleanedDocument(
                content=item["content"],
                category=DataCategory(item.get("category", "articles")),
                author_full_name=item.get("author_full_name", ""),
                platform=item.get("platform", ""),
            )
        )
    return documents


def create_sample_documents() -> list[CleanedDocument]:
    """Create sample documents for demonstration and testing.

    Returns:
        A list of example CleanedDocument instances.
    """
    return [
        CleanedDocument(
            content=(
                "Large Language Models (LLMs) have transformed the field of natural language "
                "processing by enabling machines to generate human-like text. These models are "
                "trained on vast amounts of text data and learn to predict the next token in a "
                "sequence. The transformer architecture, introduced in the 'Attention Is All You "
                "Need' paper, forms the backbone of most modern LLMs. Key components include "
                "self-attention mechanisms that allow the model to weigh the importance of "
                "different parts of the input, feed-forward neural networks for processing, and "
                "positional encodings that help the model understand word order. Fine-tuning these "
                "models on domain-specific data allows them to specialize for particular tasks "
                "while retaining their general language understanding capabilities. Techniques like "
                "LoRA (Low-Rank Adaptation) enable efficient fine-tuning by only updating a small "
                "number of additional parameters rather than the entire model. This makes it "
                "feasible to customize billion-parameter models even with limited computational "
                "resources. The combination of pre-training on large corpora followed by "
                "task-specific fine-tuning has become the dominant paradigm in modern NLP."
            ),
            category=DataCategory.ARTICLES,
            author_full_name="Sample Author",
        ),
        CleanedDocument(
            content=(
                "Building an LLM Twin involves creating a digital replica of your writing style "
                "using AI. The process starts with collecting your written content from various "
                "sources like blog posts, articles, and social media. This raw data is then "
                "cleaned and preprocessed to remove noise while preserving the authentic voice. "
                "Feature engineering transforms the cleaned text into vector embeddings that "
                "capture semantic meaning. These embeddings are stored in a vector database for "
                "efficient retrieval during inference. The fine-tuning process uses supervised "
                "learning with instruction-answer pairs derived from the original content. "
                "Direct Preference Optimization (DPO) can further align the model with preferred "
                "outputs by training on chosen versus rejected response pairs. The final model "
                "can be deployed behind a RAG pipeline that retrieves relevant context from your "
                "content and generates responses in your style. This approach combines the broad "
                "knowledge of a foundation model with the specific writing patterns of an "
                "individual author."
            ),
            category=DataCategory.POSTS,
            author_full_name="Sample Author",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (default: uses built-in defaults)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input JSON file with cleaned documents",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write the generated dataset as JSON",
    )
    parser.add_argument(
        "--dataset-type",
        type=str,
        choices=["instruction", "preference"],
        default=None,
        help="Type of dataset to generate (overrides config)",
    )
    parser.add_argument(
        "--test-split-size",
        type=float,
        default=None,
        help="Fraction of data for the test set (overrides config)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=None,
        help="Use mock LLM responses instead of calling OpenAI API",
    )
    parser.add_argument(
        "--push-to-huggingface",
        action="store_true",
        default=False,
        help="Push generated dataset to HuggingFace Hub",
    )
    parser.add_argument(
        "--dataset-id",
        type=str,
        default=None,
        help="HuggingFace dataset repository ID (e.g., 'username/dataset-name')",
    )

    args = parser.parse_args()

    # Load config
    config = {}
    if args.config:
        config = load_config(args.config)
        logger.info(f"Loaded config from {args.config}")

    # Apply CLI overrides
    dataset_type_str = args.dataset_type or config.get("dataset_type", "instruction")
    dataset_type = DatasetType(dataset_type_str)
    test_split_size = args.test_split_size or config.get("test_split_size", 0.1)
    mock = args.mock if args.mock is not None else config.get("mock", False)
    push_to_hf = args.push_to_huggingface or config.get("push_to_huggingface", False)
    dataset_id = args.dataset_id or config.get("dataset_id")

    openai_api_key = os.environ.get("OPENAI_API_KEY", config.get("openai_api_key"))
    openai_model_id = config.get("openai_model_id", "gpt-4o-mini")
    openai_max_token_window = config.get("openai_max_token_window", 10000)
    openai_temperature = config.get("openai_temperature", 0.7)
    batch_size = config.get("batch_size", 24)

    logger.info(f"Dataset type: {dataset_type.value}")
    logger.info(f"Test split size: {test_split_size}")
    logger.info(f"Mock mode: {mock}")

    # Load documents
    if args.input:
        logger.info(f"Loading documents from {args.input}")
        documents = load_documents_from_json(args.input)
    else:
        logger.info("No input file provided. Using sample documents for demonstration.")
        documents = create_sample_documents()

    logger.info(f"Loaded {len(documents)} documents")

    # Create generator
    generator = get_dataset_generator(
        dataset_type,
        openai_api_key=openai_api_key,
        openai_model_id=openai_model_id,
        openai_max_token_window=openai_max_token_window,
        openai_temperature=openai_temperature,
        batch_size=batch_size,
    )

    # Create prompts
    logger.info("Creating prompts from documents...")
    prompts = generator.get_prompts(documents)
    total_prompts = sum(len(p) for p in prompts.values())
    logger.info(f"Created {total_prompts} prompts across {len(prompts)} categories")

    # Generate dataset
    logger.info("Generating dataset samples...")
    dataset_split = generator.generate(
        prompts, test_size=test_split_size, mock=mock
    )

    # Report results
    train_total = sum(d.num_samples for d in dataset_split.train.values())
    test_total = sum(d.num_samples for d in dataset_split.test.values())
    logger.info(f"Generation complete: {train_total} train samples, {test_total} test samples")

    for category, ds in dataset_split.train.items():
        test_ds = dataset_split.test.get(category)
        test_count = test_ds.num_samples if test_ds else 0
        logger.info(f"  {category.value}: {ds.num_samples} train, {test_count} test")

    # Save output
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        output_data = {
            "dataset_type": dataset_type.value,
            "test_split_size": test_split_size,
            "train": {
                cat.value: [s.model_dump() for s in ds.samples]
                for cat, ds in dataset_split.train.items()
            },
            "test": {
                cat.value: [s.model_dump() for s in ds.samples]
                for cat, ds in dataset_split.test.items()
            },
        }
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)
        logger.info(f"Saved dataset to {output_path}")

    # Push to HuggingFace
    if push_to_hf:
        hf_token = os.environ.get("HUGGINGFACE_ACCESS_TOKEN", "")
        push_to_huggingface(
            dataset=dataset_split,
            dataset_id=dataset_id,
            huggingface_token=hf_token,
        )

    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
