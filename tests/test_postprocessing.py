"""Tests for post-processing utilities: chunking, filtering, and splitting."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.documents import CleanedDocument, DataCategory
from src.data.models import (
    InstructDataset,
    InstructDatasetSample,
    PreferenceDataset,
    PreferenceDatasetSample,
)
from src.postprocessing.chunking import chunk_text, extract_substrings
from src.postprocessing.filtering import filter_answer_format, filter_short_answers
from src.postprocessing.splitting import (
    create_instruct_train_test_split,
    create_preference_train_test_split,
)


def test_chunk_text_short():
    text = "Short text."
    chunks = chunk_text(text, min_length=5, max_length=100)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_long():
    text = "A" * 500 + ". " + "B" * 500 + ". " + "C" * 500
    chunks = chunk_text(text, min_length=100, max_length=600)
    assert len(chunks) >= 2


def test_extract_substrings():
    doc = CleanedDocument(
        content="X" * 3000,
        category=DataCategory.ARTICLES,
        author_full_name="Test",
    )
    extracts = extract_substrings([doc], min_length=1000, max_length=2000)
    assert len(extracts) >= 2
    for ext in extracts:
        assert ext.category == DataCategory.ARTICLES


def test_filter_short_answers():
    samples = [
        PreferenceDatasetSample(instruction="Q1", rejected="R1", chosen="A" * 200),
        PreferenceDatasetSample(instruction="Q2", rejected="R2", chosen="Short"),
    ]
    data = {
        DataCategory.ARTICLES: PreferenceDataset(
            category=DataCategory.ARTICLES, samples=samples
        )
    }
    filtered = filter_short_answers(data, min_length=100)
    assert filtered[DataCategory.ARTICLES].num_samples == 1


def test_filter_answer_format():
    samples = [
        PreferenceDatasetSample(
            instruction="Q1", rejected="R1", chosen="Valid answer."
        ),
        PreferenceDatasetSample(
            instruction="Q2", rejected="R2", chosen="lowercase start."
        ),
        PreferenceDatasetSample(
            instruction="Q3", rejected="R3", chosen="No ending punctuation"
        ),
    ]
    data = {
        DataCategory.POSTS: PreferenceDataset(
            category=DataCategory.POSTS, samples=samples
        )
    }
    filtered = filter_answer_format(data)
    assert filtered[DataCategory.POSTS].num_samples == 1


def test_create_instruct_train_test_split():
    samples = [
        InstructDatasetSample(instruction=f"Q{i}", answer=f"A{i}") for i in range(10)
    ]
    data = {
        DataCategory.ARTICLES: InstructDataset(
            category=DataCategory.ARTICLES, samples=samples
        )
    }
    split = create_instruct_train_test_split(data, test_size=0.2, random_state=42)
    train_count = split.train[DataCategory.ARTICLES].num_samples
    test_count = split.test[DataCategory.ARTICLES].num_samples
    assert train_count + test_count == 10
    assert test_count == 2


def test_create_preference_train_test_split():
    samples = [
        PreferenceDatasetSample(
            instruction=f"Q{i}", rejected=f"R{i}", chosen=f"C{i}"
        )
        for i in range(20)
    ]
    data = {
        DataCategory.POSTS: PreferenceDataset(
            category=DataCategory.POSTS, samples=samples
        )
    }
    split = create_preference_train_test_split(data, test_size=0.1, random_state=42)
    train_count = split.train[DataCategory.POSTS].num_samples
    test_count = split.test[DataCategory.POSTS].num_samples
    assert train_count + test_count == 20
    assert test_count == 2


if __name__ == "__main__":
    test_chunk_text_short()
    test_chunk_text_long()
    test_extract_substrings()
    test_filter_short_answers()
    test_filter_answer_format()
    test_create_instruct_train_test_split()
    test_create_preference_train_test_split()
    print("All tests passed!")
