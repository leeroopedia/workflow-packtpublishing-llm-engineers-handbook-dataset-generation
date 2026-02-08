"""Train/test splitting utilities for instruction and preference datasets."""

from sklearn.model_selection import train_test_split

from src.data.documents import DataCategory
from src.data.models import (
    InstructDataset,
    InstructDatasetSample,
    InstructTrainTestSplit,
    PreferenceDataset,
    PreferenceDatasetSample,
    PreferenceTrainTestSplit,
)


def create_instruct_train_test_split(
    data: dict[DataCategory, InstructDataset],
    test_size: float = 0.2,
    random_state: int = 42,
) -> InstructTrainTestSplit:
    """Create a train/test split for instruction datasets.

    Splits each category's samples independently using stratified random
    sampling with a fixed random seed for reproducibility.

    Args:
        data: Instruction datasets grouped by category.
        test_size: Fraction of samples for the test set.
        random_state: Random seed for reproducibility.

    Returns:
        An InstructTrainTestSplit with train and test data per category.
    """
    train_data: dict[DataCategory, InstructDataset] = {}
    test_data: dict[DataCategory, InstructDataset] = {}

    for category, dataset in data.items():
        samples = dataset.samples
        sample_dicts = [s.model_dump() for s in samples]

        if len(sample_dicts) > 0:
            train_dicts, test_dicts = train_test_split(
                sample_dicts, test_size=test_size, random_state=random_state
            )
            train_samples = [InstructDatasetSample(**d) for d in train_dicts]
            test_samples = [InstructDatasetSample(**d) for d in test_dicts]
        else:
            train_samples = []
            test_samples = []

        train_data[category] = InstructDataset(
            category=category, samples=train_samples
        )
        test_data[category] = InstructDataset(
            category=category, samples=test_samples
        )

    return InstructTrainTestSplit(
        train=train_data, test=test_data, test_split_size=test_size
    )


def create_preference_train_test_split(
    data: dict[DataCategory, PreferenceDataset],
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreferenceTrainTestSplit:
    """Create a train/test split for preference datasets.

    Splits each category's samples independently using stratified random
    sampling with a fixed random seed for reproducibility.

    Args:
        data: Preference datasets grouped by category.
        test_size: Fraction of samples for the test set.
        random_state: Random seed for reproducibility.

    Returns:
        A PreferenceTrainTestSplit with train and test data per category.
    """
    train_data: dict[DataCategory, PreferenceDataset] = {}
    test_data: dict[DataCategory, PreferenceDataset] = {}

    for category, dataset in data.items():
        samples = dataset.samples
        sample_dicts = [s.model_dump() for s in samples]

        if len(sample_dicts) > 0:
            train_dicts, test_dicts = train_test_split(
                sample_dicts, test_size=test_size, random_state=random_state
            )
            train_samples = [PreferenceDatasetSample(**d) for d in train_dicts]
            test_samples = [PreferenceDatasetSample(**d) for d in test_dicts]
        else:
            train_samples = []
            test_samples = []

        train_data[category] = PreferenceDataset(
            category=category, samples=train_samples
        )
        test_data[category] = PreferenceDataset(
            category=category, samples=test_samples
        )

    return PreferenceTrainTestSplit(
        train=train_data, test=test_data, test_split_size=test_size
    )
