"""Quality filters for preference dataset samples."""

from src.data.documents import DataCategory
from src.data.models import PreferenceDataset, PreferenceDatasetSample


def filter_short_answers(
    data: dict[DataCategory, PreferenceDataset],
    min_length: int = 100,
) -> dict[DataCategory, PreferenceDataset]:
    """Remove preference samples where the chosen answer is too short.

    Args:
        data: Preference datasets grouped by category.
        min_length: Minimum acceptable length for chosen answers.

    Returns:
        Filtered datasets with short answers removed.
    """

    def is_long_enough(sample: PreferenceDatasetSample) -> bool:
        return len(sample.chosen) >= min_length

    filtered = {}
    for category, dataset in data.items():
        kept = list(filter(is_long_enough, dataset.samples))
        filtered[category] = PreferenceDataset(category=category, samples=kept)

    return filtered


def filter_answer_format(
    data: dict[DataCategory, PreferenceDataset],
) -> dict[DataCategory, PreferenceDataset]:
    """Remove preference samples where the chosen answer has incorrect formatting.

    Valid answers must:
    - Be non-empty.
    - Start with an uppercase letter.
    - End with a period, exclamation mark, or question mark.

    Args:
        data: Preference datasets grouped by category.

    Returns:
        Filtered datasets with incorrectly formatted answers removed.
    """

    def is_valid_format(sample: PreferenceDatasetSample) -> bool:
        chosen = sample.chosen
        return (
            len(chosen) > 0
            and chosen[0].isupper()
            and chosen[-1] in (".", "!", "?")
        )

    filtered = {}
    for category, dataset in data.items():
        kept = list(filter(is_valid_format, dataset.samples))
        filtered[category] = PreferenceDataset(category=category, samples=kept)

    return filtered
