"""Preference dataset generator for Direct Preference Optimization (DPO)."""

from loguru import logger

from src.data.documents import DataCategory
from src.data.models import DatasetType, PreferenceDataset, PreferenceTrainTestSplit
from src.generators.base import DatasetGenerator
from src.postprocessing.filtering import filter_answer_format, filter_short_answers
from src.postprocessing.splitting import create_preference_train_test_split


class PreferenceDatasetGenerator(DatasetGenerator):
    """Generates preference triples (instruction/chosen/rejected) from cleaned documents.

    Uses GPT-4o-mini to produce five instruction-answer triples per document
    extract. Each triple contains:
    - An instruction asking about a topic in the context.
    - A 'rejected' answer: a generated response (lower quality).
    - A 'chosen' answer: a verbatim excerpt from the source (higher quality).

    After generation, applies filtering to remove short answers and answers
    with incorrect formatting before creating the train/test split.
    """

    dataset_type = DatasetType.PREFERENCE

    prompt_template_str = (
        "Based on the following extract, generate five instruction-answer triples. "
        "Each triple should consist of:\n"
        "1. An instruction asking about a specific topic in the context.\n"
        "2. A generated answer that attempts to answer the instruction based on the context, "
        "named as 'rejected'.\n"
        "3. An extracted answer that is a relevant excerpt directly from the given context, "
        "named as 'chosen'.\n\n"
        "Instructions must be self-contained and general, without explicitly mentioning a "
        "context, system, course, or extract.\n\n"
        "Important:\n"
        "- Ensure that the extracted answer, the chosen one, is a verbatim copy from the "
        "context, including all punctuation and apostrophes.\n"
        "- Do not add any ellipsis (...) or [...] to indicate skipped text in the extracted answer.\n"
        "- If the relevant text is not continuous, use two separate sentences from the context "
        "instead of skipping text.\n\n"
        "Structure the answer in JSON format, ready to be loaded in Python by json.loads(), "
        "as a list of objects.\n"
        "Do not add any extra characters and provide your response in JSON format with the "
        "following structure:\n"
        "[\n"
        "    {\n"
        '        "instruction": "...",\n'
        '        "rejected": "...",\n'
        '        "chosen": "..."\n'
        "    },\n"
        "    ...\n"
        "]\n\n"
        "Extract:\n"
        "{{extract}}"
    )

    def post_process_datasets(
        self,
        datasets: dict[DataCategory, PreferenceDataset],
        test_size: float,
    ) -> PreferenceTrainTestSplit:
        """Filter and split preference datasets.

        Applies two quality filters before splitting:
        1. Removes samples where the chosen answer is shorter than 100 characters.
        2. Removes samples where the chosen answer has incorrect formatting.

        Args:
            datasets: Preference datasets grouped by category.
            test_size: Fraction of samples for the test set.

        Returns:
            A PreferenceTrainTestSplit with filtered train and test data.
        """
        datasets = filter_short_answers(datasets)
        datasets = filter_answer_format(datasets)

        remaining = sum(d.num_samples for d in datasets.values())
        logger.info(
            f"Filtered out short answers and answers with incorrect format. "
            f"Remaining samples: {remaining}"
        )

        return create_preference_train_test_split(
            datasets, test_size=test_size, random_state=42
        )
