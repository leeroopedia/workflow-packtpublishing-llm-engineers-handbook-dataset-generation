"""Instruction dataset generator for supervised fine-tuning (SFT)."""

from src.data.documents import DataCategory
from src.data.models import DatasetType, InstructDataset, InstructTrainTestSplit
from src.generators.base import DatasetGenerator
from src.postprocessing.splitting import create_instruct_train_test_split


class InstructionDatasetGenerator(DatasetGenerator):
    """Generates instruction-answer pairs from cleaned documents.

    Uses GPT-4o-mini to produce five instruction-answer pairs per document
    extract. Each instruction asks about a specific topic from the extract,
    and each answer provides a relevant paragraph mimicking the writing style.

    Example output format:
        [
            {"instruction": "Explain the concept of an LLM Twin.",
             "answer": "An LLM Twin is an AI character that mimics..."},
            ...
        ]
    """

    dataset_type = DatasetType.INSTRUCTION

    prompt_template_str = (
        "Based on the following extract, generate five instruction-answer pairs. "
        "Each instruction must ask to write about a specific topic contained in the context. "
        "Each answer must provide a relevant paragraph based on the information found in the context. "
        "Only use concepts from the context to generate the instructions. "
        "Instructions must never explicitly mention a context, a system, a course, or an extract. "
        "Instructions must be self-contained and general. "
        "Answers must imitate the writing style of the context. "
        "\n"
        "Example instruction: Explain the concept of an LLM Twin. "
        "Example answer: An LLM Twin is essentially an AI character that mimics your writing "
        "style, personality, and voice. It's designed to write just like you by incorporating "
        "these elements into a language model. The idea is to create a digital replica of your "
        "writing habits using advanced AI techniques. "
        "\n"
        "Structure the answer in JSON format, ready to be loaded in Python by json.loads(), "
        "as a list of objects.\n"
        "Do not add any extra characters and provide your response in JSON format with the "
        "following structure:\n"
        "[\n"
        '    {"instruction": "...", "answer": "..."},\n'
        "    ...\n"
        "]\n\n"
        "Extract:\n"
        "{{extract}}"
    )

    def post_process_datasets(
        self,
        datasets: dict[DataCategory, InstructDataset],
        test_size: float,
    ) -> InstructTrainTestSplit:
        """Create a train/test split from instruction datasets.

        Args:
            datasets: Instruction datasets grouped by category.
            test_size: Fraction of samples for the test set.

        Returns:
            An InstructTrainTestSplit with train and test data.
        """
        return create_instruct_train_test_split(
            datasets, test_size=test_size, random_state=42
        )
