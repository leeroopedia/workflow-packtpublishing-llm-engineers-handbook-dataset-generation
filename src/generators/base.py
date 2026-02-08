"""Abstract base class for dataset generators."""

from abc import ABC, abstractmethod
from typing import Optional

import tiktoken
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from loguru import logger

from src.data.documents import CleanedDocument, DataCategory
from src.data.models import (
    DatasetType,
    InstructDatasetSample,
    PreferenceDatasetSample,
    TrainTestSplit,
    build_dataset,
)
from src.data.prompts import GenerateDatasetSamplesPrompt, Prompt
from src.generators import constants
from src.generators.output_parsers import ListPydanticOutputParser


def _batch(items: list, size: int) -> list[list]:
    """Split a list into batches of the given size."""
    return [items[i : i + size] for i in range(0, len(items), size)]


class DatasetGenerator(ABC):
    """Abstract base class for LLM-powered dataset generators.

    Subclasses must define:
        - dataset_type: Whether this generates instruction or preference data.
        - prompt_template_str: Jinja2 template for the generation prompt.
        - post_process_datasets: How to filter and split the generated samples.

    The generator handles:
        1. Creating prompts from cleaned documents.
        2. Calling the LLM (or mock) to generate samples.
        3. Parsing JSON responses into typed Pydantic models.
        4. Delegating post-processing to the subclass.
    """

    dataset_type: Optional[DatasetType] = None
    prompt_template_str: Optional[str] = None

    system_prompt_template = (
        "You are a helpful assistant who generates {dataset_format} based on the given context. "
        "Provide your response in JSON format."
    )

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        openai_model_id: str = "gpt-4o-mini",
        openai_max_token_window: int = 10000,
        openai_temperature: float = 0.7,
        batch_size: int = 24,
    ):
        self.openai_api_key = openai_api_key
        self.openai_model_id = openai_model_id
        self.openai_max_token_window = openai_max_token_window
        self.openai_temperature = openai_temperature
        self.batch_size = batch_size
        self.tokenizer = tiktoken.encoding_for_model(openai_model_id)

    def get_system_prompt(self) -> Prompt:
        """Build the system prompt that instructs the LLM on output format.

        Returns:
            A Prompt containing the rendered system message.
        """
        assert self.dataset_type is not None

        dataset_format = (
            "instruction-answer pairs"
            if self.dataset_type == DatasetType.INSTRUCTION
            else "instruction-answer triples"
        )
        input_variables = {"dataset_format": dataset_format}
        content = self.system_prompt_template.format(**input_variables)

        return Prompt(
            template=self.system_prompt_template,
            input_variables=input_variables,
            content=content,
        )

    def get_prompts(
        self, documents: list[CleanedDocument]
    ) -> dict[DataCategory, list[GenerateDatasetSamplesPrompt]]:
        """Create generation prompts from cleaned documents.

        Documents are first chunked into extracts, then each extract
        is formatted into a generation prompt using the Jinja2 template.

        Args:
            documents: Cleaned documents to generate prompts from.

        Returns:
            Prompts grouped by DataCategory.
        """
        from src.postprocessing.chunking import extract_substrings

        documents = extract_substrings(documents)

        grouped_prompts: dict[DataCategory, list[GenerateDatasetSamplesPrompt]] = {}
        grouped_documents = CleanedDocument.group_by_category(documents)
        for category, category_docs in grouped_documents.items():
            category_prompts = [self._get_prompt(doc) for doc in category_docs]
            grouped_prompts[category] = category_prompts

        return grouped_prompts

    def _get_prompt(self, document: CleanedDocument) -> GenerateDatasetSamplesPrompt:
        """Create a single generation prompt from a document.

        Args:
            document: Source document to create a prompt from.

        Returns:
            A GenerateDatasetSamplesPrompt with token-truncated content.
        """
        assert self.prompt_template_str is not None

        prompt_template = PromptTemplate.from_template(
            template=self.prompt_template_str,
            template_format="jinja2",
        )
        input_variables = {"extract": document.content}
        prompt_text = prompt_template.format(**input_variables)

        prompt_tokens = self.tokenizer.encode(prompt_text)
        if len(prompt_tokens) > self.openai_max_token_window:
            prompt_tokens = prompt_tokens[: self.openai_max_token_window]
            prompt_text = self.tokenizer.decode(prompt_tokens)

        return GenerateDatasetSamplesPrompt(
            template=prompt_template.template,
            input_variables=input_variables,
            content=prompt_text,
            num_tokens=len(prompt_tokens),
            data_category=document.category,
            document=document,
        )

    def generate(
        self,
        prompts: dict[DataCategory, list[GenerateDatasetSamplesPrompt]],
        test_size: float = 0.2,
        mock: bool = False,
    ) -> TrainTestSplit:
        """Generate dataset samples by calling the LLM and post-processing results.

        Args:
            prompts: Generation prompts grouped by category.
            test_size: Fraction of samples to hold out for testing.
            mock: If True, use fake LLM responses instead of calling the API.

        Returns:
            A TrainTestSplit containing train and test datasets.
        """
        assert self.dataset_type is not None

        if mock:
            llm = FakeListLLM(
                responses=[constants.get_mocked_response(self.dataset_type)]
            )
        else:
            assert self.openai_api_key is not None, (
                "OpenAI API key is required for generation. "
                "Set OPENAI_API_KEY or pass --mock for testing."
            )
            max_tokens = 2000 if self.dataset_type == DatasetType.PREFERENCE else 1200
            llm = ChatOpenAI(
                model=self.openai_model_id,
                api_key=self.openai_api_key,
                max_tokens=max_tokens,
                temperature=self.openai_temperature,
            )

        sample_type = self._get_dataset_sample_type()
        parser = ListPydanticOutputParser(pydantic_object=sample_type)
        chain = llm | parser

        system_prompt_content = self.get_system_prompt().content

        datasets = {}
        for category, category_prompts in prompts.items():
            langchain_prompts = [
                [
                    SystemMessage(content=system_prompt_content),
                    HumanMessage(content=p.content),
                ]
                for p in category_prompts
            ]

            batches = _batch(langchain_prompts, size=self.batch_size)
            all_samples = []

            for batch in batches:
                try:
                    batch_results = chain.batch(batch, stop=None)
                    for sample_list in batch_results:
                        all_samples.extend(sample_list)
                except OutputParserException:
                    logger.exception(
                        f"Failed to parse output JSON for a batch in category '{category}'"
                    )

            dataset = build_dataset(
                dataset_type=self.dataset_type,
                category=category,
                samples=all_samples,
            )
            datasets[category] = dataset
            logger.info(
                f"Generated {len(dataset.samples)} samples for category '{category}'."
            )

        return self.post_process_datasets(datasets, test_size=test_size)

    def _get_dataset_sample_type(
        self,
    ) -> type[InstructDatasetSample] | type[PreferenceDatasetSample]:
        """Return the Pydantic model class for individual samples."""
        return (
            InstructDatasetSample
            if self.dataset_type == DatasetType.INSTRUCTION
            else PreferenceDatasetSample
        )

    @abstractmethod
    def post_process_datasets(
        self, datasets: dict, test_size: float
    ) -> TrainTestSplit:
        """Apply dataset-specific post-processing and create train/test splits.

        Args:
            datasets: Generated datasets grouped by category.
            test_size: Fraction of samples for the test set.

        Returns:
            A TrainTestSplit with train and test data.
        """
        pass


def get_dataset_generator(
    dataset_type: DatasetType, **kwargs
) -> DatasetGenerator:
    """Factory function to get the appropriate generator for a dataset type.

    Args:
        dataset_type: INSTRUCTION or PREFERENCE.
        **kwargs: Additional arguments passed to the generator constructor.

    Returns:
        An InstructionDatasetGenerator or PreferenceDatasetGenerator instance.
    """
    from src.generators.instruction import InstructionDatasetGenerator
    from src.generators.preference import PreferenceDatasetGenerator

    if dataset_type == DatasetType.INSTRUCTION:
        return InstructionDatasetGenerator(**kwargs)
    elif dataset_type == DatasetType.PREFERENCE:
        return PreferenceDatasetGenerator(**kwargs)
    else:
        raise ValueError(f"Invalid dataset type: {dataset_type}")
