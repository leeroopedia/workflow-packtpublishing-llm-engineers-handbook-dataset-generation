"""Upload generated datasets to HuggingFace Hub."""

from loguru import logger

from src.data.models import TrainTestSplit


def push_to_huggingface(
    dataset: TrainTestSplit,
    dataset_id: str,
    huggingface_token: str,
    flatten: bool = True,
) -> None:
    """Push a train/test split dataset to HuggingFace Hub.

    Converts the internal dataset representation to HuggingFace format
    and uploads both train and test splits to the specified repository.

    Args:
        dataset: The TrainTestSplit to upload.
        dataset_id: HuggingFace repository ID (e.g., "username/dataset-name").
        huggingface_token: HuggingFace access token for authentication.
        flatten: If True, concatenate all category datasets before uploading.

    Raises:
        AssertionError: If dataset_id or token is missing.
    """
    assert dataset_id, "Dataset ID is required for pushing to HuggingFace Hub."
    assert huggingface_token, "HuggingFace access token is required."

    logger.info(f"Pushing dataset '{dataset_id}' to HuggingFace Hub...")

    hf_dataset = dataset.to_huggingface(flatten=flatten)
    hf_dataset.push_to_hub(dataset_id, token=huggingface_token)

    logger.info(f"Successfully pushed dataset to https://huggingface.co/datasets/{dataset_id}")
