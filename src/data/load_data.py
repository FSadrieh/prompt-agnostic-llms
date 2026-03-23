import torch
from datasets import load_from_disk
from print_on_steroids import logger
from torchdata.stateful_dataloader import StatefulDataLoader

from src.data.utils import get_processed_dataset_path


class DataLoader:
    """This class handles all data loading."""

    def __init__(self, cfg: DictConfig, world_size: int, rank: int):
        self.cfg = cfg
        self.world_size = world_size
        self.rank = rank
        self.batch_sizes = {
            "train": cfg.batch_size_train,
            "validation": cfg.batch_size_val,
            "test": cfg.batch_size_test,
        }
        self.tokenizer_name = cfg.tokenizer._component_.split(".")[-1]
        self.train_dataloader, self.eval_dataloader = self._get_dataloaders()

        # Number of training steps in each epoch depends on the number of batches produced
        # by the dataloader, the max_steps_per_epoch param set by the user and the
        # gradient_accumulation_steps param. This value is used for logging and tracking
        # training state. The computation should happen after the dataloader has been setup
        # TODO: Check that this happens at the correct step
        self.steps_per_epoch = (
            (len(self.train_dataloader) // cfg.gradient_accumulation_steps)
            if self.train_dataloader is not None
            else 0
        )

        if (
            cfg.max_steps_per_epoch is not None
            and cfg.max_steps_per_epoch < self.steps_per_epoch
        ):
            self.steps_per_epoch = cfg.max_steps_per_epoch

    def _get_dataloaders(self) -> tuple[StatefulDataLoader | None, StatefulDataLoader]:
        """Function to get the dataloaders for training, validation and testing.

        Args:
            data_location (str): Location of the data.
            dataset_name (str): Name of the dataset.
            tokenizer_name (str): Name of the tokenizer used in preprocessing.
            run_test (bool): Whether to only load the test dataloader.
            batch_sizes (dict[str, int]): Batch sizes for train, validation and test.
            test_on_val_data (bool): Whether to use validation data for testing.
        Returns:
            dict[str, StatefulDataLoader | None]: Dictionary containing the train, validation and test dataloaders.

        Hint: You must first prepare the data using the prepare_data.py script before using this function.
        """

        if not self.cfg.run_test:
            splits = ["train", "validation"]
        else:
            splits = ["validation"] if self.cfg.test_on_val_data else ["test"]

        dataloaders = {"train": None, "validation": None, "test": None}

        for split in splits:
            assert (
                self.batch_sizes[split] % self.world_size == 0
                and self.batch_sizes[split] >= self.world_size
            ), (
                f"Batch size for {split} must be divisible by world size and greater/equal than world_size."
            )
            batch_size_per_gpu = self.batch_sizes[split] // self.world_size
            dataset = self._get_dataset(split)
            dataloaders[split] = StatefulDataLoader(
                dataset=dataset,
                batch_size=1,
                collate_fn=self._get_collator(batch_size_per_gpu),
                drop_last=False,
            )
        return dataloaders["train"], (
            dataloaders["validation"]
            if self.cfg.test_on_val_data or self.cfg.run_test
            else dataloaders["test"]
        )

    def _get_dataset(self, split: str) -> None:
        """Function to load the processed dataset from disk."""
        processed_data_path = get_processed_dataset_path(
            self.cfg.data_location,
            self.cfg.dataset_name,
            self.tokenizer_name,
            split,
            self.batch_sizes[split],
        )
        try:
            dataset = load_from_disk(processed_data_path)
            logger.info("Successfully loaded processed dataset from disk.")
            return dataset
        except OSError as exc:
            raise OSError(
                "Could not load processed dataset! Make sure to prepare it."
            ) from exc

    def _get_collator(self, batch_size_per_gpu: int):
        def _collate_single_template_batch(
            batch: dict[str, list[list[int | str]]],
        ) -> dict[str, torch.Tensor | list[str]]:
            """Helper function to collate a batch of examples into tensors. To support DDP we split the batch into sub-batches based on the rank of the GPU."""
            templates: list[str] = batch.pop("templates")
            batch_start = self.rank * batch_size_per_gpu
            batch_end = min((self.rank + 1) * batch_size_per_gpu, len(templates))
            collated_batch: dict[str, torch.Tensor | list[str]] = {
                k: torch.tensor(v[batch_start:batch_end]) for k, v in batch.items()
            }
            collated_batch["templates"] = templates[batch_start:batch_end]
            return collated_batch

        def collate(
            examples: tuple[dict[str, list[dict[str, list[list[int | str]]]]]],
        ) -> list[dict[str, torch.Tensor | str]]:
            """Collate function for single template batches data mode. Returns a list of batches, one per template."""
            collated_batch = []
            for example in examples[0]["batches"]:
                collated_batch.append(_collate_single_template_batch(example))
            return collated_batch

        return collate
