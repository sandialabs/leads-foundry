from abc import ABC, abstractmethod
from typing import Sequence, Dict, Any
from importlib.metadata import version, PackageNotFoundError

from torch import nn, Tensor
from lightning import LightningModule


try:
    __version__ = version("leads_foundry")
except PackageNotFoundError:
    __version__ = "unknown"


# Define some output types
Input = Tensor  # Typically tensors or sequence of tensors
Output = Tensor | tuple[Tensor, Dict[str, Any]]  # Outputs can include auxiliary data


class IdentityWithKwargs(nn.Module):
    """Identity module that passes through both tensor and kwargs."""

    def forward(self, x: Tensor, **kwargs) -> Output:
        return x, kwargs


class Backbone(nn.Module, ABC):
    @abstractmethod
    def forward(self, u: Tensor, **kwargs) -> Output:
        """
        Args:
            u: Core backbone input (e.g. (B, S, D) or (B, C, H, W) etc)
            kwargs: Backbone-specific options (attention masks, caches, etc.)

        Returns:
            - Tensor
            - or (Tensor, aux_dict) where aux_dict can include attention masks, MAE outputs, etc.
        """
        raise NotImplementedError

    def freeze(self):
        """Freeze all parameters in the backbone."""
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze(self):
        """Unfreeze all parameters in the backbone."""
        for param in self.parameters():
            param.requires_grad = True


class TaskPreprocess(nn.Module, ABC):
    @abstractmethod
    def forward(self, u: Input, **kwargs) -> Output:
        """
        Args:
            u: Tensors requiring task-specific preprocessing
            kwargs: Parameters for masking, noise levels, etc.

        Returns:
            - Tensor
            - or (Tensor, aux_dict) where aux_dict includes MAE outputs, noise levels, BERT MLM, etc.
        """
        raise NotImplementedError


class TaskHead(nn.Module, ABC):
    @abstractmethod
    def forward(self, u: Input, **kwargs) -> Tensor | tuple[Tensor, Tensor]:
        """
        Args:
            u: Tensors from backbone
            kwargs: Dicts from backbone (e.g., for MAE masking)

        Returns:
            - Tensor: predictions only (supervised case)
            - tuple[Tensor, Tensor]: (predictions, targets) for self-supervised
        """
        raise NotImplementedError


class Tokenizer(nn.Module, ABC):
    @abstractmethod
    def forward(self, u: Input, **kwargs) -> Output:
        """
        Args:
            u: Tensors from data loader, converted to backbone format
            kwargs: Additional tokenizer-specific parameters

        Returns:
            - Tensor
            - or (Tensor, aux_dict)
        """
        raise NotImplementedError


class Normalizer(nn.Module, ABC):
    """Normalizes a tensor, optionally returning stats needed for denormalization.

    ``forward`` always returns ``(normalized_tensor, stats_dict)``.  Stats are
    normalizer-specific (e.g. ``{"mean": ..., "std": ...}`` for RevIN) and may
    be an empty dict when denormalization is not needed.
    """

    @abstractmethod
    def forward(self, x: Tensor) -> tuple[Tensor, Dict[str, Any]]:
        raise NotImplementedError

    def denormalize(self, x: Tensor, stats: Dict[str, Any]) -> Tensor:
        """Inverse of normalization.  Override when denormalization is supported."""
        raise NotImplementedError("This normalizer does not support denormalization")


class PreprocessPipeline(TaskPreprocess):
    """Chains multiple TaskPreprocess modules sequentially.

    Each stage receives the tensor output of the previous stage plus the
    accumulated aux dict. Aux dicts are merged left-to-right.
    """

    def __init__(self, stages: list[TaskPreprocess]):
        super().__init__()
        self.stages = nn.ModuleList(stages)

    def forward(self, u: Input, **kwargs) -> Output:
        aux = dict(kwargs)
        tensor = u
        for stage in self.stages:
            out = stage(tensor, **aux)
            if isinstance(out, tuple):
                tensor, stage_aux = out
                aux.update(stage_aux)
            else:
                tensor = out
        return tensor, aux


class MultiTaskHead(TaskHead):
    """Combines multiple task heads for multi-task learning."""

    def __init__(self, *taskheads):
        super().__init__()
        self.taskheads = nn.ModuleList(taskheads)

    def forward(self, y: Input, **kwargs) -> Sequence[Tensor]:
        return [taskhead(y, **kwargs) for taskhead in self.taskheads]


class Task(LightningModule):
    def __init__(
        self,
        backbone: Backbone,
        taskhead: TaskHead | Sequence[TaskHead],
        tokenizer: Tokenizer | None = None,
        preprocess: TaskPreprocess | list[TaskPreprocess] | None = None,
        *,
        preprocess_first: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)  # Pass kwargs to LightningModule
        self.preprocess_first = preprocess_first

        self.backbone = backbone

        # Handle taskhead as single module, sequence
        if isinstance(taskhead, Sequence):
            self.taskhead: nn.ModuleList = nn.ModuleList(taskhead)
        else:
            self.taskhead: nn.ModuleList = nn.ModuleList([taskhead])

        # Besides the backbone and taskhead(s), the other components are technically optional
        self.tokenizer = tokenizer if tokenizer is not None else IdentityWithKwargs()
        if isinstance(preprocess, list):
            preprocess = PreprocessPipeline(preprocess)
        self.preprocess = preprocess if preprocess is not None else IdentityWithKwargs()

        # Ignore nn.Module attributes - they're already saved by PyTorch
        self.save_hyperparameters(
            # ignore=["backbone", "taskhead", "tokenizer", "preprocess", "taskhead"]
        )

    def forward(
        self, inputs: Input, *, preprocess_first: bool | None = None
    ) -> Output | Sequence[Tensor]:
        """
        General foundation model pretraining construction; in theory this should be good enough for almost all tasks if
        we're using a dictionary as auxillary values to pass around.
        """
        if preprocess_first is None:
            preprocess_first = self.preprocess_first

        # Helper to unpack outputs
        def unpack(output: Output) -> tuple[Tensor, Dict[str, Any]]:
            if isinstance(output, tuple):
                tensor, aux = output
                return tensor, aux
            return output, {}

        if preprocess_first:
            preprocessed = self.preprocess(inputs)
            tensor, aux = unpack(preprocessed)
            tokenized = self.tokenizer(tensor, **aux)
        else:
            tokenized = self.tokenizer(inputs)
            tokenized, aux = unpack(tokenized)
            tokenized = self.preprocess(tokenized, **aux)

        # Unpack tokenized output before passing to backbone
        tensor, aux = unpack(tokenized)
        latents = self.backbone(tensor, **aux)

        # Unpack latents before passing to heads
        tensor, aux = unpack(latents)
        outputs = [head(tensor, **aux) for head in self.taskhead]

        return outputs

    @abstractmethod
    def training_step(self):
        raise NotImplementedError

    # @abstractmethod
    # def configure_optimizers(self):
    #     raise NotImplementedError
