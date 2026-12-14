# %%
# ruff: noqa: D100, D103, PLR0913, RUF002

import inspect
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence, Sized
from dataclasses import dataclass
from functools import wraps
from statistics import fmean
from time import perf_counter
from typing import Literal, Never, Protocol, cast, overload, override

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)

plt.ion()


if False:
    plt.style.use("dark_background")


# %%
type TimingScalar = str | int | float | bool | None


class TimedCallable[**P, R](Protocol):
    """Callable with a queryable timing history."""

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Call the wrapped function."""
        ...

    def timed(self, **filters: TimingScalar) -> list[float]:
        """Return durations in seconds for successful calls matching the filters."""
        ...


def timed[**P, R](func: Callable[P, R]) -> TimedCallable[P, R]:
    signature = inspect.signature(func)
    has_verbose = "verbose" in signature.parameters
    history: list[tuple[dict[str, TimingScalar], float]] = []

    def get_timings(**filters: TimingScalar) -> list[float]:
        for name, value in filters.items():
            if name not in signature.parameters:
                msg = f"Unknown timing filter: {name!r}."
                raise TypeError(msg)
            if not isinstance(value, (str, int, float, type(None))):
                msg = f"Timing filter {name!r} must be a scalar."
                raise TypeError(msg)

        return [
            elapsed
            for arguments, elapsed in history
            if all(name in arguments and arguments[name] == value for name, value in filters.items())
        ]

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        verbose = True if has_verbose else kwargs.pop("verbose", True)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if has_verbose:
            verbose = bound.arguments["verbose"]

        start = perf_counter()

        try:
            result = func(*args, **kwargs)
        finally:
            elapsed = perf_counter() - start
            if verbose:
                logger = logging.getLogger(func.__module__)
                name = getattr(func, "__name__", type(func).__name__)
                logger.info(f"{name}: {elapsed:.0f} s")

        scalars = {
            name: value for name, value in bound.arguments.items() if isinstance(value, (str, int, float, type(None)))
        }
        history.append((scalars, elapsed))
        return result

    wrapper.__dict__["timed"] = get_timings
    return cast("TimedCallable[P, R]", wrapper)


# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")


# %%
Loss = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(kw_only=True)
class TrainSet:
    """Model and resources shared by training and evaluation."""

    model: nn.Sequential
    optimizer: Optimizer
    loss: Loss
    device: torch.device


@dataclass(kw_only=True)
class ModelConfig:
    """Dimensions and device for a new model."""

    in_features: int
    inter_features: int
    out_features: int
    device: torch.device
    hidden_layers: int = 1
    activation: Callable[[], nn.Module] = nn.ReLU


# %%


img_size = 14

transform = transforms.Compose(
    [transforms.Resize((img_size, img_size)), transforms.ToTensor(), transforms.Lambda(torch.flatten)]
)
train_set = datasets.MNIST(root="../data", train=True, download=True, transform=transform)
test_set = datasets.MNIST(root="../data", train=False, download=True, transform=transform)

logger.info(f"Train size: {len(train_set)}")
logger.info(f"Test size:  {len(test_set)}")

# %%
train_size = 6000
test_size = 1000


def get_subset[T](dataset: Dataset[T], size: int) -> Subset[T]:
    """Выбираем случайное подмножество примеров из датасета.

    Args:
        dataset (Dataset): Исходный датасет, из которого будет выбрано подмножество.
        size (int): Количество примеров в подмножестве.

    Returns:
        Subset: Подмножество датасета (объект torch.utils.data.Subset).

    """
    indices = np.random.choice(np.arange(len(cast("Sized", dataset))), size=size, replace=False)  # noqa: NPY002
    return Subset(dataset, indices.tolist())


train_subset = get_subset(train_set, train_size)
test_subset = get_subset(test_set, test_size)

logger.info(f"Train size new: {len(train_subset)}")
logger.info(f"Test size new:  {len(test_subset)}")


# %%

type BatchNormMode = bool | Literal["AfterActivation"]


def batch_norm_label(mode: BatchNormMode) -> str:
    if mode is False:
        return "No BatchNorm"
    if mode is True:
        return "BatchNorm before ReLU"
    return "BatchNorm after ReLU"


def accuracy(logits: torch.Tensor, target: torch.Tensor) -> float:
    """Оценка метрики точности для логитов и таргета.

    Args:
        logits (torch.Tensor): Логиты модели (сырые предсказания).
        target (torch.Tensor): Истинные метки.

    """
    return float((logits.argmax(dim=1) == target).float().mean().item())


def evaluate(
    training: TrainSet,
    loader: DataLoader[tuple[torch.Tensor, int]],
) -> tuple[float, float]:
    """Оценка лосса и точности для модели.

    Args:
        training: Модель и настройки обучения.
        loader (DataLoader): Загрузчик данных для валидации/теста.

    """
    # Переводим модель в режим оценки (evaluation mode)
    training.model.eval()

    # Здесь будем считать общий лосса и точность
    total_loss = 0.0
    total_accuracy = 0.0
    total_size = 0

    with torch.no_grad():
        for inputs, targets in loader:
            x_batch = inputs.to(training.device)
            y_batch = targets.to(training.device)

            # Получаем предсказания модели и считаем лосс
            logits = training.model(x_batch)
            loss = float(training.loss(logits, y_batch).item())

            # Считаем точность для текущего батча
            batch_accuracy = accuracy(logits, y_batch)

            # Взвешиваем лосс и точность по размеру батча.
            batch_size = int(x_batch.size(0))
            total_loss += loss * batch_size
            total_accuracy += batch_accuracy * batch_size
            total_size += batch_size

    if total_size == 0:
        msg = "Cannot evaluate a model without samples."
        raise ValueError(msg)

    # Считаем средние значения лосса и точности по всей выборке
    avg_loss = total_loss / total_size
    avg_accuracy = total_accuracy / total_size
    return avg_loss, avg_accuracy


@timed
def train_one_epoch(
    *,
    training: TrainSet,
    loader: DataLoader[tuple[torch.Tensor, int]],
    verbose: bool = True,  # noqa: ARG001
    batch_size: int,  # noqa: ARG001
    batch_norm: BatchNormMode,  # noqa: ARG001
) -> tuple[float, float]:
    """Одна эпоха обучения.

    Args:
        training: Модель и настройки обучения.
        loader: Загрузчик данных для обучения.
        verbose: Флаг для вывода информации о времени выполнения.
        batch_size: Размер батча для группировки замеров времени.
        batch_norm: Режим BatchNorm для группировки замеров времени.

    """
    # Переводим модель в режим обучения (training mode)
    training.model.train()

    # Здесь будем считать общий лосса и точность за эпоху
    running_loss = 0.0
    running_accuracy = 0.0
    total_size = 0

    for inputs, targets in loader:
        x_batch = inputs.to(training.device)
        y_batch = targets.to(training.device)
        training.optimizer.zero_grad()

        # Шаг обучения. При затруднениях посмотри ноутбуки занятия.
        y_pred = training.model(x_batch)

        # Вычисляем функцию потерь
        loss = training.loss(y_pred, y_batch)
        loss.backward()

        training.optimizer.step()

        # Считаем точность для текущего батча
        batch_accuracy = accuracy(y_pred, y_batch)

        # Взвешиваем лосс и точность по размеру батча.
        sample_count = int(x_batch.size(0))
        running_loss += loss.item() * sample_count
        running_accuracy += batch_accuracy * sample_count
        total_size += sample_count

    if total_size == 0:
        msg = "Cannot train a model without samples."
        raise ValueError(msg)

    # Считаем средние значения лосса и точности по всей эпохе
    epoch_loss = running_loss / total_size
    epoch_accuracy = running_accuracy / total_size
    return epoch_loss, epoch_accuracy


# %%
def make_train_set(
    config: ModelConfig, *, batch_norm: BatchNormMode = False, dropout: float = 0.0, weight_decay: float = 0.0
) -> TrainSet:
    layers: list[nn.Module] = []
    in_features = config.in_features
    for _ in range(config.hidden_layers):
        layers += [
            nn.Linear(in_features=in_features, out_features=config.inter_features),
            *((nn.BatchNorm1d(config.inter_features),) if batch_norm is True else ()),
            config.activation(),
            *((nn.BatchNorm1d(config.inter_features),) if batch_norm == "AfterActivation" else ()),
            *((nn.Dropout(dropout),) if dropout else ()),
        ]
        in_features = config.inter_features
    layers.append(nn.Linear(in_features=in_features, out_features=config.out_features))
    model = nn.Sequential(*layers).to(config.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=weight_decay)
    return TrainSet(model=model, optimizer=optimizer, loss=nn.CrossEntropyLoss(), device=config.device)


# %%
@dataclass(kw_only=True)
class EvalLoaders:
    """Loaders for scoring the train, validation, and test subsets."""

    train: DataLoader[tuple[torch.Tensor, int]]
    validation: DataLoader[tuple[torch.Tensor, int]]
    test: DataLoader[tuple[torch.Tensor, int]]


def make_eval_loaders(
    *,
    train: Dataset[tuple[torch.Tensor, int]],
    test: Dataset[tuple[torch.Tensor, int]],
    batch_size: int = 64,
) -> EvalLoaders:
    fit_subset, validation_subset = random_split(train, [0.9, 0.1], generator=torch.Generator().manual_seed(0))
    return EvalLoaders(
        train=DataLoader(fit_subset, batch_size=batch_size),
        validation=DataLoader(validation_subset, batch_size=batch_size),
        test=DataLoader(test, batch_size=batch_size),
    )


# %%


@dataclass(kw_only=True)
class TrainingRun:
    """Metrics for one training run."""

    train_metrics: list[tuple[float, float]]
    test_metrics: list[tuple[float, float]]
    mean_epoch_time: float


@dataclass(kw_only=True)
class BatchNormRun(TrainingRun):
    """BatchNorm run with its trained model and validation score."""

    model: nn.Sequential
    validation_accuracy: float


def run_training_epochs(
    *,
    training: TrainSet,
    train_loader: DataLoader[tuple[torch.Tensor, int]],
    train_eval_loader: DataLoader[tuple[torch.Tensor, int]],
    test_loader: DataLoader[tuple[torch.Tensor, int]],
    epochs: int,
    batch_size: int,
    batch_norm: BatchNormMode,
    bar: "tqdm[Never]",
) -> TrainingRun:
    train_metrics = []
    test_metrics = []

    for _ in range(epochs):
        train_one_epoch(
            training=training,
            loader=train_loader,
            batch_size=batch_size,
            batch_norm=batch_norm,
            verbose=False,
        )
        train_metrics.append(evaluate(training, train_eval_loader))
        test_metrics.append(evaluate(training, test_loader))
        bar.update()

    durations = train_one_epoch.timed(batch_size=batch_size, batch_norm=batch_norm)[-epochs:]
    return TrainingRun(
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        mean_epoch_time=fmean(durations),
    )


def run_batch_norm_experiment(
    *,
    training: TrainSet,
    train_loader: DataLoader[tuple[torch.Tensor, int]],
    eval_loaders: EvalLoaders,
    epochs: int,
    batch_size: int,
    batch_norm: BatchNormMode,
    bar: "tqdm[Never]",
) -> BatchNormRun:
    run = run_training_epochs(
        training=training,
        train_loader=train_loader,
        train_eval_loader=eval_loaders.train,
        test_loader=eval_loaders.test,
        epochs=epochs,
        batch_size=batch_size,
        batch_norm=batch_norm,
        bar=bar,
    )
    _, validation_accuracy = evaluate(training, eval_loaders.validation)
    return BatchNormRun(
        model=training.model,
        train_metrics=run.train_metrics,
        test_metrics=run.test_metrics,
        validation_accuracy=validation_accuracy,
        mean_epoch_time=run.mean_epoch_time,
    )


def log_run_metrics(run: TrainingRun) -> None:
    train_loss, train_accuracy = run.train_metrics[-1]
    test_loss, test_accuracy = run.test_metrics[-1]
    logger.info(f"Mean epoch: {run.mean_epoch_time:.3f} s")
    logger.info(f"Train: loss={train_loss:.4f}, accuracy={train_accuracy:.2%}")
    logger.info(f"Test: loss={test_loss:.4f}, accuracy={test_accuracy:.2%}")


# %%
def run_batch_norm_experiments(
    *,
    config: ModelConfig,
    fit_subset: Dataset[tuple[torch.Tensor, int]],
    eval_loaders: EvalLoaders,
    batch_sizes: Sequence[int],
    modes: list[BatchNormMode],
    epochs: int,
) -> dict[tuple[int, BatchNormMode], BatchNormRun]:
    runs: dict[tuple[int, BatchNormMode], BatchNormRun] = {}

    with tqdm(total=len(batch_sizes) * len(modes) * epochs, bar_format="{bar} {n_fmt}/{total_fmt}") as bar:
        for batch_size in batch_sizes:
            for mode in modes:
                train_loader = DataLoader(fit_subset, batch_size=batch_size, shuffle=True)
                training = make_train_set(config, batch_norm=mode)
                run = run_batch_norm_experiment(
                    training=training,
                    train_loader=train_loader,
                    eval_loaders=eval_loaders,
                    epochs=epochs,
                    batch_size=batch_size,
                    batch_norm=mode,
                    bar=bar,
                )
                runs[batch_size, mode] = run

    for (batch_size, mode), run in runs.items():
        logger.info(f"--- Batch size {batch_size}, {batch_norm_label(mode)} ---")
        log_run_metrics(run)
        logger.info(f"Validation accuracy: {run.validation_accuracy:.2%}")
    return runs


# %%
epochs = 10
batch_sizes = (8, 32, 64)
batch_norm_modes: list[BatchNormMode] = [False, True, "AfterActivation"]
model_config = ModelConfig(in_features=img_size * img_size, inter_features=64, out_features=10, device=device)

eval_loaders = make_eval_loaders(train=train_subset, test=test_subset)

batch_norm_runs = run_batch_norm_experiments(
    config=model_config,
    fit_subset=eval_loaders.train.dataset,
    eval_loaders=eval_loaders,
    batch_sizes=batch_sizes,
    modes=batch_norm_modes,
    epochs=epochs,
)


# %%
def plot_run_metrics[Mode](
    runs: Mapping[tuple[int, Mode], TrainingRun],
    *,
    sizes: Sequence[int],
    size_label: str,
    modes: Sequence[Mode],
    mode_label: Callable[[Mode], str],
) -> None:
    fig, axes = plt.subplots(2, len(sizes), figsize=(5 * len(sizes), 7), sharex=True, sharey="row", squeeze=False)
    for column, size in enumerate(sizes):
        loss_ax, accuracy_ax = axes[:, column]
        loss_ax.set_title(f"{size_label} {size}")
        for mode in modes:
            name = mode_label(mode)
            run = runs[size, mode]
            train_series = zip(*run.train_metrics, strict=True)
            test_series = zip(*run.test_metrics, strict=True)
            for ax, train_values, test_values in zip((loss_ax, accuracy_ax), train_series, test_series, strict=True):
                (line,) = ax.plot(range(1, len(train_values) + 1), train_values, "--", label=f"{name} (train)")
                ax.plot(range(1, len(test_values) + 1), test_values, color=line.get_color(), label=f"{name} (test)")
        loss_ax.set_ylabel("Loss")
        accuracy_ax.set_ylabel("Accuracy")
        for ax in (loss_ax, accuracy_ax):
            ax.set_xlabel("Epoch")
            ax.grid()
            ax.legend()
    fig.tight_layout()
    plt.show(block=False)


# %%


@torch.no_grad()
def collect_activations(
    model: nn.Sequential, *, loader: DataLoader[tuple[torch.Tensor, int]], device: torch.device
) -> list[torch.Tensor]:
    model.eval()
    activations: list[list[torch.Tensor]] = [[] for _ in model]
    for inputs, _ in loader:
        values = inputs.to(device)
        for layer, samples in zip(model, activations, strict=True):
            values = layer(values)
            samples.append(values.flatten().cpu())
    return [torch.cat(samples) for samples in activations]


def plot_activation_kde(
    runs: Mapping[tuple[int, BatchNormMode], BatchNormRun],
    *,
    batch_size: int,
    modes: list[BatchNormMode],
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
) -> None:
    fig, axes = plt.subplots(1, len(modes), figsize=(15, 5), squeeze=False)
    fig.suptitle(f"Activation distributions, batch size {batch_size}")
    for ax, mode in zip(axes[0], modes, strict=True):
        model = runs[batch_size, mode].model
        activations = collect_activations(model, loader=loader, device=device)
        for i, (layer, values) in enumerate(zip(model, activations, strict=True), start=1):
            sns.kdeplot(x=values.numpy(), ax=ax, label=f"{i}: {type(layer).__name__}")
        ax.set_title(batch_norm_label(mode))
        ax.set_xlabel("Activation")
        ax.set_xlim(-10, 10)
        ax.grid()
        ax.legend()
    fig.tight_layout()
    plt.show(block=False)


# %%

plot_run_metrics(
    batch_norm_runs, sizes=batch_sizes, size_label="Batch size", modes=batch_norm_modes, mode_label=batch_norm_label
)

# %%
validation_by_batch_size = {
    size: fmean(batch_norm_runs[size, mode].validation_accuracy for mode in batch_norm_modes) for size in batch_sizes
}
best_batch_size = max(validation_by_batch_size, key=validation_by_batch_size.__getitem__)
logger.info(f"Selected batch size: {best_batch_size} (mean validation accuracy)")

plot_activation_kde(
    batch_norm_runs, batch_size=best_batch_size, modes=batch_norm_modes, loader=eval_loaders.test, device=device
)


# %%
def run_regularization_experiments(
    *,
    config: ModelConfig,
    fit_subset: Dataset[tuple[torch.Tensor, int]],
    test_loader: DataLoader[tuple[torch.Tensor, int]],
    train_sizes: Sequence[int],
    modes: Mapping[str, tuple[float, float]],
    epochs: int,
    batch_size: int,
) -> dict[tuple[int, str], TrainingRun]:
    indices = np.random.default_rng(0).permutation(len(cast("Sized", fit_subset))).tolist()
    runs: dict[tuple[int, str], TrainingRun] = {}
    with tqdm(total=len(train_sizes) * len(modes) * epochs, bar_format="{bar} {n_fmt}/{total_fmt}") as bar:
        for size in train_sizes:
            subset = Subset(fit_subset, indices[:size])
            train_eval_loader = DataLoader(subset, batch_size=test_loader.batch_size)
            for name, (dropout, weight_decay) in modes.items():
                training = make_train_set(config, dropout=dropout, weight_decay=weight_decay)
                train_loader = DataLoader(subset, batch_size=batch_size, shuffle=True)
                runs[size, name] = run_training_epochs(
                    training=training,
                    train_loader=train_loader,
                    train_eval_loader=train_eval_loader,
                    test_loader=test_loader,
                    epochs=epochs,
                    batch_size=batch_size,
                    batch_norm=False,
                    bar=bar,
                )

    for (size, name), run in runs.items():
        logger.info(f"--- {size} training examples, {name} ---")
        log_run_metrics(run)
        train_accuracy = run.train_metrics[-1][1]
        test_accuracy = run.test_metrics[-1][1]
        logger.info(f"Train-test accuracy gap: {(train_accuracy - test_accuracy) * 100:.2f} pp")
    return runs


# %%
regularization_train_sizes = (300, 600, 1200)
regularization_modes = {
    "No regularization": (0.0, 0.0),
    "L2 only": (0.0, 0.001),
    "Dropout only": (0.5, 0.0),
    "Dropout and L2": (0.5, 0.001),
}
regularization_runs = run_regularization_experiments(
    config=model_config,
    fit_subset=eval_loaders.train.dataset,
    test_loader=eval_loaders.test,
    train_sizes=regularization_train_sizes,
    modes=regularization_modes,
    epochs=30,
    batch_size=best_batch_size,
)


# %%
plot_run_metrics(
    regularization_runs,
    sizes=regularization_train_sizes,
    size_label="Training examples:",
    modes=list(regularization_modes),
    mode_label=str,
)


# %%
class MyAdam(Optimizer):
    """Класс, реализующий алгоритм Adam (Adaptive Moment Estimation)."""

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0,
    ) -> None:
        """Инициализирует оптимизатор."""
        if lr <= 0:
            msg = f"Learning rate должен быть положительным: {lr}"
            raise ValueError(msg)
        if not 0 <= betas[0] < 1:
            msg = f"beta должен быть между 0 и 1: {betas[0]}"
            raise ValueError(msg)
        if not 0 <= betas[1] < 1:
            msg = f"mu должен быть между 0 и 1: {betas[1]}"
            raise ValueError(msg)
        if eps <= 0:
            msg = f"eps должен быть положительным: {eps}"
            raise ValueError(msg)

        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @override
    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Выполняет один шаг оптимизации."""
        loss = None

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    state["step"] = 1

                grad = p.grad

                grad = grad + weight_decay * p
                state["m"] = beta1 * state["m"] + (1 - beta1) * grad
                state["v"] = beta2 * state["v"] + (1 - beta2) * torch.square(grad)
                m = state["m"] / (1 - beta1 ** state["step"])
                v = state["v"] / (1 - beta2 ** state["step"])
                state["step"] += 1

                p.sub_(lr * m / (torch.sqrt(v) + eps))

        return loss


# %%
class MyNAdam(Optimizer):
    """Класс, реализующий алгоритм NAdam."""

    def __init__(
        self,
        *,
        params: Iterable[torch.Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0,
        momentum_decay: float = 0.004,
    ) -> None:
        """Инициализирует оптимизатор."""
        if lr <= 0:
            msg = f"Learning rate должен быть положительным: {lr}"
            raise ValueError(msg)
        if not 0 <= betas[0] < 1:
            msg = f"beta должен быть между 0 и 1: {betas[0]}"
            raise ValueError(msg)
        if not 0 <= betas[1] < 1:
            msg = f"mu должен быть между 0 и 1: {betas[1]}"
            raise ValueError(msg)
        if eps <= 0:
            msg = f"eps должен быть положительным: {eps}"
            raise ValueError(msg)
        if momentum_decay < 0:
            msg = f"momentum_decay должен быть неотрицательным: {momentum_decay}"
            raise ValueError(msg)

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "momentum_decay": momentum_decay,
        }
        super().__init__(params, defaults)

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @override
    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Выполняет один шаг оптимизации."""
        loss = None

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            momentum_decay = group["momentum_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    state["mu_product"] = 1.0
                    state["step"] = 1

                grad = p.grad

                grad = grad + weight_decay * p
                state["m"] = beta1 * state["m"] + (1 - beta1) * grad
                state["v"] = beta2 * state["v"] + (1 - beta2) * torch.square(grad)
                mu = beta1 * (1 - 0.5 * 0.96 ** (state["step"] * momentum_decay))
                mu_next = beta1 * (1 - 0.5 * 0.96 ** ((state["step"] + 1) * momentum_decay))
                state["mu_product"] = state["mu_product"] * mu
                mu_product_next = state["mu_product"] * mu_next

                m = mu_next * state["m"] / (1 - mu_product_next) + (1 - mu) * grad / (1 - state["mu_product"])
                v = state["v"] / (1 - beta2 ** state["step"])
                state["step"] += 1

                p.sub_(lr * m / (torch.sqrt(v) + eps))

        return loss


# %%
@dataclass(kw_only=True)
class OptimizationRun:
    """Trajectory for one optimizer configuration."""

    optimizer_name: str
    trajectory: list[tuple[float, float]]


@dataclass(kw_only=True)
class OptimizationGroup:
    """Runs and contour grid for one base start and learning rate."""

    base_start: tuple[float, float]
    lr: float
    runs: list[OptimizationRun]
    grid_x: torch.Tensor
    grid_y: torch.Tensor
    grid_values: torch.Tensor


def make_experiment(
    objective: Callable[[torch.Tensor], torch.Tensor],
    params: torch.Tensor,
    optimizer: Optimizer,
    steps: int,
) -> list[tuple[float, float]]:
    """Записывает траекторию оптимизации, включая начальную точку."""
    x, y = params.detach().unbind()
    trajectory = [(float(x), float(y))]
    for _ in range(steps):
        optimizer.zero_grad()
        objective(params).backward()
        optimizer.step()
        x, y = params.detach().unbind()
        trajectory.append((float(x), float(y)))
    return trajectory


# %%
def f1(params: torch.Tensor) -> torch.Tensor:
    x, y = params.unbind()
    return x.square() + y.square() + 10 * torch.sin(5 * x) + 10 * torch.cos(5 * y)


def f2(params: torch.Tensor) -> torch.Tensor:
    x, y = params.unbind()
    return (1 - x).square() + 100 * (y - x.square()).square()


def f3(params: torch.Tensor) -> torch.Tensor:
    x, y = params.unbind()
    return (x.square() + y - 11).square() + (x + y.square() - 7).square()


def padded_limits(values: Sequence[float]) -> tuple[float, float]:
    low, high = min(values), max(values)
    padding = 0.1 * (high - low) if high > low else 0.05
    return low - padding, high + padding


# %%
objectives = (f1, f2, f3)
optimizer_types = (MyAdam, torch.optim.Adam, MyNAdam, torch.optim.NAdam)
f1_start_offsets = ((-0.05, -0.05), (-0.05, 0.05), (0.05, -0.05), (0.05, 0.05))
vertical_start_offsets = ((0.0, -0.24), (0.0, -0.08), (0.0, 0.08), (0.0, 0.24))
starting_points = ((-1.2, 1.0), (3.0, -2.0))
f1_starting_points = ((-1.02, 0.65), (-0.72, 0.65))
learning_rates = (0.01, 0.05)
optimization_steps = 1000

optimization_groups: dict[str, list[OptimizationGroup]] = {}

for objective in objectives:
    groups: list[OptimizationGroup] = []
    base_starts = f1_starting_points if objective is f1 else starting_points
    start_offsets = f1_start_offsets if objective is f1 else vertical_start_offsets

    for base_start, lr in zip(base_starts, learning_rates, strict=True):
        runs: list[OptimizationRun] = []
        for optimizer_type, offset in zip(optimizer_types, start_offsets, strict=True):
            start = (base_start[0] + offset[0], base_start[1] + offset[1])
            params = torch.tensor(start, requires_grad=True)
            optimizer = optimizer_type(params=[params], lr=lr)
            trajectory = make_experiment(objective, params, optimizer, optimization_steps)
            runs.append(OptimizationRun(optimizer_name=optimizer_type.__name__, trajectory=trajectory))

        xs, ys = zip(*(point for run in runs for point in run.trajectory), strict=True)
        grid_x = torch.linspace(*padded_limits(xs), 300, dtype=torch.float64)
        grid_y = torch.linspace(*padded_limits(ys), 300, dtype=torch.float64)
        grid_params = torch.stack(torch.meshgrid(grid_x, grid_y, indexing="xy"))
        groups.append(
            OptimizationGroup(
                base_start=base_start,
                lr=lr,
                runs=runs,
                grid_x=grid_x,
                grid_y=grid_y,
                grid_values=objective(grid_params),
            )
        )

    optimization_groups[objective.__name__] = groups


# %%
def plot_optimization_runs(groups: Sequence[OptimizationGroup], graph_title: str) -> None:
    """Рисует траектории каждой группы на отдельном графике."""
    fig, axes = plt.subplots(1, len(groups), figsize=(14, 6), squeeze=False)
    fig.suptitle(graph_title)
    quantile_level = np.linspace((1e-4) ** (1.0 / 3), 0.95 ** (1.0 / 3), 20) ** 3

    for ax, group in zip(axes[0], groups, strict=True):
        xs, ys = group.grid_x.numpy(), group.grid_y.numpy()
        values = group.grid_values.numpy()
        contour = np.unique(np.quantile(values, quantile_level))
        ax.contour(xs, ys, values, contour, colors="0.75", linewidths=1, zorder=1)

        for index, run in enumerate(group.runs):
            xdata, ydata = np.asarray(run.trajectory).T
            color = f"C{index}"
            label = f"{run.optimizer_name}, ({xdata[0]:.2f}, {ydata[0]:.2f})"
            ax.plot(xdata, ydata, color=color, linestyle="-", linewidth=0.8, alpha=0.2, zorder=1.5)
            ax.plot(
                xdata,
                ydata,
                "o",
                linestyle="none",
                color=color,
                markersize=3.5,
                markeredgewidth=0,
                alpha=0.8,
                label=label,
                zorder=2,
            )
            ax.plot(xdata[0], ydata[0], "o", color=color, markersize=10, zorder=3)
            ax.plot(xdata[-1], ydata[-1], "x", color=color, markersize=12, zorder=3)

        start_x, start_y = group.base_start
        ax.set_title(f"Start ({start_x:g}, {start_y:g}) | lr={group.lr:g}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(loc="upper right")
        ax.set_xlim(xs[0], xs[-1])
        ax.set_ylim(ys[0], ys[-1])

    fig.tight_layout()


# %%
objective_formulas = {
    "f1": r"$f_1(x,y) = x^2 + y^2 + 10\sin(5x) + 10\cos(5y)$",
    "f2": r"$f_2(x,y) = (1-x)^2 + 100(y-x^2)^2$",
    "f3": r"$f_3(x,y) = (x^2+y-11)^2 + (x+y^2-7)^2$",
}

for objective_name, groups in optimization_groups.items():
    plot_optimization_runs(groups, f"{objective_formulas[objective_name]} | {optimization_steps} steps")
plt.show(block=False)
