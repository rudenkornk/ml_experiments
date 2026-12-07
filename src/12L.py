# %%
# ruff: noqa: D100 D103 RUF002 RUF003 PLR0913

import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache, partial, wraps
from time import perf_counter
from typing import Protocol, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import clear_output, display
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from numpy.typing import NDArray
from torch import nn
from torchvision import transforms
from torchvision.datasets import MNIST

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)

plt.ion()

if False:
    plt.style.use("dark_background")


# %%
def timed[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    signature = inspect.signature(func)
    has_verbose = "verbose" in signature.parameters

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if has_verbose:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            verbose = bound.arguments["verbose"]
        else:
            verbose = kwargs.pop("verbose", True)

        start = perf_counter()

        try:
            return func(*args, **kwargs)
        finally:
            if verbose:
                logger = logging.getLogger(func.__module__)
                name = getattr(func, "__name__", type(func).__name__)
                logger.info(f"{name}: {perf_counter() - start:.0f} s")

    return wrapper


# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)
logger.info(f"Using device: {device}")


# %%
def load_mnist(
    train_size: int = 10_000, target_size: int = 14
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Загружает и подготавливает данные MNIST для обучения и тестирования.

    Параметры:
    train_size (int): Количество обучаемых данных. По умолчанию 6000.
    target_size (int): Размер, до которого уменьшаются изображения. По умолчанию 14.

    Возвращает:
    train_images (torch.Tensor): Тензор с изображениями для обучения.
    train_labels (torch.Tensor): Тензор с метками для обучения.
    test_images (torch.Tensor): Тензор с изображениями для тестирования.
    test_labels (torch.Tensor): Тензор с метками для тестирования.

    Данные загружаются из набора MNIST, нормализуются, уменьшаются в
    размере и преобразуются в векторы. Для обучения используется только
    часть (train_fraction) от исходного набора данных.
    """
    PIXEL_MAX_VALUE = 255.0  # Для нормализации значений пикселей  # noqa: N806

    # Создаем преобразование для данных: конвертируем изображения в тензоры PyTorch
    transform = transforms.Compose(
        [
            # Преобразует изображение в тензор и нормализует значения в диапазоне [0, 1]
            transforms.ToTensor(),
        ]
    )

    # Загружаем обучающий и тестовый наборы данных MNIST
    train_dataset = MNIST(root="../data", train=True, transform=transform, download=True)
    test_dataset = MNIST(root="../data", train=False, transform=transform, download=True)

    # Выбираем часть обучающего набора данных
    train_indices = np.random.choice(len(train_dataset), train_size, replace=False)  # noqa: NPY002

    # Преобразуем изображения в тензоры и нормализуем их, деля на PIXEL_MAX_VALUE
    train_images = train_dataset.data[train_indices].unsqueeze(1).float() / PIXEL_MAX_VALUE
    test_images = test_dataset.data.unsqueeze(1).float() / PIXEL_MAX_VALUE

    # Уменьшаем размер изображений до target_size x target_size с использованием билинейной интерполяции
    train_images = torch.nn.functional.interpolate(
        train_images, size=(target_size, target_size), mode="bilinear", align_corners=False
    )
    test_images = torch.nn.functional.interpolate(
        test_images, size=(target_size, target_size), mode="bilinear", align_corners=False
    )

    # Преобразуем изображения в векторы (разворачиваем в одномерные массивы)
    train_images = train_images.view(train_size, -1)
    test_images = test_images.view(len(test_dataset), -1)

    # Получаем метки для выбранных обучающих и всех тестовых данных
    train_labels = cast("torch.Tensor", train_dataset.targets[train_indices])
    test_labels = cast("torch.Tensor", test_dataset.targets)

    return train_images, train_labels, test_images, test_labels


# %%

linear_size = 14

train_images, train_labels, test_images, test_labels = load_mnist(train_size=60_000, target_size=linear_size)

train_mask = (train_labels == 0) | (train_labels == 1)
test_mask = (test_labels == 0) | (test_labels == 1)

train_images, train_labels = train_images[train_mask], train_labels[train_mask]
test_images, test_labels = test_images[test_mask], test_labels[test_mask]

train_images = train_images.to(device)
train_labels = train_labels.float().unsqueeze(-1).to(device)
test_images = test_images.to(device)
test_labels = test_labels.float().unsqueeze(-1).to(device)

logger.info(f"Train: {type(train_images)}, {train_images.shape}, {type(train_labels)}, {train_labels.shape}")
logger.info(f"Test:  {type(test_images)}, {test_images.shape}, {type(test_labels)}, {test_labels.shape}")

# %%
Loss = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class Progress(Protocol):
    """Callback for reporting training progress."""

    def __call__(
        self,
        model: nn.Sequential,
        loss: Loss,
        x_train: torch.Tensor,
        y_train: torch.Tensor,
        iteration: int,
        /,
        *,
        force: bool = False,
    ) -> None:
        """Report an iteration, optionally bypassing the reporting interval."""
        ...


@timed
def teach(
    *,
    model: nn.Sequential,
    loss: Loss,
    optimizer: torch.optim.Optimizer,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    progress: Progress,
    batch_size: int = 32,
    iterations: int = 10_000,
    eps: float | None = 1e-3,
) -> None:
    if iterations <= 0:
        msg = "iterations must be positive"
        raise ValueError(msg)

    rng = np.random.default_rng()
    for i in range(iterations):
        idx = rng.choice(len(x_train), batch_size)
        x_batch = x_train[idx]

        y_pred = model(x_batch)
        y_batch = y_train[idx]
        loss_res = loss(y_pred, y_batch)
        loss_res.backward()

        finished = (eps is not None and loss_res.item() < eps) or i == iterations - 1
        optimizer.step()
        progress(model, loss, x_train, y_train, i, force=finished)
        optimizer.zero_grad()

        if finished:
            break


# %%
@dataclass
class History:
    """Recorded training metrics and gradient statistics."""

    iterations: list[int] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)
    train_accuracy: list[float] = field(default_factory=list)
    test_accuracy: list[float] = field(default_factory=list)
    gradient_means: list[NDArray[np.float32]] = field(default_factory=list)
    gradient_maxima: list[NDArray[np.float32]] = field(default_factory=list)


def get_gradient_stats(model: nn.Sequential) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    means = []
    maxima = []
    for layer in model:
        if isinstance(layer, nn.Linear):
            grad = layer.weight.grad
            if grad is None:
                msg = "Gradient statistics require a completed backward pass"
                raise RuntimeError(msg)
            absolute = grad.detach().abs()
            means.append(absolute.mean())
            maxima.append(absolute.max())
    return torch.stack(means).cpu().numpy(), torch.stack(maxima).cpu().numpy()


@cache
def get_progress_plot() -> tuple[Figure, Axes, Line2D, Line2D]:
    fig, ax = plt.subplots(figsize=(10, 5))
    (train_line,) = ax.plot([], [], label="Train")
    (test_line,) = ax.plot([], [], label="Test")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid()
    plt.show(block=False)
    return fig, ax, train_line, test_line


@torch.no_grad()
def progress(
    model: nn.Sequential,
    loss: Loss,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    iteration: int,
    *,
    force: bool = False,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    history: History,
    verbose: bool = True,
) -> None:
    if not force and iteration % 10 != 0:
        return

    train_logits = model(x_train)
    test_logits = model(x_test)
    train_loss = loss(train_logits, y_train).item()

    if verbose and (iteration % 500 == 0 or force):
        logger.info(f"Iteration {iteration}: loss={train_loss:.4f}")

    train_accuracy = ((train_logits > 0) == y_train).float().mean().item()
    test_accuracy = ((test_logits > 0) == y_test).float().mean().item()

    history.iterations.append(iteration)
    history.loss.append(train_loss)
    history.train_accuracy.append(train_accuracy)
    history.test_accuracy.append(test_accuracy)

    means, maxima = get_gradient_stats(model)
    history.gradient_means.append(means)
    history.gradient_maxima.append(maxima)

    fig, ax, train_line, test_line = get_progress_plot()
    train_line.set_data(history.iterations, history.train_accuracy)
    test_line.set_data(history.iterations, history.test_accuracy)
    ax.relim()
    ax.autoscale_view()
    if mpl.get_backend().lower().endswith("inline"):
        clear_output(wait=True)
        display(fig)
    else:
        fig.canvas.draw_idle()
        fig.canvas.flush_events()


def reset_progress_plot() -> None:
    plt.close("all")
    get_progress_plot.cache_clear()


# %%
def full_process(
    *,
    model: nn.Sequential,
    loss: Loss,
    optimizer: torch.optim.Optimizer,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    iterations: int = 10_000,
    eps: float | None = 1e-3,
) -> History:
    reset_progress_plot()
    history = History()
    progress_fn = partial(
        progress,
        x_test=x_test,
        y_test=y_test,
        history=history,
    )

    teach(
        model=model,
        loss=loss,
        optimizer=optimizer,
        x_train=x_train,
        y_train=y_train,
        progress=progress_fn,
        iterations=iterations,
        eps=eps,
    )

    logger.info(f"Final train accuracy: {history.train_accuracy[-1]:.3f}")
    logger.info(f"Final test accuracy: {history.test_accuracy[-1]:.3f}")

    return history


# %%

inter_features = 32
out_features = 1
model = nn.Sequential(
    nn.Linear(in_features=linear_size * linear_size, out_features=inter_features),
    nn.Tanh(),
    *[layer for _ in range(98) for layer in (nn.Linear(inter_features, inter_features), nn.Tanh())],
    nn.Linear(in_features=inter_features, out_features=out_features),
)
optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
loss = nn.BCEWithLogitsLoss()


# %%
history = full_process(
    model=model,
    loss=loss,
    optimizer=optimizer,
    x_train=train_images,
    y_train=train_labels,
    x_test=test_images,
    y_test=test_labels,
    iterations=2000,
)


# %%
def plot_gradient_history(history: History, count: int = 6) -> None:
    indices = np.linspace(0, len(history.iterations) - 1, min(count, len(history.iterations)), dtype=int)
    fig, (mean_ax, max_ax) = plt.subplots(1, 2, figsize=(14, 5))

    for ax, values, title in (
        (mean_ax, history.gradient_means, "Mean absolute gradient"),
        (max_ax, history.gradient_maxima, "Maximum absolute gradient"),
    ):
        for i in indices:
            layers = np.arange(1, len(values[i]) + 1)
            ax.semilogy(layers, values[i], label=f"Iteration {history.iterations[i]}")
        ax.set_title(title)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Absolute gradient")
        ax.legend()
        ax.grid()

    fig.tight_layout()
    plt.show(block=False)


# %%
plot_gradient_history(history)

# %%

model_2 = nn.Sequential(
    nn.Linear(in_features=linear_size * linear_size, out_features=inter_features),
    nn.Tanh(),
    nn.Linear(in_features=inter_features, out_features=out_features),
)
optimizer_2 = torch.optim.SGD(model_2.parameters(), lr=0.2)
loss_2 = nn.BCEWithLogitsLoss()


# %%
history_2 = full_process(
    model=model_2,
    loss=loss_2,
    optimizer=optimizer_2,
    x_train=train_images,
    y_train=train_labels,
    x_test=test_images,
    y_test=test_labels,
    iterations=500,
    eps=None,
)

# %%
plot_gradient_history(history_2)
