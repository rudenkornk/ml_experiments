# %%
# ruff: noqa: D100 D103 RUF002 RUF003 PLR0913 PLR0917

import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache, partial, wraps
from time import perf_counter
from typing import cast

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

linear_size = 28

train_images, train_labels, test_images, test_labels = load_mnist(train_size=60_000, target_size=linear_size)

train_images = train_images.to(device)
train_labels = train_labels.to(device)
test_images = test_images.to(device)
test_labels = test_labels.to(device)

logger.info(f"Train: {type(train_images)}, {train_images.shape}, {type(train_labels)}, {train_labels.shape}")
logger.info(f"Test:  {type(test_images)}, {test_images.shape}, {type(test_labels)}, {test_labels.shape}")

# %%

inter_features = 64
out_features = 10
model = nn.Sequential(
    nn.Linear(in_features=linear_size * linear_size, out_features=inter_features),
    nn.ReLU(),
    nn.Linear(in_features=inter_features, out_features=out_features),
)

# %%

Loss = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
Progress = Callable[[nn.Sequential, Loss, torch.Tensor, torch.Tensor, torch.Tensor, int], None]


@timed
def teach(
    *,
    model: nn.Sequential,
    loss: Loss,
    optimizer: torch.optim.Optimizer,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    progress: Progress,
    iterations: int = 10_000,
    eps: float | None = 1e-3,
) -> None:
    if iterations <= 0:
        msg = "iterations must be positive"
        raise ValueError(msg)

    for i in range(iterations):
        y_pred = model(x_train)
        loss_res = loss(y_pred, y_train)
        loss_res.backward()

        progress(model, loss, x_train, y_train, y_pred, i)

        optimizer.step()
        optimizer.zero_grad()

        if (eps is not None and loss_res.item() < eps) or i == iterations - 1:
            progress(model, loss, x_train, y_train, y_pred, i)
            break


# %%
@dataclass
class History:
    """Recorded training metrics and layer weights."""

    iterations: list[int] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)
    train_accuracy: list[float] = field(default_factory=list)
    test_accuracy: list[float] = field(default_factory=list)
    weights: dict[int, list[NDArray[np.float32]]] = field(default_factory=dict)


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
    x_train: torch.Tensor,  # noqa: ARG001
    y_train: torch.Tensor,
    y_pred: torch.Tensor,
    iteration: int,
    *,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    history: History,
    verbose: bool = True,
) -> None:
    if iteration % 10 != 0:
        return

    if verbose and iteration % 500 == 0:
        logger.info(f"Iteration {iteration}: loss={loss(y_pred, y_train).item():.4f}")

    test_logits = model(x_test)

    train_accuracy = (y_pred.argmax(dim=1) == y_train).float().mean().item()
    test_accuracy = (test_logits.argmax(dim=1) == y_test).float().mean().item()

    history.iterations.append(iteration)
    history.loss.append(loss(y_pred, y_train).item())
    history.train_accuracy.append(train_accuracy)
    history.test_accuracy.append(test_accuracy)

    for i, layer in enumerate(model):
        if isinstance(layer, nn.Linear):
            history.weights.setdefault(i, []).append(layer.weight.detach().to("cpu", copy=True).numpy())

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
    reset_progress_plot()

    logger.info(f"Final train accuracy: {history.train_accuracy[-1]:.3f}")
    logger.info(f"Final test accuracy: {history.test_accuracy[-1]:.3f}")

    return history


# %%
model = nn.Sequential(
    nn.Linear(in_features=linear_size * linear_size, out_features=inter_features),
    nn.ReLU(),
    nn.Linear(in_features=inter_features, out_features=out_features),
)
optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
loss = nn.CrossEntropyLoss()

history = full_process(
    model=model,
    loss=loss,
    optimizer=optimizer,
    x_train=train_images,
    y_train=train_labels,
    x_test=test_images,
    y_test=test_labels,
)


# %%
def plot_layer_weight_history(history: History, layer: int, count: int = 10) -> None:
    iterations = history.iterations
    indices = np.linspace(0, len(iterations) - 1, min(count, len(iterations)), dtype=int)
    key = f"weights_layer_{layer}"
    weights = np.asarray([history.weights[layer][i] for i in indices])
    vmax = float(np.abs(weights).max()) or 1.0

    fig, axes = plt.subplots(1, len(indices), figsize=(12, 10), squeeze=False)
    fig.suptitle(key)

    for ax, i, matrix in zip(axes[0], indices, weights, strict=True):
        ax.imshow(matrix.T, cmap="bwr", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_title(str(iterations[i]))
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    plt.show(block=False)


def plot_weight_history(history: History, count: int = 10) -> None:
    for layer in history.weights:
        plot_layer_weight_history(history, layer, count)


# %%
plot_weight_history(history)


# %%
def plot_first_layer_weights(history: History, image_size: int) -> None:
    weights = np.asarray(history.weights[0][-1])
    images = weights.reshape(-1, image_size, image_size)
    vmax = float(np.abs(weights).max()) or 1.0
    grid_size = int(np.ceil(np.sqrt(len(images))))

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10), squeeze=False)

    for i, ax in enumerate(axes.flat):
        if i >= len(images):
            ax.set_visible(False)
            continue
        ax.imshow(images[i], cmap="bwr", vmin=-vmax, vmax=vmax)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.subplots_adjust(
        left=0.01,
        right=0.99,
        bottom=0.01,
        top=0.99,
        wspace=0.02,
        hspace=0.02,
    )
    plt.show(block=False)


# %%
plot_first_layer_weights(history, linear_size)

# %%
# Честно говоря сложно дать определенную интерпретацию.
# Можно увидеть что края всех нейронов первого слоя существенно светлее, чем места ближе к центру.
# Это ясно, т.к. цифры в основном распологаются посередине.
# Почти все нейроны имеют четко выраженные паттерны с положительными и отрицательными узорами.
# Они вероятно отвечают за распознавание краев и частей цифр,
# но понять, к примеру, где выделяются края восьмерки затруднительно.

# %%

inter_features_2 = 256
model_2 = nn.Sequential(
    nn.Linear(in_features=linear_size * linear_size, out_features=inter_features_2),
    nn.ReLU(),
    nn.Linear(in_features=inter_features_2, out_features=out_features),
)
optimizer_2 = torch.optim.SGD(model_2.parameters(), lr=0.2)
loss_2 = nn.CrossEntropyLoss()

history_2 = full_process(
    model=model_2,
    loss=loss_2,
    optimizer=optimizer_2,
    x_train=train_images,
    y_train=train_labels,
    x_test=test_images,
    y_test=test_labels,
)


# %%
inter_features_3 = 256
model_3 = nn.Sequential(
    nn.Linear(in_features=linear_size * linear_size, out_features=inter_features_3),
    nn.ReLU(),
    nn.Linear(in_features=inter_features_3, out_features=inter_features_3),
    nn.ReLU(),
    nn.Linear(in_features=inter_features_3, out_features=out_features),
)
optimizer_3 = torch.optim.SGD(model_3.parameters(), lr=0.2)
loss_3 = nn.CrossEntropyLoss()

history_3 = full_process(
    model=model_3,
    loss=loss_3,
    optimizer=optimizer_3,
    x_train=train_images,
    y_train=train_labels,
    x_test=test_images,
    y_test=test_labels,
)


# %%
# Нейросеть с бОльшим числом нейронов (256 вместо 64) обучалась вдвое дольше
# и немного улучшила качество (на 0.5%).
# Нейросеть с тремя слоями и большим числом нейронов обучалсь уже втрое дольше и качество не улучшила вообще.
# Зато на трейне показала переобучение и точную 1.0 в скоре.


# %%
# 1. Простая нейросеть с одним скрытым слоем уже способна достичь высокой точности для простого распознавания цифр.
# 2. В процессе обучения нейросеть сама выделяет значимые признаки изображений.
#    В частности, нейроны первого слоя уделяют больше внимания центральной части изображения.
# 3. Увеличение числа нейронов немного повысило точность, но значительно увеличило время обучения.
# 4. Добавление дополнительного слоя не улучшило качество на тестовой выборке,
#    несмотря на достижение 100% точности на обучающей.
#    Усложнение архитектуры не гарантирует улучшения обобщающей способности модели и может приводить к переобучению.
# 5. Мне надоело страдать в Jupyter и я начал писать все в нормальном редакторе,
#    а потом переносить в этот дефективный формат.
#    Надо было с самого начала так делать 🤦‍♀️.
