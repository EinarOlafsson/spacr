"""PyTorch dataset generation, classification, inference, and attribution."""

import contextlib
import os, torch, time, datetime, logging

from . import _gc as gc
torch.backends.cudnn.benchmark = True
import numpy as np
import pandas as pd
from torch.optim import Adagrad, AdamW
import torch.nn.functional as F
import matplotlib.pyplot as plt
from .figure_sink import _show_if_interactive
from PIL import Image
from IPython.display import display
from multiprocessing import cpu_count
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR

from sklearn.metrics import precision_recall_curve, auc, average_precision_score, confusion_matrix, f1_score
    

from torchvision import transforms
from torch.utils.data import Subset
from .resource_log import _parallel_data_loader as DataLoader

from .errors import RunLedger
from .classification_pixels import (
    RAW_FIXED_SCALE, _CONTRACT_VERSION, _check_preprocessing, _prepare_batch,
    checkpoint_policy, initialization_policy, training_preprocessing,
)
from .plot import save_figure
from .runctx import resolve_seed, seed_everything, seed_worker, torch_generator
from .torch_artifacts import (
    CLASS_ORDER_LABELS,
    load_model_artifact,
    restore_training_state,
    save_model_artifact,
)
from .figures.style import figure_style, theme_target
from .ml import _flowview_advance, _flowview_event, _flowview_metric, _flowview_pipeline


def _loader_object_count(loader):
    """Return a loader's object count when its dataset exposes one."""

    try:
        return len(loader.dataset)
    except BaseException:
        return None


def _class_folder_names(settings):
    """The ordered training-folder names for ``settings``.

    Every ``classes=`` argument in this module means the FOLDER names -- one
    subfolder per class under ``src/train`` and ``src/test``, position is the
    integer label. That is no longer what ``settings['classes']`` holds:
    ``classes`` is the class DEFINITIONS (``name -> {column, value}``) and the
    folder list is ``class_folder_names``.

    Read through :func:`spacr.classify_classes.folder_names`, which falls back
    to a list-shaped ``classes`` so a settings file written before the split
    trains exactly as it did.
    """
    from .classify_classes import folder_names
    return folder_names(settings)


#: How much of the card a run needs before it is worth starting there, in
#: MiB. A batch of 224x224 crops through a small backbone fits in far less;
#: this is the room to hold weights, optimiser state and one batch without
#: immediately fragmenting.
GPU_ROOM_MB = 1024


def resolve_mixed_precision(asked, device):
    """Decide whether to train with mixed precision on ``device``.

    With mixed precision on, the forward pass and the loss run in float16
    while the weights and the optimiser stay in float32. Measured on an
    RTX 3090 over 30 training steps after 5 warm-up, at 224 px
    (`bench_amp.py` in the GPU queue folder reproduces it):

    ==================  =======  =============
    model               speedup  peak memory
    ==================  =======  =============
    resnet50, batch 32  1.77x    0.58x
    resnet50, batch 64  1.78x    0.55x
    maxvit_t, batch 16  1.62x    0.60x
    vit_b_16, batch 32  2.46x    0.67x
    ==================  =======  =============

    At the same crop size, the lower peak memory allows a batch of 64 where
    full precision fits a batch of 32.

    Mixed precision is enabled only on CUDA. `torch.autocast` accepts a CPU
    device type and bfloat16, but on the CPUs spaCR runs on it is slower, so
    on any other device this returns ``False`` with a note saying the run
    uses full precision.

    :param asked: what the `amp` setting says.
    :param device: the device training will actually run on.
    :returns: ``(on, note)`` -- the note is '' when nothing needs saying.
    """
    if not asked:
        return False, ""
    if device.type != "cuda":
        return False, (
            "amp=True asks for half precision, which needs a CUDA device "
            f"with tensor cores; this run is on {device.type!r}, so it is "
            "training in full precision instead.")
    return True, (
        "amp=True: the forward pass and the loss run in float16 and the "
        "weights stay in float32. Faster and about half the activation "
        "memory on this card. Numerics differ slightly from a full-"
        "precision run, so do not compare scores across the two.")


@contextlib.contextmanager
def autocasting(on, device):
    """Run the enclosed block under :func:`torch.autocast` when ``on`` is true.

    A context manager is returned in both cases, so the training loop uses
    the same ``with`` statement whether or not mixed precision is on.

    :param on: whether to autocast; falsy makes the block run unchanged.
    :param device: the :class:`torch.device` the block runs on; its ``type`` is
        the autocast device type, and CPU uses bfloat16 where other devices use
        float16.
    """
    if not on:
        yield
        return
    dtype = torch.bfloat16 if device.type == "cpu" else torch.float16
    with torch.autocast(device_type=device.type, dtype=dtype):
        yield


def _gradient_scaler(device, enabled):
    """Build a no-op or CUDA gradient scaler across supported Torch 2.x.

    ``torch.amp.GradScaler(device, ...)`` was added after the supported 2.1
    floor. Torch 2.1 exposes the same CUDA scaler under ``torch.cuda.amp``.
    Mixed precision is enabled only for CUDA, so the legacy implementation is
    equivalent rather than a reduced-precision fallback.
    """
    scaler = getattr(getattr(torch, "amp", None), "GradScaler", None)
    if scaler is not None:
        return scaler(device.type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def pick_device(room_mb: int = GPU_ROOM_MB, what: str = "this run"):
    """Select CUDA when sufficient memory is available, otherwise select CPU.

    Availability alone does not ensure that a shared GPU has enough free
    memory for a new workload. When CUDA reports less than ``room_mb`` free,
    this function selects CPU and returns a user-facing note describing the
    available and required memory. If CUDA memory information is unavailable,
    CUDA is retained and allocation errors are allowed to surface from the
    workload.

    :param room_mb: Minimum free GPU memory, in MiB, required to select CUDA.
    :param what: Workload name included in the CPU-fallback note.
    :returns: ``(torch.device, note)``. ``note`` is empty unless low free GPU
        memory causes a CPU fallback.
    """
    from .accelerator import resolve

    found = resolve()
    if not found.is_gpu:
        return torch.device("cpu"), ""
    if not found.is_cuda:
        return found.torch_device, ""
    try:
        free, total = torch.cuda.mem_get_info()
    except Exception:                                        # noqa: BLE001
        return torch.device("cuda"), ""
    free_mb, total_mb = free / (1024 * 1024), total / (1024 * 1024)
    if free_mb >= room_mb:
        return torch.device("cuda"), ""
    return torch.device("cpu"), (
        f"The GPU has {free_mb:.0f} MiB free of {total_mb:.0f} and {what} "
        f"needs about {room_mb} MiB, so it is running on the CPU instead. "
        f"That is much slower. Something else is using the card -- "
        f"`nvidia-smi` names it -- so free it and re-run for GPU speed.")


def _empty_device_cache() -> None:
    """Release accelerator caches without touching unavailable backends.

    A call of :func:`spacr.accelerator.empty_cache` on this module's torch.
    """
    from .accelerator import empty_cache

    empty_cache(torch)


@contextlib.contextmanager
def _deterministic_attribution(seed: int = 0):
    """Compute attribution maps with reproducible kernels, then restore Torch.

    This module turns on ``cudnn.benchmark`` at import, which lets cuDNN time
    several convolution algorithms per shape and keep the fastest. Each
    algorithm accumulates in its own order, and on Ampere and newer cards
    convolutions also default to TF32 with a 10-bit mantissa. A backward pass
    to the input therefore changed from one run to the next, and after
    min-max scaling to 8 bits the Activation Maps tutorial saw saved saliency
    pixels move by 17 between two runs on the same crops and settings. Inside this block cuDNN uses fixed
    deterministic algorithms in full float32, Torch refuses (with a warning)
    any kernel it cannot run deterministically, and the random streams that
    noise-based methods draw from start from ``seed``. Every flag and stream
    is put back afterwards so training keeps its speed.

    :param seed: seed for the Torch CPU and CUDA random streams in the block.
    """
    cudnn = torch.backends.cudnn
    matmul = torch.backends.cuda.matmul
    saved = (cudnn.benchmark, cudnn.deterministic, cudnn.allow_tf32, matmul.allow_tf32,
             torch.are_deterministic_algorithms_enabled(),
             torch.is_deterministic_algorithms_warn_only_enabled())
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        cudnn.benchmark = False
        cudnn.deterministic = True
        cudnn.allow_tf32 = False
        matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            yield
        finally:
            cudnn.benchmark, cudnn.deterministic, cudnn.allow_tf32, matmul.allow_tf32 = saved[:4]
            torch.use_deterministic_algorithms(saved[4], warn_only=saved[5])


def _classifier_model_input(settings, name):
    """Resolve one named classifier input without rewriting its recorded request.

    :param settings: original classifier settings, including any validated model pins.
    :param name: actual input-field name, such as ``model_path`` or ``resume_checkpoint``.
    :returns: verified pinned/acquired file path, or the unchanged optional/existing path.
    :raises ModelZooError: no existing input or exact compatible zoo identity is available.
    """
    from .model_zoo import (
        ModelZooError, _ensure_model_file, _model_resolution_context,
        _resolve_pinned_model_file,
    )

    resolved = _resolve_pinned_model_file(settings, name, kinds=('classifier',))
    if resolved is not None:
        return str(resolved)
    requested = settings.get(name)
    if (not requested or (isinstance(requested, str) and not requested.strip())
            or os.path.exists(requested)):
        return requested
    resolved = _ensure_model_file(requested, kinds=('classifier',), setting=name)
    if resolved is None:
        raise ModelZooError(_model_resolution_context(
            requested, setting=name, kinds=('classifier',)))
    return str(resolved)


def _load_inference_model(model_path, device):
    """Load current or legacy model artifacts and disable training-only recomputation."""
    model, metadata = load_model_artifact(model_path, map_location=device)
    for module in model.modules():
        if hasattr(module, "use_checkpoint"):
            module.use_checkpoint = False
    return model.to(device).eval(), metadata


def _probability_columns(logits):
    """Convert binary or multiclass logits into scalar scores and columns."""
    if logits.ndim == 1 or (logits.ndim == 2 and logits.size(1) == 1):
        score = torch.sigmoid(logits.reshape(-1))
        return score, (score >= 0.5).long(), {}
    probabilities = torch.softmax(logits, dim=1)
    if probabilities.size(1) == 2:
        return probabilities[:, 1], probabilities.argmax(dim=1), {}
    score, predicted = probabilities.max(dim=1)
    columns = {
        f"prob_class_{index}": probabilities[:, index]
        for index in range(probabilities.size(1))
    }
    return score, predicted, columns


def _unpack_supervised_batch(batch):
    """Accept loaders yielding ``(images, labels)`` or an additional metadata item."""
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError(
            "A supervised data loader must yield at least (images, labels).")
    return batch[0], batch[1]

def _inference_predictions(model, images, settings=None):
    """Keep ordinary inference unchanged unless multi-view scoring is enabled.

    :param model: evaluation-mode classification model.
    :param images: a batch of normalized image tensors.
    :param settings: optional tta_* settings and binary score_threshold.
    :returns: scores, labels and optional probability/diagnostic columns.
    """
    if settings and settings.get('tta_enabled', False):
        from .inference_augmentation import predict_augmented

        return predict_augmented(model, images, settings)
    return _probability_columns(model(images))


def _governed_predictions(model, images, settings=None, device=None):
    """Score a batch through :func:`_inference_predictions` in parts that fit.

    On a CUDA device the GPU memory governor splits the batch when the card
    has less memory free than it needs, halves the part on an out-of-memory
    error and, as a last resort, scores the batch on the CPU. Every image is
    scored exactly once; elsewhere this is :func:`_inference_predictions`.

    :param model: evaluation-mode classification model.
    :param images: a batch of normalized image tensors on ``device``.
    :param settings: optional tta_* settings, binary score_threshold and the
        GPU memory settings.
    :param device: the device the model runs on.
    :returns: scores, labels and optional probability/diagnostic columns.
    """
    from ._gpu_governor import _chunked, _on_cpu

    def on_cpu(part):
        """Score one part with the model moved to the CPU."""
        with _on_cpu(model):
            return _inference_predictions(model, part.cpu(), settings)

    return _chunked(lambda part: _inference_predictions(model, part, settings),
                    images, site='cnn_inference', cpu_fn=on_cpu,
                    device=device, settings=settings)


def _governed_logits(model, data, device=None):
    """``model(data)`` in parts that fit the free GPU memory.

    A part that ran on the CPU fallback is moved back to ``device``, so the
    caller's targets and the logits stay on one device.

    :param model: evaluation-mode classification model.
    :param data: a batch of input tensors on ``device``.
    :param device: the device the model runs on.
    :returns: the logits of every row, in order.
    """
    from ._gpu_governor import _chunked, _on_cpu

    def on_cpu(part):
        """Logits of one part with the model moved to the CPU."""
        with _on_cpu(model):
            logits = model(part.cpu())
        return logits.to(device) if device is not None else logits

    return _chunked(model, data, site='cnn_evaluation', cpu_fn=on_cpu,
                    device=device)


def _train_batch(model, data, target, *, loss_fn, scaler, mixed_precision,
                 device, head_dim, divisor=1, metrics=None):
    """Forward and backward one training batch, in parts the GPU has room for.

    Without memory pressure the batch runs whole, as before. When the GPU
    memory governor splits it, each part's loss is weighted by its share of
    the rows, so the accumulated gradient is that of the whole batch. On an
    out-of-memory error the gradients are put back to what they were before
    this batch and the batch is retried in smaller parts; as a last resort
    the batch is computed on the CPU and its gradients moved back.

    :param model: the classifier in training mode.
    :param data: the batch's input tensors.
    :param target: the batch's labels.
    :param loss_fn: ``(logits, target) -> loss``.
    :param scaler: the gradient scaler.
    :param mixed_precision: whether autocasting is on.
    :param device: the training device.
    :param head_dim: the number of logits per row.
    :param divisor: gradient-accumulation steps the loss is divided by.
    :param metrics: optional :class:`_TrainingPassMetrics` that records each
        part's logits, labels and unscaled loss once the batch has succeeded.
    """
    from ._gpu_governor import _chunked, _device_index, _on_cpu

    total = len(data)
    parameters = list(model.parameters())
    saved = None
    if _device_index(device) is not None:
        saved = [None if p.grad is None else p.grad.detach().clone()
                 for p in parameters]

    recorded = []

    def restore():
        """Put the gradients back to what they were before this batch."""
        recorded.clear()
        if saved is None:
            return
        for parameter, grad in zip(parameters, saved):
            parameter.grad = None if grad is None else grad.clone()

    def step(rows, on_device, autocast_on):
        """Forward and backward ``rows`` of the batch on ``on_device``."""
        part = data[rows.start:rows.stop].to(on_device)
        labels = target[rows.start:rows.stop]
        with autocasting(autocast_on, on_device):
            logits = model(part)
            is_multiclass = (logits.ndim == 2 and logits.size(1) >= 2)
            if is_multiclass:
                if labels.ndim == 2:
                    labels = labels.argmax(dim=1)
                labels = labels.to(on_device).long()
                if not (logits.ndim == 2 and logits.size(1) == head_dim):
                    raise RuntimeError(
                        f"Expected logits (N,{head_dim}) for CE, got {tuple(logits.shape)}")
            else:
                labels = labels.to(on_device).float()
            loss = loss_fn(logits, labels)
        if metrics is not None:
            recorded.append((logits.detach(), labels.detach(), loss.detach()))
        share = len(rows) / float(total)
        if share != 1.0:
            loss = loss * share
        if divisor != 1:
            loss = loss / divisor
        return loss

    def on_gpu(rows):
        """One part on the training device."""
        scaler.scale(step(rows, device, mixed_precision)).backward()

    def on_cpu(rows):
        """One part with the model moved to the CPU."""
        with _on_cpu(model):
            loss = step(rows, torch.device('cpu'), False)
            if scaler.is_enabled():
                loss = loss * float(scaler.get_scale())
            loss.backward()

    _chunked(on_gpu, range(total), site='cnn_training', cpu_fn=on_cpu,
             device=device, on_retry=restore)
    if metrics is not None:
        for logits, labels, loss in recorded:
            metrics.add(logits.to(device), labels.to(device), loss.to(device))


def _trained_plane_steps(metadata):
    """The transform step that zeroes the colour planes a model was trained without.

    Training zeroes the planes missing from ``train_channels`` before it
    normalises, so scoring has to do the same or the model reads a stain it
    never saw.

    :param metadata: checkpoint metadata; ``selected_channels`` of its
        preprocessing record, or the ``channels`` an older file names.
    :returns: a list with one step, empty when the model saw every plane or
        records none.
    """
    from .io import _resolve_channel_indices
    from .utils import SelectChannels

    saved = metadata or {}
    planes = (saved.get('preprocessing') or {}).get('selected_channels')
    if planes is None:
        names = saved.get('channels') or []
        planes = (_resolve_channel_indices(names)
                  if names and set(map(str, names)) <= {'r', 'g', 'b'} else None)
    if not planes or {1, 2, 3} <= set(planes):
        return []
    print(f"The model was trained on colour planes {list(planes)} (1 red, 2 green, "
          "3 blue); the other planes are set to 0 for scoring.")
    return [SelectChannels(list(planes))]


def _model_class_names(metadata):
    """The class names of a loaded model in the order of its outputs, when that order is known.

    :param metadata: the metadata of :func:`spacr.torch_artifacts.load_model_artifact`.
    :returns: the names, or None for a file that does not establish them.
    """
    saved = metadata or {}
    if saved.get('class_order') != CLASS_ORDER_LABELS or not saved.get('classes'):
        return None
    return [str(name) for name in saved['classes']]


def _check_test_classes(model, metadata, classes, model_path):
    """Refuse to score a test set with a model of other classes or another class order.

    :param model: the loaded model.
    :param metadata: its metadata.
    :param classes: the class folders of the test set, in label order.
    :param model_path: the model file, for the message.
    :raises ValueError: the outputs do not stand for ``classes``.
    """
    classes = [str(name) for name in classes]
    known = _model_class_names(metadata)
    saved = [str(name) for name in (metadata or {}).get('classes') or []]
    outputs = getattr(model, 'num_classes', None)
    if known is not None:
        wrong = known != classes
    else:
        wrong = bool(saved) and not set(classes) <= set(saved)
    if not wrong and outputs is not None and int(outputs) != len(classes):
        wrong = True
    if wrong:
        raise ValueError(
            f"{model_path} was trained on the classes {known or saved or 'not recorded'} with "
            f"{outputs} output(s), and the test set has the classes {classes} in this order. "
            "Set class_folder_names to the classes of the model in the same order, or keep only "
            "models of these classes in the model folder.")


def _inference_contract_check(metadata, *, image_size, stats, on_mismatch):
    """Compare an inference transform with the model's recorded preprocessing.

    :param metadata: checkpoint metadata.
    :param image_size: the centre-crop size this run applies.
    :param stats: ``(mean, std)`` this run applies, or None.
    :param on_mismatch: ``'refuse'`` or ``'warn'``.
    :returns: the mismatches found.
    :raises ValueError: the model was trained on fixed-scale raw crops,
        which this scoring path does not reproduce, or a refused mismatch.
    """
    saved = (metadata or {}).get('preprocessing') or {}
    if saved.get('crop_scaling') == 'fixed':
        raise ValueError(
            "This model was trained with crop_scaling='fixed' on raw crops. "
            "This scoring path applies the 8-bit legacy transform, so it would "
            "feed the model different inputs. Score it with train_test_model "
            "(train=False, test=True), which rebuilds the recorded transform.")
    observed = {'image_size': int(image_size), 'resize': 'center_crop',
                'mean': list(stats[0]) if stats is not None else None,
                'std': list(stats[1]) if stats is not None else None}
    if stats is None and saved.get('mean') is not None:
        observed['mean'] = 'none'
        observed['std'] = 'none'
    return _check_preprocessing(metadata, observed, on_mismatch=on_mismatch)


def _own_result_file(path, src):
    """``path``, or a name of its own when that file holds another folder's scores.

    :param path: the dated result CSV beside the model.
    :param src: the folder being scored.
    :returns: the first of ``path``, ``<stem>_<folder>_test_result.csv``,
        ``<stem>_<folder>_2_test_result.csv``, ... that does not exist or
        already holds scores of ``src``.
    """
    folder = os.path.abspath(os.fspath(src))
    ending = '_test_result.csv'
    named = f'{path.removesuffix(ending)}_{os.path.basename(folder)}'
    candidate, number = path, 1
    while os.path.exists(candidate):
        held = pd.read_csv(candidate, nrows=1).get('path')
        if held is not None and len(held) and (
                os.path.dirname(os.path.abspath(str(held.iloc[0]))) == folder):
            break
        candidate = f'{named}{ending}' if number == 1 else f'{named}_{number}{ending}'
        number += 1
    return candidate


def apply_model(src, model_path, image_size=224, batch_size=64, normalize=True,
                n_jobs=10, input_statistics='symmetric', *, tta_enabled=False,
                tta_rotations=False, tta_horizontal_flip=False, tta_vertical_flip=False,
                tta_aggregation='probability_mean', tta_min_agreement=.75,
                tta_max_std=.15, score_threshold=.5):
    """
    Apply a trained PyTorch model to images in a directory.

    The function loads a saved model, builds a dataset from the input images,
    runs batched inference, and saves prediction scores to a CSV file.

    :param src: Path to the directory containing the input images.
    :type src: str or os.PathLike
    :param model_path: Path to the saved PyTorch model.
    :type model_path: str
    :param image_size: Final square crop size used before inference.
    :type image_size: int
    :param batch_size: Number of images processed per batch.
    :type batch_size: int
    :param normalize: Whether to normalize the image channels using mean 0.5
        and standard deviation 0.5.
    :type normalize: bool
    :param n_jobs: Number of worker processes used by the DataLoader.
    :type n_jobs: int
    :param input_statistics: Normalization convention used when normalize is True.
    :param tta_enabled: Enable multi-view scoring; False preserves ordinary inference.
    :param tta_rotations: Include 90, 180 and 270-degree rotations; default False.
    :param tta_horizontal_flip: Include left/right reflected views; default False.
    :param tta_vertical_flip: Include up/down reflected views; default False.
    :param tta_aggregation: probability_mean or majority_vote; ties prefer mean probability.
    :param tta_min_agreement: Flag agreement below this fraction; default 0.75.
    :param tta_max_std: Flag probability standard deviation above this value; default 0.15.
    :param score_threshold: Positive-class cutoff used for binary TTA view labels.
    :return: DataFrame with image paths and prediction scores.
    :rtype: pandas.DataFrame

    The returned DataFrame always contains the columns ``path`` and ``pred``.
    A single-logit head is converted with ``torch.sigmoid``, so ``pred`` is the
    positive-class probability; a multi-logit head is converted with
    ``torch.softmax``, so ``pred`` is the probability of class 1 for two
    classes and the winning class's confidence for more. With more than two
    classes the frame also carries ``predicted_label`` and one
    ``prob_class_<i>`` column per class. Results are also written to a CSV file
    derived from ``model_path`` and the current date.

    With ``tta_enabled``, both binary and multiclass outputs also retain
    ``original_pred``, ``original_predicted_label``, per-class original and
    mean probabilities, ``prediction_std``, ``transform_agreement``,
    ``review_flag`` and ``tta_views``. Orientation stability is not calibrated
    confidence. Training and held-out evaluation are unchanged.
    """
    from .io import NoClassDataset
    from .utils import print_progress

    inference_settings = dict(tta_enabled=tta_enabled, tta_rotations=tta_rotations,
                              tta_horizontal_flip=tta_horizontal_flip,
                              tta_vertical_flip=tta_vertical_flip,
                              tta_aggregation=tta_aggregation,
                              tta_min_agreement=tta_min_agreement,
                              tta_max_std=tta_max_std, score_threshold=score_threshold)
    
    device, note = pick_device(what="inference")
    if note:
        print(note)
    
    if normalize:
        from .normalization import normalization_stats
        stats = normalization_stats(input_statistics)
    else:
        stats = None

    model, metadata = _load_inference_model(model_path, device)
    steps = [transforms.ToTensor(),
             transforms.CenterCrop(size=(image_size, image_size)),
             *_trained_plane_steps(metadata)]
    if stats is not None:
        steps.append(transforms.Normalize(mean=stats[0], std=stats[1]))
    transform = transforms.Compose(steps)
    _inference_contract_check(
        metadata, image_size=image_size,
        stats=(normalization_stats(input_statistics) if normalize else None),
        on_mismatch='warn')

    print(model)
    
    dataset = NoClassDataset(data_dir=src, transform=transform, shuffle=False,
                             load_to_memory=False,
                             crop_loading_policy=checkpoint_policy(metadata, announce=True))
    print(f'Loading dataset in {src} with {len(dataset)} images')
    if not len(dataset):
        raise ValueError(
            f"No images to score in {src!r}. `apply_model` reads the "
            f"pictures lying DIRECTLY in that folder -- it does not walk "
            f"class subfolders, because inference has no classes to walk. "
            f"Point it at one folder of crops, or at each class folder in "
            f"turn.")
    from .resource_log import _guard_workers, _loader_unit_bytes
    if n_jobs:
        n_jobs = _guard_workers('classify', n_jobs,
                                _loader_unit_bytes(batch_size, image_size))
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                             num_workers=n_jobs,
                             pin_memory=(device.type == "cuda"))
    
    result_loc = os.path.splitext(model_path)[0]+datetime.date.today().strftime('%y%m%d')+'_'+os.path.splitext(model_path)[1]+'_test_result.csv'
    result_loc = _own_result_file(result_loc, src)
    print(f'Results wil be saved in: {result_loc}')
    
    prediction_pos_probs = []
    predicted_labels = []
    probability_columns = {}
    filenames_list = []
    time_ls = []
    with torch.inference_mode():
        for batch_idx, (batch_images, filenames) in enumerate(data_loader, start=1):
            start = time.time()
            images = batch_images.to(device=device, dtype=torch.float,
                                     non_blocking=(device.type == "cuda"))
            scores, labels, extra = _governed_predictions(
                model, images, inference_settings, device)
            prediction_pos_probs.extend(scores.cpu().tolist())
            predicted_labels.extend(labels.cpu().tolist())
            for name, values in extra.items():
                probability_columns.setdefault(name, []).extend(
                    values.cpu().tolist())
            filenames_list.extend(filenames)
            stop = time.time()
            duration = stop - start
            time_ls.append(duration)
            files_processed = min(batch_idx * batch_size, len(dataset))
            files_to_process = len(dataset)
            print_progress(files_processed, files_to_process, n_jobs=n_jobs, time_ls=time_ls, batch_size=batch_size, operation_type="Generating predictions")

    data = {'path':filenames_list, 'pred':prediction_pos_probs}
    if probability_columns:
        data['predicted_label'] = predicted_labels
        data.update(probability_columns)
    df = pd.DataFrame(data, index=None)
    df.to_csv(result_loc, index=True, header=True, mode='w')
    _empty_device_cache()
    return df

def apply_model_to_tar(settings=None):
    """
    Apply a trained PyTorch model to images stored in a tar archive.

    The function loads a saved model, reads images from a tar-based dataset,
    performs batched inference, post-processes prediction scores, and saves the
    results to a CSV file.

    :param settings: Dictionary of inference settings. Expected keys include
        ``tar_path``, ``model_path``, ``image_size``, ``batch_size``,
        ``normalize``, ``n_jobs``, ``verbose``, and ``score_threshold``.
        Optional ``tta_enabled``, ``tta_rotations``, ``tta_horizontal_flip``,
        ``tta_vertical_flip``, ``tta_aggregation``, ``tta_min_agreement`` and
        ``tta_max_std`` use the same meanings and defaults as :func:`apply_model`.
    :type settings: dict
    :return: DataFrame with processed prediction results.
    :rtype: pandas.DataFrame

    The returned DataFrame contains at least the columns ``path`` and ``pred``,
    plus the columns added by ``process_vision_results``. A single-logit head is
    converted with ``torch.sigmoid``; a multi-logit head with ``torch.softmax``,
    giving the probability of class 1 for two classes and the winning class's
    confidence for more. With more than two classes the frame also carries
    ``predicted_label`` and one ``prob_class_<i>`` column per class, and its
    ``cv_predictions`` column holds the predicted class index rather than a
    threshold on ``pred``.

    Enabled test-time augmentation adds original predictions and stability
    diagnostics for every head type. ``cv_predictions`` follows the selected
    aggregation method; with majority voting it can differ from thresholding
    the mean probability stored in ``pred``.

    Beside the CSV, ``<stem>_per_well.csv`` lists every well's object count,
    predicted-class counts and mean class probabilities. With
    ``prediction_treatment_column`` and ``well_metadata_path`` set,
    ``<stem>_per_treatment.csv`` gives the same per treatment, each well
    counting once in the mean, and the most probable class.
    """
    if settings is None:
        settings = {}
    from .io import TarImageDataset
    from .utils import process_vision_results, print_progress

    tar_path = settings['tar_path']
    model_path = _classifier_model_input(settings, 'model_path')

    device, note = pick_device(what="inference")
    if note:
        print(note)

    if settings['normalize']:
        from .normalization import describe_normalization, normalization_stats
        mode = settings.get('input_statistics', 'symmetric')
        stats = normalization_stats(
            mode, mean=settings.get('input_mean'),
            std=settings.get('input_std'),
            channels=len(settings.get('channels') or (0, 1, 2)))
        print(describe_normalization(
            mode, mean=settings.get('input_mean'),
            std=settings.get('input_std'),
            channels=len(settings.get('channels') or (0, 1, 2))))
    else:
        stats = None

    if settings['verbose']:
        print(f"Loading model from {model_path}")
        print(f"Loading dataset from {tar_path}")

    model, metadata = _load_inference_model(_classifier_model_input(settings, 'model_path'), device)
    steps = [transforms.ToTensor(),
             transforms.CenterCrop(size=(settings['image_size'], settings['image_size'])),
             *_trained_plane_steps(metadata)]
    if stats is not None:
        steps.append(transforms.Normalize(mean=stats[0], std=stats[1]))
    transform = transforms.Compose(steps)
    _inference_contract_check(
        metadata, image_size=settings['image_size'],
        stats=(normalization_stats(
            settings.get('input_statistics', 'symmetric'),
            mean=settings.get('input_mean'), std=settings.get('input_std'),
            channels=len(settings.get('channels') or (0, 1, 2)))
            if settings.get('normalize', True) else None),
        on_mismatch=settings.get('preprocessing_mismatch', 'refuse'))

    dataset = TarImageDataset(tar_path, transform=transform,
                              crop_loading_policy=checkpoint_policy(metadata, announce=True))
    if getattr(dataset, 'crop_format', None) is not None:
        from .crops import CROP_FORMAT_RGB
        order = 'intermediate reversed order' if dataset.crop_format == CROP_FORMAT_RGB else 'declared order'
        print(f"Tar crop format {dataset.crop_format} ({order}); decoder "
              f"policy: {dataset.crop_loading_policy}.")
    elif settings.get('verbose'):
        print("Tar has no root crop-format marker. Per-folder markers are "
              "resolved individually; unmarked crops are assumed format 1 "
              f"(declared order). Decoder policy: {dataset.crop_loading_policy}.")
    from .resource_log import _guard_workers, _loader_unit_bytes
    loader_workers = settings['n_jobs']
    if loader_workers:
        loader_workers = _guard_workers('classify', loader_workers, _loader_unit_bytes(
            settings['batch_size'], settings.get('image_size')), settings=settings)
    data_loader = DataLoader(
        dataset,
        batch_size=settings['batch_size'],
        shuffle=False,
        num_workers=loader_workers,
        pin_memory=(device.type == 'cuda'),
    )

    model_name = os.path.splitext(os.path.basename(model_path))[0]
    dataset_name = os.path.splitext(os.path.basename(settings['tar_path']))[0]
    date_name = datetime.date.today().strftime('%y%m%d')
    dst = os.path.dirname(tar_path)
    result_loc = f'{dst}/{date_name}_{dataset_name}_{model_name}_result.csv'

    if settings['verbose']:
        print(model)
        print(f'Generated dataset with {len(dataset)} images')
        print(f'Generating loader from {len(data_loader)} batches')
        print(f'Results wil be saved in: {result_loc}')
        print(f'Model is in eval mode')
        print(f'Model loaded to device')

    prediction_pos_probs = []
    predicted_labels = []
    probability_columns = {}
    filenames_list = []
    time_ls = []
    gc.collect()
    with torch.inference_mode():
        for batch_idx, (batch_images, filenames) in enumerate(data_loader, start=1):
            start = time.time()
            images = batch_images.to(device=device, dtype=torch.float,
                                     non_blocking=(device.type == "cuda"))
            scores, labels, extra = _governed_predictions(
                model, images, settings, device)
            prediction_pos_probs.extend(scores.cpu().tolist())
            predicted_labels.extend(labels.cpu().tolist())
            for name, values in extra.items():
                probability_columns.setdefault(name, []).extend(
                    values.cpu().tolist())
            filenames_list.extend(filenames)

            stop = time.time()
            duration = stop - start
            time_ls.append(duration)
            files_processed = batch_idx * settings['batch_size']
            files_to_process = len(data_loader) * settings['batch_size']
            print_progress(files_processed, files_to_process, n_jobs=settings['n_jobs'],
                           time_ls=time_ls, batch_size=settings['batch_size'], operation_type="Tar dataset")

    data = {'path': filenames_list, 'pred': prediction_pos_probs}
    if probability_columns:
        data['predicted_label'] = predicted_labels
        data.update(probability_columns)
    df = pd.DataFrame(data, index=None)
    df = process_vision_results(df, settings['score_threshold'])
    if probability_columns:
        df['cv_predictions'] = df['predicted_label'].astype(int)

    df.to_csv(result_loc, index=True, header=True, mode='w')
    print(f"Saved results to {result_loc}")
    class_names = _model_class_names(metadata)
    _score_tar_predictions(df, result_loc, settings, class_names)
    if class_names:
        df.attrs['class_names'] = class_names
    _empty_device_cache()
    return df


def _score_tar_predictions(df, result_loc, settings, class_names=None):
    """Write per-well and per-treatment scores beside a tar prediction CSV.

    :param df: the frame :func:`apply_model_to_tar` returns, with ``prc``,
        ``pred``, ``cv_predictions`` and, for more than two classes,
        ``predicted_label`` and ``prob_class_<i>``.
    :param result_loc: the prediction CSV; the tables are written as
        ``<stem>_per_well.csv`` and ``<stem>_per_treatment.csv``.
    :param settings: reads ``prediction_treatment_column``,
        ``well_metadata_path`` and ``class_folder_names``.
    :param class_names: the class names of the model in output order; without
        them the names come from ``settings``.
    :returns: the dict of written paths, or ``None`` when no object carries
        a well identity.
    """
    import re
    from .classifier_evaluation import _write_prediction_scores

    if not {'plateID', 'prc'} <= set(df.columns):
        print("The predictions carry no plate and well columns, so no "
              "per-well scores were written.")
        return None
    rows = (df['plateID'].astype(str) != 'error').to_numpy()
    if not rows.any():
        print("No prediction carries a plate and well, so no per-well "
              "scores were written.")
        return None
    columns = sorted((c for c in df.columns
                      if re.fullmatch(r'prob_class_\d+', str(c))),
                     key=lambda c: int(str(c).rsplit('_', 1)[1]))
    if columns:
        probabilities = df.loc[rows, columns].to_numpy(dtype=float)
        predicted = df.loc[rows, 'predicted_label'].to_numpy(dtype=int)
    else:
        positive = df.loc[rows, 'pred'].to_numpy(dtype=float)
        probabilities = np.column_stack([1.0 - positive, positive])
        predicted = df.loc[rows, 'cv_predictions'].to_numpy(dtype=int)
    classes = list(class_names or _class_folder_names(settings) or [])
    scores = _write_prediction_scores(
        os.path.splitext(result_loc)[0], probabilities, predicted,
        df.loc[rows, 'prc'].astype(str).tolist(),
        classes=classes if len(classes) == probabilities.shape[1] else None,
        treatment_setting=settings.get('prediction_treatment_column'),
        metadata_path=settings.get('well_metadata_path'))
    print(f"Per-well scores: {scores['per_well']}")
    if scores['per_treatment']:
        print(f"Per-treatment scores: {scores['per_treatment']}")
    return scores

def _to_numpy_labels(target: torch.Tensor) -> np.ndarray:
    """
    Convert targets to integer class ids:
    - if 1D float/bool tensor -> round and cast to int
    - if shape (N, C) one-hot -> argmax
    - else assume already (N,) int
    """
    t = target.detach().cpu()
    if t.ndim == 2 and t.size(1) > 1:
        return t.argmax(dim=1).numpy().astype(int)
    if t.dtype.is_floating_point:
        return t.round().numpy().astype(int)
    return t.numpy().astype(int)


def _binary_metrics(y_true: np.ndarray, pos_probs: np.ndarray) -> dict:
    """Metrics for binary classification."""
    if y_true.ndim != 1:
        y_true = y_true.reshape(-1)
    if len(np.unique(y_true)) >= 2:
        precision, recall, thresholds = precision_recall_curve(y_true, pos_probs, pos_label=1)
        pr_auc = auc(recall, precision)
        thresholds = np.append(thresholds, 1.0)
        with np.errstate(divide='ignore', invalid='ignore'):
            f1 = 2 * (precision * recall) / (precision + recall)
        opt_idx = np.nanargmax(f1)
        opt_thr = float(thresholds[opt_idx])
    else:
        pr_auc = np.nan
        opt_thr = 0.5

    pred = (pos_probs >= 0.5).astype(int)

    acc = (pred == y_true).mean() if len(y_true) else np.nan
    neg_mask = y_true == 0
    pos_mask = y_true == 1
    acc_neg = (pred[neg_mask] == 0).mean() if neg_mask.any() else np.nan
    acc_pos = (pred[pos_mask] == 1).mean() if pos_mask.any() else np.nan

    return {
        "accuracy": float(acc),
        "neg_accuracy": float(acc_neg),
        "pos_accuracy": float(acc_pos),
        "prauc": float(pr_auc),
        "optimal_threshold": float(opt_thr),
        "f1_macro": (float(f1_score(y_true, pred, average='macro',
                                    zero_division=0))
                     if len(y_true) else float(np.nan)),
        "per_class_accuracy": [
            0.0 if not np.isfinite(acc_neg) else float(acc_neg),
            0.0 if not np.isfinite(acc_pos) else float(acc_pos),
        ],
        "class_support": [int(neg_mask.sum()), int(pos_mask.sum())],
        "num_classes": 2,
    }

def _multiclass_metrics(y_true: np.ndarray, prob_mat: np.ndarray) -> dict:
    """
    Metrics for multiclass (single-label):
    - overall accuracy
    - per-class accuracy (weighted by support)
    - macro average precision (one-vs-rest)
    """
    C = prob_mat.shape[1]
    if len(y_true) == 0:
        return {
            "accuracy": float(np.nan),
            "neg_accuracy": float(np.nan),
            "pos_accuracy": float(np.nan),
            "prauc": float(np.nan),
            "optimal_threshold": float(np.nan),
            "f1_macro": float(np.nan),
            "per_class_accuracy": [0.0] * int(C),
            "class_support": [0] * int(C),
            "num_classes": int(C),
        }

    preds = prob_mat.argmax(axis=1)
    acc = (preds == y_true).mean()

    cm = confusion_matrix(y_true, preds, labels=np.arange(prob_mat.shape[1]))
    row_sums = cm.sum(axis=1)
    per_class_acc = np.where(row_sums > 0, np.diag(cm) / np.maximum(row_sums, 1), 0.0)
    y_true_oh = np.zeros((len(y_true), C), dtype=int)
    y_true_oh[np.arange(len(y_true)), y_true] = 1
    try:
        ap_macro = average_precision_score(y_true_oh, prob_mat, average="macro")
    except Exception as e:
        logging.getLogger('spacr.deep_spacr').error(
            'macro average-precision could not be computed (%s: %s); '
            'prauc will be NaN for this evaluation. Check the evaluation '
            'labels, class coverage and prediction scores for the reported '
            'error, then recompute the evaluation before interpreting average '
            'precision.',
            type(e).__name__, e)
        ap_macro = np.nan

    return {
        "accuracy": float(acc),
        "neg_accuracy": np.nan,
        "pos_accuracy": np.nan,
        "prauc": float(ap_macro),
        "optimal_threshold": np.nan,
        "f1_macro": (float(f1_score(y_true, preds, average='macro',
                                    zero_division=0))
                     if len(y_true) else float(np.nan)),
        "per_class_accuracy": per_class_acc.tolist(),
        "class_support": [int(v) for v in row_sums],
        "num_classes": int(C),
    }

#: Prefix of the flat per-class accuracy columns written into ``train.csv`` /
#: ``validation.csv`` and into the TensorBoard scalar names. Flat because a
#: list in a DataFrame cell reaches the CSV as the string ``"[0.99, 0.4]"``,
#: which nothing can plot and nobody can grep.
PER_CLASS_ACC_PREFIX = 'acc_class_'


def class_labels(metrics, classes=None):
    """Names for the classes ``metrics`` describes, one per class.

    :param metrics: a dict from :func:`_binary_metrics` /
        :func:`_multiclass_metrics`.
    :param classes: the folder names training read the classes from, in
        head order, when they are known. Omitted, the names
        :func:`attach_per_class_columns` stamped into ``metrics`` are used —
        which is what lets the live plot and the model card name the classes
        without every helper having to be handed the list again.
    :returns: list of ``str``, length ``num_classes``. Falls back to
        ``class_0, class_1, …``. The list is empty when ``metrics`` holds
        neither ``num_classes`` nor ``per_class_accuracy``.
    """
    per_class = list(metrics.get('per_class_accuracy') or [])
    count = int(metrics.get('num_classes') or len(per_class) or 0)
    names = [str(c) for c in (classes or metrics.get('class_names') or [])]
    if len(names) == count and count:
        return names
    return [f'class_{i}' for i in range(count)]


def per_class_accuracy(metrics, classes=None):
    """``[(name, accuracy, support), …]`` for one epoch's metrics.

    Binary and multiclass metrics are both read from their
    ``per_class_accuracy`` and ``class_support`` lists, so callers do not
    branch on head shape.

    :param metrics: one epoch's metrics dict.
    :param classes: optional class names in head order.
    :returns: list of ``(name, float accuracy, int support)``; empty when the
        metrics carry no per-class breakdown at all.
    """
    accs = list(metrics.get('per_class_accuracy') or [])
    if not accs:
        return []
    names = class_labels(metrics, classes)
    support = list(metrics.get('class_support') or [])
    out = []
    for i, acc in enumerate(accs):
        name = names[i] if i < len(names) else f'class_{i}'
        n = int(support[i]) if i < len(support) else 0
        out.append((name, float(acc), n))
    return out


def attach_per_class_columns(metrics, classes=None):
    """Add flat ``acc_class_<name>`` keys to ``metrics``, in place.

    Called on every epoch dict before it reaches ``train.csv`` /
    ``validation.csv``. The key set is fixed by the head size, which does not
    change inside a run, so the appended CSV keeps one stable header — see
    :func:`spacr.io._save_progress`, which writes the header only for the
    first chunk.

    :param metrics: one epoch's metrics dict; mutated and returned.
    :param classes: optional class names in head order.
    """
    rows = per_class_accuracy(metrics, classes)
    if rows:
        metrics['class_names'] = [name for name, _, _ in rows]
    for name, acc, support in rows:
        metrics[f'{PER_CLASS_ACC_PREFIX}{name}'] = float(acc)
        metrics[f'n_{name}'] = int(support)
    return metrics


def format_per_class_accuracy(metrics, classes=None, prefix=''):
    """Return one line listing every class's accuracy and support.

    An aggregate accuracy of 96 % can hide a class at 40 %. When two or more
    classes have a finite accuracy and the lowest is at least 0.10 below the
    highest, the line ends with a ``<- WORST`` marker naming that class.

    :param metrics: one epoch's metrics dict.
    :param classes: optional class names in head order.
    :param prefix: text put in front of the line ("Train ", "Val ").
    :returns: the line, or ``''`` when there is no per-class breakdown.
    """
    rows = per_class_accuracy(metrics, classes)
    if not rows:
        return ''
    parts = [f"{name} {acc:.3f} (n={n})" for name, acc, n in rows]
    line = f"{prefix}per-class acc.: " + ', '.join(parts)
    finite = [(name, acc) for name, acc, _ in rows if np.isfinite(acc)]
    if len(finite) > 1:
        worst_name, worst_acc = min(finite, key=lambda t: t[1])
        best_acc = max(a for _, a in finite)
        if best_acc - worst_acc >= 0.10:
            line += (f"  <- WORST: {worst_name} at {worst_acc:.3f}, "
                     f"{best_acc - worst_acc:.3f} below the best class")
    return line


def evaluate_model_performance(model, loader, epoch, loss_type='auto',
                               loss_fn=None, num_classes=None):
    """Evaluate a binary or multiclass classifier and return metrics plus raw probs/labels.

    Head size is inferred from the first batch — a single-logit head is
    treated as binary (BCE + sigmoid), otherwise softmax + CE metrics
    apply. If ``loss_fn`` is None, one is constructed via ``build_loss``.

    :param model: PyTorch classifier.
    :param loader: DataLoader yielding ``(input, target, meta)`` batches.
    :param epoch: Current epoch (recorded in the returned dict).
    :param loss_type: Loss selection passed to ``build_loss`` when
        ``loss_fn`` is None. Default ``'auto'``.
    :param loss_fn: Optional callable ``(logits, target) -> Tensor``.
    :param num_classes: Class count when the loader is empty.
    :returns: ``(metrics_dict, [probs, labels])`` — metrics include
        ``loss``, ``epoch`` and ``Accuracy``. ``probs`` is shape
        ``(N,)`` for binary or ``(N, C)`` for multiclass.
    """
    from .utils import build_loss

    device, note = pick_device(what="this stage")
    if note:
        print(note)
    model.eval().to(device)

    total_loss, total_samples = 0.0, 0
    all_labels = []
    prob_bucket = []
    head_dim = None
    binary_mode = None

    with torch.no_grad():
        for data, target, batch_names in loader:
            data = _prepare_batch(loader, data, batch_names, device)
            logits = _governed_logits(model, data, device)

            if head_dim is None:
                head_dim = logits.size(1) if (logits.ndim == 2) else 1
                binary_mode = (head_dim == 1)

            if binary_mode:
                target = target.to(device).float()
                y_true_batch = (target.view(-1) > 0.5).long().detach().cpu().numpy()
            else:
                if target.ndim == 2:
                    target = target.argmax(dim=1)
                target = target.to(device).long()
                y_true_batch = target.view(-1).detach().cpu().numpy()

            local_loss_fn = loss_fn
            if local_loss_fn is None:
                local_loss_fn = build_loss(loss_type or 'auto',
                                           num_classes=head_dim,
                                           class_counts=None,
                                           label_smoothing=0.0,
                                           focal_gamma=2.0,
                                           focal_alpha=None,
                                           logit_adjust_tau=0.0)

            loss = local_loss_fn(logits, target)

            batch_size = data.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            all_labels.extend(y_true_batch.tolist())

            if binary_mode:
                probs = torch.sigmoid(logits.view(-1))
                prob_bucket.append(probs.detach().cpu().numpy())
            else:
                probs = torch.softmax(logits, dim=1)
                prob_bucket.append(probs.detach().cpu().numpy())

    return _epoch_metrics(prob_bucket, all_labels, total_loss, total_samples,
                          epoch, num_classes, head_dim)


def _epoch_metrics(prob_bucket, all_labels, total_loss, total_samples, epoch,
                   num_classes=None, head_dim=None):
    """Turn one pass's collected outputs into the metrics dict and raw payload.

    :param prob_bucket: per-batch probability arrays, ``(n,)`` for a binary
        head or ``(n, C)`` for a multiclass head.
    :param all_labels: integer labels in the same order.
    :param total_loss: summed ``loss * batch_size`` over the pass.
    :param total_samples: number of samples seen.
    :param epoch: epoch recorded in the dict.
    :param num_classes: class count used when the pass saw no batch.
    :param head_dim: head width seen in the first batch, if any.
    :returns: ``(metrics_dict, [probs, labels])``.
    """
    mean_loss = total_loss / max(1, total_samples)
    y_true = np.asarray(all_labels, dtype=int)

    if len(prob_bucket) == 0:
        if (num_classes or head_dim or 1) == 1:
            probs_np = np.empty((0,))
        else:
            c = num_classes if num_classes is not None else (head_dim if head_dim is not None else 2)
            probs_np = np.empty((0, c))
    else:
        probs_np = np.concatenate(prob_bucket, axis=0)

    if probs_np.ndim == 1:
        metrics = _binary_metrics(y_true, probs_np)
    else:
        metrics = _multiclass_metrics(y_true, probs_np)

    metrics["loss"] = float(mean_loss)
    metrics["epoch"] = int(epoch)
    metrics["Accuracy"] = metrics["accuracy"]
    return metrics, [probs_np, y_true.tolist()]


class _TrainingPassMetrics:
    """Collect loss, probabilities and labels from one epoch's training batches.

    The outputs stay on the training device until :meth:`metrics` is called,
    so recording a batch adds no host synchronisation to the training loop.
    The recorded loss is the batch loss before gradient-accumulation scaling,
    the same per-sample mean an evaluation pass reports.
    """

    def __init__(self):
        """Start an empty record."""
        self._loss = []
        self._sizes = []
        self._probs = []
        self._labels = []
        self._binary = None

    def add(self, logits, target, loss):
        """Record one training batch.

        :param logits: the model output for the batch.
        :param target: the batch targets as passed to the loss.
        :param loss: the batch loss before any accumulation scaling.
        """
        with torch.no_grad():
            logits = logits.detach().float()
            if self._binary is None:
                self._binary = not (logits.ndim == 2 and logits.size(1) >= 2)
            size = int(logits.size(0))
            self._loss.append(loss.detach().float() * size)
            self._sizes.append(size)
            target = target.detach()
            if self._binary:
                self._probs.append(torch.sigmoid(logits.reshape(-1)))
                self._labels.append((target.reshape(-1) > 0.5).long())
            else:
                if target.ndim == 2:
                    target = target.argmax(dim=1)
                self._probs.append(torch.softmax(logits, dim=1))
                self._labels.append(target.reshape(-1).long())

    def metrics(self, epoch, num_classes=None):
        """Return ``(metrics_dict, [probs, labels])`` for the recorded batches.

        :param epoch: epoch recorded in the dict.
        :param num_classes: class count used when no batch was recorded.
        """
        total_loss = (float(torch.stack(self._loss).sum().item())
                      if self._loss else 0.0)
        probs = [torch.cat(self._probs).cpu().numpy()] if self._probs else []
        labels = (torch.cat(self._labels).cpu().numpy().tolist()
                  if self._labels else [])
        head_dim = 1 if self._binary else None
        return _epoch_metrics(probs, labels, total_loss, sum(self._sizes),
                              epoch, num_classes, head_dim)


def _labelled_class_counts(loader, num_classes):
    """Count training classes from the labels a loader's dataset already holds.

    Reads a ``labels`` or ``targets`` attribute, through any chain of
    ``Subset`` wrappers, so no image is decoded and no batch is drawn.

    :param loader: training DataLoader.
    :param num_classes: number of output classes.
    :returns: ``LongTensor`` of per-class counts, or ``None`` when the dataset
        carries no label attribute.
    """
    dataset = getattr(loader, 'dataset', None)
    indices = None
    while isinstance(dataset, Subset):
        positions = list(dataset.indices)
        indices = positions if indices is None else [positions[i] for i in indices]
        dataset = dataset.dataset
    labels = getattr(dataset, 'labels', None)
    if labels is None:
        labels = getattr(dataset, 'targets', None)
    if labels is None:
        return None
    labels = np.asarray(
        labels.detach().cpu().numpy() if torch.is_tensor(labels) else labels)
    if labels.ndim == 2:
        labels = labels.argmax(axis=1)
    labels = labels.reshape(-1).astype(int)
    if indices is not None:
        labels = labels[np.asarray(indices, dtype=int)]
    counts = np.bincount(labels[(labels >= 0) & (labels < num_classes)],
                         minlength=num_classes)[:num_classes]
    return torch.as_tensor(counts, dtype=torch.long)


def test_model_core(model, loader, loader_name, epoch, loss_type):
    """
    Core test loop over ``loader``, compatible with binary & multiclass.

    :param model: PyTorch classifier. Mutated in place: left in ``eval`` mode
        and moved to CUDA whenever one is visible.
    :param loader: DataLoader yielding ``(data, target, filenames)`` — a
        two-item batch raises. The third item is copied into the frame
        verbatim, so a tensor of ids stays a tensor rather than becoming a
        path. An empty loader takes the binary branch whatever the head is:
        ``num_classes`` 2, ``accuracy`` NaN, ``loss`` 0.0 and a
        ``class_1_probability`` column.
    :param epoch: Recorded as ``int(epoch)`` and used for nothing else, so
        ``2.7`` lands as ``2`` and ``None`` raises ``TypeError``.
    :param loader_name: Accepted and ignored; no line of the body reads it.
    :param loss_type: Accepted and ignored. The loss is always
        :func:`spacr.utils.calculate_loss` with ``prefer_focal=True``
        (gamma 2.0, alpha 1.0), so the reported ``loss`` is a focal loss and
        is not on the same scale as the train/validation loss that
        ``loss_type`` selected — for the same logits it read 0.49 where plain
        cross-entropy read 0.95.
    :returns: the 4-tuple ``(metrics, probs, labels, results_df)``. ``metrics``
        is the summary dict, with ``loss``, ``epoch`` and ``Accuracy`` added.
        ``probs`` is shape ``(N,)`` for a single-logit head and ``(N, C)``
        otherwise. ``labels`` is the list of true class ids. ``results_df``
        holds one row per image with ``filename``, ``true_label``,
        ``predicted_label`` and either ``class_1_probability`` (single-logit
        head) or one ``prob_class_<k>`` column per class.
        ``predicted_label`` thresholds a single-logit head at 0.5, not at the
        ``optimal_threshold`` the metrics report.
    :raises ValueError: when a batch does not unpack into three items.
    """
    from .utils import calculate_loss

    device, note = pick_device(what="this stage")
    if note:
        print(note)
    model.eval().to(device)

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    probs_rows = []
    filenames = []

    with torch.no_grad():
        for data, target, batch_filenames in loader:
            data = _prepare_batch(loader, data, batch_filenames, device)
            target = target.to(device)

            logits = _governed_logits(model, data, device)
            batch_size = data.size(0)
            loss = calculate_loss(logits, target, prefer_focal=True)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            y_true = _to_numpy_labels(target)
            all_labels.extend(y_true)
            filenames.extend(list(batch_filenames))

            if logits.ndim == 1 or logits.size(-1) == 1:
                probs = torch.sigmoid(logits.view(-1)).detach().cpu().numpy()
                probs_rows.append(probs.reshape(-1, 1))
            else:
                probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
                probs_rows.append(probs)

    mean_loss = total_loss / max(1, total_samples)
    y_true = np.asarray(all_labels, dtype=int)
    prob_mat = np.vstack(probs_rows) if probs_rows else np.empty((0, 1))
    C = prob_mat.shape[1]

    if C == 1:
        metrics = _binary_metrics(y_true, prob_mat.ravel())
    else:
        metrics = _multiclass_metrics(y_true, prob_mat)
    metrics["loss"] = float(mean_loss)
    metrics["epoch"] = int(epoch)
    metrics["Accuracy"] = metrics["accuracy"]
    if y_true.size:
        metrics["majority_class_accuracy"] = float(
            np.bincount(y_true).max() / y_true.size)

    df_dict = {
        "filename": filenames,
        "true_label": y_true.tolist(),
        "predicted_label": prob_mat.argmax(1).tolist() if C > 1 else (prob_mat.ravel() >= 0.5).astype(int).tolist(),
    }
    if C == 1:
        df_dict["class_1_probability"] = prob_mat.ravel().tolist()
    else:
        for k in range(C):
            df_dict[f"prob_class_{k}"] = prob_mat[:, k].tolist()

    results_df = pd.DataFrame(df_dict)

    return metrics, (prob_mat if C > 1 else prob_mat.ravel()), y_true.tolist(), results_df

def test_model_performance(loaders, model, loader_name_list, epoch, loss_type):
    """
    Evaluate ``model`` on a single loader and report the metrics as a frame.

    Thin wrapper around :func:`test_model_core`, kept for API compatibility.

    :param loaders: One DataLoader despite the plural name; passed straight
        through as the ``loader`` of :func:`test_model_core`.
    :param model: PyTorch classifier; the inner call leaves it in ``eval``
        mode on the evaluation device.
    :param loader_name_list: Forwarded to ``test_model_core``, which ignores
        it — no value of this changes the result.
    :param epoch: Copied into the summary row as ``int(epoch)``.
    :param loss_type: Forwarded and likewise ignored; the reported ``loss`` is
        the focal loss ``test_model_core`` always computes, not this one.
    :returns: ``(summary_metrics_dataframe, per_file_results_dataframe)`` — the
        first is the one-row frame of summary metrics, the second holds one row
        per image. ``per_class_accuracy`` and ``class_support`` are list-valued
        cells in that one row, which reach a CSV as their ``repr``.
    """
    data_dict, _, _, results_df = test_model_core(
        model=model,
        loader=loaders,
        loader_name=loader_name_list,
        epoch=epoch,
        loss_type=loss_type,
    )

    result_df = pd.DataFrame([data_dict])
    return result_df, results_df

#: Scalar metrics worth aggregating across folds. ``Accuracy`` is a duplicate
#: of ``accuracy`` and ``epoch``/``num_classes`` are bookkeeping, so neither
#: belongs in a spread statistic.
#:
#: ``f1_macro`` IS HERE BECAUSE THE OTHER FIVE ARE BINARY-SHAPED.
#: ``neg_accuracy``, ``pos_accuracy`` and ``optimal_threshold`` are NaN by
#: construction on a three-class run, so a cross-validation over three
#: classes would otherwise summarise accuracy, loss and prauc and nothing
#: about the classes at all. Anything NaN is dropped from the spread, so
#: the binary names cost nothing where they do not apply.
CV_METRIC_KEYS = ('accuracy', 'loss', 'prauc', 'f1_macro',
                  'neg_accuracy', 'pos_accuracy')

def cv_metric_keys(metrics) -> list:
    """Return the metric names to summarise across folds.

    The names in :data:`CV_METRIC_KEYS` that ``metrics`` contains, followed
    by every name starting with :data:`PER_CLASS_ACC_PREFIX`
    (``acc_class_<name>``), sorted. A run with three or more classes
    therefore also gets one accuracy per class.

    :param metrics: a collection of metric names (a per-epoch metrics dict or a
        fold DataFrame's columns), tested with ``in`` and iterated for
        per-class accuracy keys.
    """
    present = [key for key in CV_METRIC_KEYS if key in metrics]
    per_class = sorted(key for key in metrics
                       if str(key).startswith(PER_CLASS_ACC_PREFIX))
    return present + per_class


def resolve_class_balance_loss(loss_type, class_balance, num_classes):
    """Translate ``class_balance='weighted_loss'`` into a concrete loss type.

    The weighted losses already exist in :func:`spacr.utils.build_loss`; this
    only steers to them, so nothing about the loss maths changes here.

    :param loss_type: the loss the user asked for.
    :param class_balance: one of ``spacr.io.CLASS_BALANCE_MODES``.
    :param num_classes: size of the classifier head.
    :returns: ``(loss_type, message)`` — ``message`` is '' when nothing changed.
    """
    #: Losses that already correct for class frequency on their own.
    reweighting = ('ce_weighted', 'logit_adjust_ce', 'la_ce')

    if class_balance in ('weighted_sampler', 'sqrt_weighted_sampler'):
        if loss_type in reweighting:
            return loss_type, (
                f"WARNING: class_balance={class_balance!r} resamples the train "
                f"loader while loss_type={loss_type!r} also reweights by class "
                f"frequency - the two corrections compound. Pick one: either "
                f"class_balance='none' with this loss, or a frequency-neutral "
                f"loss such as 'cross_entropy' with this sampler.")
        return loss_type, ''
    if class_balance != 'weighted_loss':
        return loss_type, ''
    if int(num_classes) < 2:
        return loss_type, (
            "class_balance='weighted_loss' needs a 2+ class head; a single-logit "
            f"head keeps loss_type={loss_type!r}. Use focal_alpha to weight the "
            "positive class instead.")
    if loss_type == 'ce_weighted':
        return loss_type, ("class_balance='weighted_loss': loss_type is already "
                           "'ce_weighted' (inverse-frequency class weights)")
    return 'ce_weighted', (
        f"class_balance='weighted_loss': loss_type {loss_type!r} -> 'ce_weighted' "
        f"(inverse-frequency class weights from the train-split counts)")


def summarize_cv_metrics(fold_df, metric_keys=None):
    """Reduce per-fold metrics to mean plus the spread around it.

    The fold-to-fold standard deviation and range show how much each metric
    depends on the particular split, which a single split cannot show.

    :param fold_df: DataFrame with one row per fold.
    :param metric_keys: metric columns to summarise. Defaults to
        :func:`cv_metric_keys` of the columns present: the ``CV_METRIC_KEYS``
        columns plus any per-class accuracy columns.
    :returns: DataFrame indexed by metric with ``n_folds``, ``mean``, ``std``,
        ``min``, ``max``, ``range`` and ``cv_percent`` columns.
    """
    if metric_keys is None:
        metric_keys = cv_metric_keys(fold_df.columns)
    rows = []
    for key in metric_keys:
        vals = pd.to_numeric(fold_df[key], errors='coerce').dropna()
        if vals.empty:
            continue
        mean = float(vals.mean())
        std = float(vals.std(ddof=1)) if len(vals) > 1 else float('nan')
        rows.append({
            'metric': key,
            'n_folds': int(len(vals)),
            'mean': mean,
            'std': std,
            'min': float(vals.min()),
            'max': float(vals.max()),
            'range': float(vals.max() - vals.min()),
            'cv_percent': (abs(std / mean) * 100.0) if (mean and std == std) else float('nan'),
        })
    return pd.DataFrame(rows)


def _print_cv_report(fold_df, summary_df, k):
    """Print the per-fold table and the fold-to-fold spread."""
    print(f"\n=== Cross-validation results ({k} folds) ===")
    print(fold_df.to_string(index=False))
    print("\n--- Fold-to-fold spread ---")
    if summary_df.empty:
        print("  no numeric metrics were produced by any fold")
        return
    print(summary_df.to_string(index=False))
    acc = summary_df[summary_df['metric'] == 'accuracy']
    if not acc.empty:
        row = acc.iloc[0]
        print(f"\n  accuracy across folds: {row['mean']:.4f} +/- {row['std']:.4f} "
              f"(sd), range {row['min']:.4f}-{row['max']:.4f}")
        print("  A single train/val split reports one number from this range; "
              "the spread is how lucky that number could have been.")


_TRAIN_EVAL_SPLITS = ('random', 'leave_one_well_out', 'leave_one_plate_out')


class _PermutedLabels(torch.utils.data.Dataset):
    """A training set whose labels are replaced, for a shuffled-label control."""

    def __init__(self, dataset, labels):
        """Wrap ``dataset`` and give its samples ``labels`` in order."""
        self.dataset = dataset
        self.labels = [int(v) for v in labels]

    def __len__(self):
        """The number of samples of the wrapped set."""
        return len(self.labels)

    def __getitem__(self, index):
        """The wrapped ``(image, label, filename)`` with the replaced label."""
        image, _, name = self.dataset[index]
        return image, self.labels[index], name

    @property
    def filenames(self):
        """The source filename of every sample, as :func:`spacr.io.dataset_filenames` reads them."""
        from .io import dataset_filenames

        return dataset_filenames(self.dataset)


def _shuffled_train_loader(loader, rng, settings):
    """A copy of one fold's training loader with its labels permuted by ``rng``.

    The permutation is drawn over the training crops of the fold only, so the
    held-out crops keep their true labels; class balancing follows the
    permuted labels.
    """
    from .io import dataset_labels, make_class_balance_sampler

    labels = dataset_labels(loader.dataset)
    dataset = _PermutedLabels(loader.dataset, rng.permutation(np.asarray(labels)))
    sampler, _ = make_class_balance_sampler(dataset.labels, settings.get('class_balance', 'none'))
    workers = int(getattr(loader, 'num_workers', 0) or 0)
    shuffled = DataLoader(dataset, batch_size=getattr(loader, 'batch_size', settings['batch_size']),
                          shuffle=sampler is None, sampler=sampler, num_workers=workers,
                          pin_memory=bool(getattr(loader, 'pin_memory', False)),
                          persistent_workers=workers > 0)
    shuffled.crop_loading_policy = getattr(loader, 'crop_loading_policy', None)
    return shuffled


def _apply_train_eval_split(settings):
    """Turn ``train_eval_split`` into the cross-validation settings that make it.

    ``leave_one_well_out`` and ``leave_one_plate_out`` hold out one well or
    plate per fold (``cv_group_column``); ``random`` uses the stratified
    ``cross_validation_folds`` folds (5 when fewer than 2), grouped by
    ``cv_group_by``.

    :raises ValueError: for an unknown split or control, or with nested
        cross-validation.
    """
    from .ml import ML_EVAL_CONTROLS, _ml_eval_list

    split = str(settings.get('train_eval_split') or '')
    if split not in _TRAIN_EVAL_SPLITS:
        raise ValueError(f"train_eval_split must be 'none' or one of {_TRAIN_EVAL_SPLITS}, "
                         f'not {split!r}')
    unknown = [c for c in _ml_eval_list(settings.get('train_eval_controls'))
               if c not in ML_EVAL_CONTROLS]
    if unknown:
        raise ValueError(f'train_eval_controls must name {ML_EVAL_CONTROLS}, not {unknown}')
    if int(settings.get('nested_cv_inner_folds', 0) or 0):
        raise ValueError('train_eval_split cannot be combined with nested_cv_inner_folds; '
                         'set nested_cv_inner_folds to 0.')
    settings['cross_validation_enabled'] = True
    folds = int(settings.get('cross_validation_folds', 0) or 0)
    settings['cross_validation_folds'] = folds if folds >= 2 else 5
    settings['cv_group_column'] = {'leave_one_well_out': 'well',
                                   'leave_one_plate_out': 'plate'}.get(split, '')


def _held_out_rows(name, role, run, classes, predicted=None):
    """The pooled row and one row per fold of one set of out-of-fold predictions.

    ``predicted`` names one class index to predict for every crop (the
    majority control); otherwise each crop takes its most probable class.
    """
    from .ml import classifier_metrics

    labels = np.asarray(run['labels'], dtype=int)
    scores = np.concatenate(run['probabilities'], axis=0)
    if predicted is None:
        predicted = scores.argmax(axis=1)
    else:
        scores = np.zeros_like(scores)
        scores[:, predicted] = 1.0
        predicted = np.full(len(labels), predicted)
    truth = np.asarray(classes, dtype=object)[labels]
    guess = np.asarray(classes, dtype=object)[predicted]
    folds = np.asarray(run['folds'], dtype=object)
    out = [{**classifier_metrics(truth, guess, classes, name, scores),
            'role': role, 'fold': 'pooled'}]
    for fold in dict.fromkeys(folds):
        at = folds == fold
        out.append({**classifier_metrics(truth[at], guess[at], classes, name, scores[at]),
                    'role': role, 'fold': str(fold)})
    return out


def _held_out_metrics_table(settings, runs):
    """The ``ml_eval`` metrics table of a CNN evaluated on held-out folds.

    :param settings: the train settings (``train_eval_split``,
        ``train_eval_controls``, ``model_type`` and the class names).
    :param runs: ``{'model': collected, 'shuffled': [collected, ...]}``,
        where each collected run holds the out-of-fold ``labels``,
        ``probabilities`` and ``folds`` of :func:`_cross_validate_model`.
    :returns: the rows of :func:`spacr.ml.classifier_metrics` with ``role``,
        ``model`` and ``fold`` first, as :func:`spacr.ml.evaluate_classifier`
        writes them.
    """
    from .ml import _ml_eval_list

    classes = list(_class_folder_names(settings))
    controls = _ml_eval_list(settings.get('train_eval_controls'))
    rows = []

    model = runs['model']
    rows += _held_out_rows(f"{settings['model_type']}, {settings['train_eval_split']}", 'model',
                           model, classes)
    if 'majority' in controls:
        majority = int(np.bincount(np.asarray(model['labels'], dtype=int),
                                   minlength=len(classes)).argmax())
        rows += _held_out_rows(f'control: majority class ({classes[majority]})', 'control',
                               model, classes, predicted=majority)
    if 'shuffled' in controls and runs.get('shuffled'):
        repeated = pd.DataFrame([row for run in runs['shuffled']
                                 for row in _held_out_rows('shuffled', 'control', run, classes)])
        numeric = repeated.select_dtypes(include=[np.number]).columns
        for fold, table in repeated.groupby('fold', sort=False):
            rows.append({'model': 'control: shuffled training labels '
                                  f"(mean of {len(runs['shuffled'])})",
                         **table[numeric].mean().to_dict(), 'role': 'control', 'fold': fold})
    out = pd.DataFrame(rows)
    lead = ['role', 'model', 'fold']
    return out[lead + [c for c in out.columns if c not in lead]]


def _held_out_evaluation(settings, num_classes, model_run):
    """Run the controls of ``train_eval_split`` and write ``<dst>/ml_eval/metrics.csv``.

    The shuffled-label control repeats the whole cross-validation
    ``train_eval_shuffle_repeats`` times, each in its own
    ``shuffled_seed_<seed>`` folder, with the training labels of every fold
    permuted by seeds ``train_eval_shuffle_seed``, +1, ...

    :returns: the path of the metrics table.
    """
    from .ml import _ml_eval_list
    from .tabular import write_table

    runs = {'model': model_run, 'shuffled': []}
    if 'shuffled' in _ml_eval_list(settings.get('train_eval_controls')):
        seed = int(settings.get('train_eval_shuffle_seed') or 0)
        for s in range(seed, seed + int(settings.get('train_eval_shuffle_repeats') or 1)):
            control = dict(settings)
            control['dst'] = os.path.join(settings['dst'], f'shuffled_seed_{s}')
            os.makedirs(control['dst'], exist_ok=True)
            print(f"\nShuffled-label control, seed {s}")
            run = {}
            _cross_validate_model(control, num_classes, shuffle_seed=s, collect=run)
            if run:
                runs['shuffled'].append(run)
    table = _held_out_metrics_table(settings, runs)
    folder = os.path.join(settings['dst'], 'ml_eval')
    os.makedirs(folder, exist_ok=True)
    path = write_table(table, os.path.join(folder, 'metrics.csv'), canonicalise=False)
    pooled = table[table['fold'] == 'pooled']
    print(f"Held-out evaluation ({settings['train_eval_split']}):\n"
          + pooled[['model', 'n', 'accuracy', 'balanced_accuracy', 'f1_macro',
                    'auroc']].round(3).to_string(index=False))
    settings['ml_eval_metrics_path'] = str(path)
    return path


def _cross_validate_model(settings, num_classes, shuffle_seed=None, collect=None):
    """Run k-fold cross-validation and report per-fold metrics plus their spread.

    Each fold trains a fresh model on its own train split and is scored on the
    held-out fold, which is never resampled. Folds are group-aware by default
    (see ``cv_group_by``), so crops from one well cannot appear on both sides.
    With ``cv_group_column`` set, there is one fold per value of that metadata
    column instead (leave one compound out, for example), read from the crop
    names or, by well, from ``well_metadata_path``. ``cv_exclude_batch_column``
    removes from each fold's training data every batch (plate, imaging week)
    that its held-out data comes from. The out-of-fold predictions are also
    scored per well and, with ``prediction_treatment_column``, per treatment.

    :param settings: the canonicalised train/test settings dict.
    :param num_classes: size of the classifier head.
    :param shuffle_seed: when given, every fold trains on its training
        labels permuted with one generator seeded here, fold after fold (the
        shuffled-label control of ``train_eval_split``).
    :param collect: a dict that receives the out-of-fold ``labels``,
        ``probabilities`` (one array per fold) and ``folds`` (the held-out
        value, or the fold number, per crop).
    :returns: path to the written per-fold CSV, or None if no fold trained.
    """
    from sklearn.metrics import log_loss

    from .classifier_evaluation import (
        audit_cv_folds,
        audit_split_leakage,
        evaluate_predictions,
        nested_group_folds,
        normalize_probabilities,
        write_evaluation_bundle,
    )
    from .io import (
        dataset_filenames,
        dataset_labels,
        generate_cv_loaders,
        make_class_balance_sampler,
    )
    from .utils import augment_dataset

    src = settings['src']
    dst = settings['dst']
    k = int(settings.get('cross_validation_folds', 0) or 0)
    if settings.get('resume_checkpoint'):
        raise ValueError(
            "resume_checkpoint cannot be shared across cross-validation folds; "
            "resume an individual fold directly or start a fresh k-fold run.")

    crop_loading_policy = initialization_policy(_classifier_model_input(settings, 'custom_model_path'))

    fold_loaders, info = generate_cv_loaders(
        src,
        n_splits=k,
        mode='train',
        image_size=settings['image_size'],
        batch_size=settings['batch_size'],
        classes=_class_folder_names(settings),
        n_jobs=settings['n_jobs'],
        pin_memory=settings['pin_memory'],
        preload_threads=settings.get('preload_threads', 32),
        normalize=settings['normalize'],
        channels=settings['train_channels'],
        augment=settings['augment'],
        verbose=settings['verbose'],
        group_by=settings.get('cv_group_by', 'well'),
        class_balance=settings.get('class_balance', 'none'),
        seed=settings.get('random_seed', 42),
        crop_loading_policy=crop_loading_policy,
        group_column=settings.get('cv_group_column') or None,
        metadata_path=settings.get('well_metadata_path') or None,
        batch_column=settings.get('cv_exclude_batch_column') or None,
    )
    if info.get('group_column'):
        k = len(fold_loaders)
    cv_partition_audit = audit_cv_folds(
        dataset_filenames(info['dataset']),
        info['folds'],
        labels=info['labels'],
        group_by=settings.get('cv_group_by', 'well'),
        hash_content=settings.get('leakage_hash_content', True),
        require_identity=settings.get('leakage_require_identity', True),
        raise_on_leakage=settings.get('evaluation_fail_on_leakage', True),
    )
    if not cv_partition_audit.passed:
        print(
            "WARNING: full CV partition leakage audit failed: "
            f"{cv_partition_audit.critical_levels}"
        )

    nested_inner = int(settings.get('nested_cv_inner_folds', 0) or 0)
    if nested_inner < 0 or nested_inner == 1:
        raise ValueError(
            f"nested_cv_inner_folds={nested_inner} is not valid; use 0 for "
            "ordinary grouped CV or at least 2 inner folds.")
    nested_layout = None
    if nested_inner >= 2 and (info.get('group_column')
                              or info.get('batch_column')):
        raise ValueError(
            "nested_cv_inner_folds cannot be combined with cv_group_column or "
            "cv_exclude_batch_column: the inner folds are drawn from "
            "cross_validation_folds over the whole dataset, not from the "
            "folds those settings build. Set nested_cv_inner_folds to 0.")
    if nested_inner >= 2 and shuffle_seed is not None:
        raise ValueError("the shuffled-label control cannot run with nested_cv_inner_folds")
    if nested_inner >= 2:
        nested_layout = nested_group_folds(
            info['labels'],
            outer_splits=k,
            inner_splits=nested_inner,
            groups=info.get('groups'),
            seed=settings.get('random_seed', 42),
        )
        print(
            f"Nested CV enabled: {k} untouched outer folds x "
            f"{nested_inner} inner training folds."
        )

    def _fit_one(train_loader, validation_loader, destination):
        """Train one fold model with a validation set not used for final scoring."""
        return train_model(
            src=src,
            dst=destination,
            model_type=settings['model_type'],
            train_loaders=train_loader,
            epochs=settings['epochs'],
            learning_rate=settings['learning_rate'],
            init_weights=settings['init_weights'],
            weight_decay=settings['weight_decay'],
            amsgrad=settings['amsgrad'],
            optimizer_type=settings['optimizer_type'],
            use_checkpoint=settings['use_checkpoint'],
            dropout_rate=settings['dropout_rate'],
            n_jobs=settings['n_jobs'],
            val_loaders=validation_loader,
            test_loaders=None,
            intermedeate_save=settings['intermedeate_save'],
            schedule=settings['schedule'],
            loss_type=settings['loss_type'],
            label_smoothing=settings.get('label_smoothing', 0.1),
            focal_gamma=settings.get('focal_gamma', 2.0),
            focal_alpha=settings.get('focal_alpha'),
            logit_adjust_tau=settings.get('logit_adjust_tau', 1.0),
            gradient_accumulation=int(
                settings['gradient_accumulation_steps']) > 1,
            gradient_accumulation_steps=settings[
                'gradient_accumulation_steps'],
            channels=settings['train_channels'],
            num_classes=num_classes,
            image_size=settings.get('image_size', 224),
            plot=settings.get('plot', False),
            tensorboard=settings.get('tensorboard', True),
            early_stopping_patience=settings.get(
                'early_stopping_patience', 0),
            custom_model_path=_classifier_model_input(settings, 'custom_model_path') or None,
            preprocessing={
                'crop_loading_policy': crop_loading_policy,
                'image_size': settings.get('image_size', 224),
                'normalize': settings.get('normalize', True),
                'channels': settings.get('train_channels'),
                'augment': settings.get('augment', False),
            },
            classes=_class_folder_names(settings),
        )

    def _metrics_for_probabilities(labels, probabilities):
        """Compute legacy fold metrics for an ensemble probability matrix."""
        labels = np.asarray(labels, dtype=int)
        normalized = normalize_probabilities(
            probabilities, n_classes=num_classes,
        )
        if num_classes == 2:
            metrics = _binary_metrics(labels, normalized[:, 1])
        else:
            metrics = _multiclass_metrics(labels, normalized)
        metrics['loss'] = float(log_loss(
            labels, normalized, labels=np.arange(num_classes),
        ))
        return metrics

    def _inner_loader(indices, *, training):
        """Build one inner loader from global indexes into the base dataset."""
        dataset = Subset(info['dataset'], list(indices))
        if training and settings.get('augment'):
            dataset = augment_dataset(
                dataset,
                is_grayscale=(len(settings.get('train_channels') or []) == 1),
            )
        sampler = None
        if training:
            sampler, _ = make_class_balance_sampler(
                dataset_labels(dataset),
                settings.get('class_balance', 'none'),
            )
        workers = max(0, int(settings.get('n_jobs', 0) or 0))
        if workers:
            from .resource_log import _guard_workers, _loader_unit_bytes
            workers = _guard_workers('classify', workers, _loader_unit_bytes(
                settings['batch_size'], settings.get('image_size'),
                settings.get('train_channels') or 3), settings=settings)
        return DataLoader(
            dataset,
            batch_size=settings['batch_size'],
            shuffle=bool(training and sampler is None),
            sampler=sampler,
            num_workers=workers,
            pin_memory=settings['pin_memory'],
            persistent_workers=(workers > 0),
            generator=torch_generator(stream='inner_cv'),
            worker_init_fn=seed_worker if workers > 0 else None,
        )

    rows = []
    oof_probabilities = []
    oof_labels = []
    oof_paths = []
    oof_folds = []
    leakage_reports = [cv_partition_audit]
    ledger = RunLedger('cross_validation')
    shuffle_rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    for i, (train_loader, val_loader) in enumerate(fold_loaders, start=1):
        fold_dst = os.path.join(dst, f'fold_{i}')
        os.makedirs(fold_dst, exist_ok=True)
        print(f"\n--- Fold {i}/{k} ---")
        train_paths = dataset_filenames(train_loader.dataset)
        validation_paths = dataset_filenames(val_loader.dataset)
        outer_leakage = audit_split_leakage(
            train_paths,
            validation_paths,
            group_by=settings.get('cv_group_by', 'well'),
            raise_on_leakage=settings.get(
                'evaluation_fail_on_leakage', True),
            split_name=f'outer_{i}',
            hash_content=False,
            require_identity=settings.get('leakage_require_identity', True),
        )
        leakage_reports.append(outer_leakage)
        if not outer_leakage.passed:
            print(
                f"WARNING: outer fold {i} leakage: "
                f"{outer_leakage.critical_levels}"
            )

        fold_model_path = None
        if shuffle_rng is not None:
            train_loader = _shuffled_train_loader(train_loader, shuffle_rng, settings)
        if nested_layout is None:
            model, fold_model_path = _fit_one(
                train_loader, val_loader, fold_dst,
            )
            if model is None:
                ledger.record_failure(
                    f'fold_{i}', stage='train',
                    exc=(
                        f"model_type {settings['model_type']!r} "
                        "could not be built"
                    ),
                )
                print(
                    f"Fold {i}: model_type "
                    f"{settings['model_type']!r} could not be built; "
                    "fold skipped."
                )
                continue
            metrics, payload = evaluate_model_performance(
                model,
                val_loader,
                epoch=1,
                loss_type='ce' if num_classes >= 2 else 'bce',
                num_classes=num_classes,
            )
            fold_probabilities = np.asarray(payload[0], dtype=float)
            fold_labels = np.asarray(payload[1], dtype=int)
        else:
            outer = nested_layout[i - 1]
            member_probabilities = []
            fold_labels = None
            for inner_index, (
                inner_train_indices,
                inner_validation_indices,
            ) in enumerate(outer['inner'], start=1):
                inner_train = _inner_loader(
                    inner_train_indices, training=True,
                )
                inner_validation = _inner_loader(
                    inner_validation_indices, training=False,
                )
                inner_leakage = audit_split_leakage(
                    dataset_filenames(inner_train.dataset),
                    dataset_filenames(inner_validation.dataset),
                    group_by=settings.get('cv_group_by', 'well'),
                    raise_on_leakage=settings.get(
                        'evaluation_fail_on_leakage', True),
                    split_name=f'outer_{i}_inner_{inner_index}',
                    hash_content=False,
                    require_identity=settings.get(
                        'leakage_require_identity', True),
                )
                leakage_reports.append(inner_leakage)
                inner_dst = os.path.join(
                    fold_dst, f'inner_{inner_index}',
                )
                os.makedirs(inner_dst, exist_ok=True)
                print(
                    f"  Inner fold {inner_index}/{nested_inner}: "
                    f"train={len(inner_train.dataset)}, "
                    f"validation={len(inner_validation.dataset)}"
                )
                model, _inner_model_path = _fit_one(
                    inner_train, inner_validation, inner_dst,
                )
                if model is None:
                    ledger.record_failure(
                        f'fold_{i}_inner_{inner_index}',
                        stage='train',
                        exc="inner model could not be built",
                    )
                    continue
                _inner_metrics, payload = evaluate_model_performance(
                    model,
                    val_loader,
                    epoch=1,
                    loss_type='ce' if num_classes >= 2 else 'bce',
                    num_classes=num_classes,
                )
                current_probabilities = np.asarray(
                    payload[0], dtype=float,
                )
                current_labels = np.asarray(payload[1], dtype=int)
                if fold_labels is None:
                    fold_labels = current_labels
                elif not np.array_equal(fold_labels, current_labels):
                    raise RuntimeError(
                        f"Outer fold {i} labels changed between inner "
                        "ensemble members."
                    )
                member_probabilities.append(current_probabilities)
            if not member_probabilities:
                ledger.record_failure(
                    f'fold_{i}', stage='train',
                    exc="every inner model failed",
                )
                print(f"Fold {i}: every inner model failed; fold skipped.")
                continue
            fold_probabilities = np.mean(
                np.stack(member_probabilities, axis=0),
                axis=0,
            )
            metrics = _metrics_for_probabilities(
                fold_labels, fold_probabilities,
            )

        if len(validation_paths) != len(fold_labels):
            raise RuntimeError(
                f"Fold {i} produced {len(fold_labels)} labels for "
                f"{len(validation_paths)} validation paths."
            )
        row = {'fold': i,
               'n_train': len(train_loader.dataset),
               'n_val': len(val_loader.dataset)}
        if fold_model_path:
            row['model_path'] = str(fold_model_path)
        attach_per_class_columns(metrics, settings.get('classes'))
        for key in cv_metric_keys(metrics):
            row[key] = metrics[key]
        rows.append(row)
        oof_probabilities.append(fold_probabilities)
        oof_labels.extend(fold_labels.tolist())
        oof_paths.extend(validation_paths)
        oof_folds.extend([i] * len(fold_labels))
        if collect is not None:
            held = info.get('held_out')
            collect.setdefault('labels', []).extend(fold_labels.tolist())
            collect.setdefault('probabilities', []).append(fold_probabilities)
            collect.setdefault('folds', []).extend(
                [held[i - 1] if held is not None else f'fold{i}'] * len(fold_labels))
        ledger.record_success(f'fold_{i}', stage='train')

    if not rows:
        ledger.finalize()
        print("Cross-validation produced no fold results.")
        return None

    _flowview_advance("evaluation")
    fold_df = pd.DataFrame(rows)
    summary_df = summarize_cv_metrics(fold_df)
    _print_cv_report(fold_df, summary_df, k)

    time_now = datetime.date.today().strftime('%y%m%d')
    stem = f"{settings['model_type']}_time_{time_now}_cv{k}"
    folds_loc = os.path.join(dst, f"{stem}_per_fold.csv")
    summary_loc = os.path.join(dst, f"{stem}_spread.csv")
    split_loc = os.path.join(dst, f"{stem}_fold_composition.csv")
    fold_df.to_csv(folds_loc, index=False)
    summary_df.to_csv(summary_loc, index=False)
    info['fold_table'].to_csv(split_loc, index=False)
    _score_oof_predictions(settings, os.path.join(dst, stem),
                           oof_probabilities, oof_labels, oof_paths,
                           num_classes)
    if settings.get('classifier_evaluation', True):
        probabilities = np.concatenate(oof_probabilities, axis=0)
        calibration_method = settings.get(
            'evaluation_calibration', 'temperature',
        )
        if len(set(oof_folds)) < 2 and calibration_method == 'temperature':
            print(
                "Warning: fewer than two successful outer folds remain; "
                "temperature calibration is disabled."
            )
            calibration_method = 'none'
        evaluation = evaluate_predictions(
            oof_labels,
            probabilities,
            oof_paths,
            classes=_class_folder_names(settings),
            fold_ids=oof_folds,
            calibration_method=calibration_method,
            calibration_bins=settings.get('evaluation_bins', 10),
        )
        evaluation_manifest = write_evaluation_bundle(
            os.path.join(dst, 'evaluation'),
            evaluation,
            leakage_reports=leakage_reports,
        )
        settings['classifier_evaluation_path'] = str(evaluation_manifest)
        print(f"Classifier evaluation: {evaluation_manifest}")
    model_rows = fold_df[
        fold_df.get('model_path', pd.Series(index=fold_df.index,
                                            dtype=object)).notna()
    ]
    if not model_rows.empty:
        if 'accuracy' in model_rows:
            best_row = model_rows.loc[
                pd.to_numeric(model_rows['accuracy'],
                              errors='coerce').idxmax()]
        elif 'loss' in model_rows:
            best_row = model_rows.loc[
                pd.to_numeric(model_rows['loss'], errors='coerce').idxmin()]
        else:
            best_row = model_rows.iloc[0]
        settings['cv_best_model_path'] = str(best_row['model_path'])
        print(f"Best fold model:   {settings['cv_best_model_path']}")
    settings['cv_results_path'] = folds_loc
    print(f"\nPer-fold metrics: {folds_loc}")
    print(f"Fold spread:      {summary_loc}")
    print(f"Fold composition: {split_loc}")
    ledger.finalize(artifact=folds_loc, threshold=0.5)
    return folds_loc


def _score_oof_predictions(settings, stem, probabilities, labels, paths,
                           num_classes):
    """Write per-well and per-treatment scores of the out-of-fold predictions.

    Each well's class probabilities are the mean over its held-out crops and
    each treatment's the mean over its wells; the predicted class is the most
    probable one and ``correct`` compares it with the most common true label.

    :param settings: reads ``prediction_treatment_column``,
        ``well_metadata_path`` and the class folder names.
    :param stem: path prefix for ``<stem>_per_well.csv`` and
        ``<stem>_per_treatment.csv``.
    :param probabilities: per-fold probability arrays, in fold order.
    :param labels: true labels, aligned with the concatenated arrays.
    :param paths: crop paths, aligned likewise.
    :param num_classes: head size.
    :returns: the dict of written paths, or ``None`` when the crop names
        carry no well.
    """
    from .classifier_evaluation import (
        _crop_well_keys, _write_prediction_scores, normalize_probabilities,
    )

    try:
        wells = _crop_well_keys(paths, 'out-of-fold predictions')
    except ValueError as exc:
        print(f"Per-well scores skipped: {exc}")
        return None
    matrix = normalize_probabilities(np.concatenate(probabilities, axis=0),
                                     n_classes=max(2, int(num_classes)))
    classes = list(_class_folder_names(settings) or [])
    scores = _write_prediction_scores(
        stem, matrix, matrix.argmax(axis=1), wells,
        classes=classes if len(classes) == matrix.shape[1] else None,
        treatment_setting=settings.get('prediction_treatment_column'),
        metadata_path=settings.get('well_metadata_path'),
        labels=labels)
    print(f"Per-well scores:  {scores['per_well']}")
    if scores['per_treatment']:
        print(f"Per-treatment scores: {scores['per_treatment']} "
              f"(accuracy {scores['treatment_accuracy']:.3f})")
    return scores


def _legacy_contract(settings, crop_loading_policy, loader=None):
    """The full preprocessing record of a run, for its checkpoint.

    A fixed-scale run takes its record from the loader. A legacy run decodes
    8-bit crops, centre-crops them to ``image_size`` and, with ``normalize``,
    maps [0, 1] to [-1, 1].

    :param settings: the classifier settings.
    :param crop_loading_policy: the decoding policy of the loaders.
    :param loader: the training loader, read for its contract and crops.
    :returns: the preprocessing mapping.
    """
    contract = getattr(loader, 'preprocessing_contract', None)
    if contract:
        return dict(contract)
    from .io import _resolve_channel_indices

    normalize = bool(settings.get('normalize', True))
    channels = _resolve_channel_indices(settings.get('train_channels'), verbose=False)
    record = {
        'contract_version': _CONTRACT_VERSION,
        'crop_loading_policy': crop_loading_policy,
        'crop_scaling': 'legacy',
        'image_size': int(settings.get('image_size', 224)),
        'resize': 'center_crop',
        'interpolation': None,
        'normalize': normalize,
        'mean': [0.5, 0.5, 0.5] if normalize else None,
        'std': [0.5, 0.5, 0.5] if normalize else None,
        'channels': settings.get('train_channels'),
        'selected_channels': list(channels),
        'augment': bool(settings.get('augment', False)),
    }
    record.update(_crop_folder_facts(loader))
    return record


def _crop_folder_facts(loader):
    """Crop format, intensity, size and mask mode of a loader's first crop.

    :param loader: a loader whose dataset lists its files, or None.
    :returns: the facts found, possibly none.
    """
    if loader is None:
        return {}
    try:
        from .io import dataset_filenames
        from .crops import crop_format_for_png, read_crop_folder_marker
        names = dataset_filenames(loader.dataset)
        if not names:
            return {}
        first = names[0]
        fmt = crop_format_for_png(first)
        with Image.open(first) as image:
            size = list(image.size)
        facts = {'crop_format': int(fmt),
                 'crop_intensity': 'raw' if int(fmt) == 4 else 'stretched',
                 'crop_size': size}
        marker = read_crop_folder_marker(os.path.dirname(os.path.abspath(first))) or {}
        if marker.get('mask_mode'):
            facts['mask_mode'] = marker['mask_mode']
        if marker.get('flat_field_sha256'):
            facts['flat_field_sha256'] = marker['flat_field_sha256']
        return facts
    except Exception:
        return {}


def _check_holdout_plate(src, holdout_plate):
    """Refuse to train on a dataset whose ``train/`` holds crops of a held-out plate.

    :param src: the dataset root.
    :param holdout_plate: the ``holdout_plate`` setting: one plate or several.
    :raises ValueError: when a named plate has crops in ``train/``.
    """
    from .classifier_evaluation import dataset_split_paths, split_group_values
    from .io import _held_out_plates

    held = _held_out_plates(holdout_plate)
    _level, plates = split_group_values(
        group_by='plate', paths=dataset_split_paths(src, 'train'), table='training dataset')
    present = sorted(held & set(map(str, plates)))
    if present:
        raise ValueError(
            f"holdout_plate names {present}, and {os.path.join(str(src), 'train')} holds crops of "
            "these plates. Set generate_training_dataset to True, which puts the plates in test/, "
            "or remove holdout_plate.")


def train_test_model(settings):
    """Train a vision classifier on a spacr training dataset and/or evaluate it on the held-out ``test/`` split.

    Given a dataset folder ``src`` laid out as ``train/<class>/*.png`` and
    ``test/<class>/*.png`` (as produced by
    :func:`spacr.io.generate_dataset`), this function optionally trains a
    torchvision-style model (``model_type``), then optionally scores the
    test split and copies misclassified images into a review folder.
    Best-checkpoint selection is automatic when ``train=False`` and
    ``test=True``.

    :param settings: Settings dict, canonicalized via
        :func:`spacr.settings.get_train_test_model_settings`. Key entries:

        - ``src`` — dataset root containing ``train/`` and ``test/``.
        - ``model_type`` — e.g. ``'maxvit_t'``, ``'resnet50'``.
        - ``classes`` — list of class names, must match subfolder names.
        - ``epochs``, ``batch_size``, ``learning_rate``, ``weight_decay``.
        - ``image_size``, ``train_channels`` (e.g. ``['r','g','b']``),
          ``normalize`` (``[low, high]`` percentiles).
        - ``val_split`` — fraction pulled from ``train/`` for validation.
        - ``loss_type`` — ``'auto'``, ``'cross_entropy'``,
          ``'binary_cross_entropy_with_logits'``.
        - ``train`` / ``test`` — flip the two halves of the pipeline.
        - ``cross_validation_enabled`` / ``cross_validation_folds`` — train
          with k-fold cross-validation over ``train/`` instead of a single
          validation split (enabling it with fewer than 2 folds uses 5, and
          1 fold falls back to the single split); ``cv_group_by`` names the
          grouping level used for the folds and the leakage audits.
        - ``cv_group_column`` / ``well_metadata_path`` — with
          cross-validation on, hold out one value of a metadata column per
          fold (one compound, say) instead of ``cross_validation_folds``
          stratified folds; columns other than plate, well and field are
          read by well from the plate-map table.
        - ``cv_exclude_batch_column`` — with cross-validation on, train each
          fold without the batches (plates, imaging weeks) of its held-out
          samples; with a compound ``cv_group_column`` this is the
          not-same-compound-or-batch rule.
        - ``train_eval_split`` (alpha) -- ``leave_one_well_out``,
          ``leave_one_plate_out`` or ``random``: train with
          cross-validation on those held-out folds and write
          ``<dst>/ml_eval/metrics.csv``, the table of
          :func:`spacr.ml.evaluate_classifier` (accuracy, balanced
          accuracy, macro F1, AUROC and per-class precision and recall,
          pooled and per fold) with the controls of
          ``train_eval_controls``: ``majority`` (always the commonest
          class) and ``shuffled`` (the whole cross-validation again on
          training labels permuted within each fold,
          ``train_eval_shuffle_repeats`` times from seed
          ``train_eval_shuffle_seed``, averaged). ``none`` keeps the
          split above.
        - ``augment``, ``dropout_rate``, ``optimizer_type``,
          ``early_stopping_patience``, ``n_jobs``, ``pin_memory``.

    :returns: When ``train=True``, the path to the saved best model — or, in
        cross-validation mode, the path to the per-fold metrics CSV, since
        there is no single model; ``None`` if ``model_type`` could not be
        built. When ``train=False`` and ``test=True``, the path to the
        test-result CSV.
    :raises ValueError: if ``settings['classes']`` is missing or empty.

    Example:
        .. code-block:: python

            from spacr.deep_spacr import train_test_model
            settings = {
                'src': '/data/dataset_v1',
                'model_type': 'maxvit_t', 'classes': ['neg', 'pos'],
                'epochs': 25, 'batch_size': 32, 'learning_rate': 1e-4,
                'image_size': 224, 'train_channels': ['r','g','b'],
                'train': True, 'test': True,
            }
            model_path = train_test_model(settings)

    See Also:
        :func:`spacr.deep_spacr.deep_spacr` — full end-to-end training +
        activation-map pipeline.
        :func:`spacr.io.generate_dataset` — build the ``train/``/``test/``
        folder tree.
    """
    from .io import _copy_misclassified
    from .utils import pick_best_model, save_settings
    from .io import generate_loaders, CLASS_BALANCE_MODES
    from .settings import get_train_test_model_settings

    _flowview_advance("dataset")
    settings = get_train_test_model_settings(settings)

    seed_everything(resolve_seed(settings),
                    deterministic=bool(settings.get('deterministic', False)))

    _empty_device_cache()
    gc.collect()

    src = settings['src']

    channels_str = ''.join(settings['train_channels'])
    if settings.get('control_shuffled_labels'):
        channels_str += '_shuffled_labels'
    dst = os.path.join(src, 'model', settings['model_type'], channels_str,
                       str(f"epochs_{settings['epochs']}"))
    os.makedirs(dst, exist_ok=True)
    settings['dst'] = dst

    num_classes = len(_class_folder_names(settings))
    if num_classes <= 0:
        raise ValueError(
            "No classes provided: neither class_folder_names nor "
            "classes names any. Training needs one folder name per "
            "class, in label order.")

    if settings.get('leakage_audit_train_test', True):
        from .classifier_evaluation import (
            audit_dataset_splits, write_leakage_audit,
        )
        train_dir = os.path.join(src, 'train')
        test_dir = os.path.join(src, 'test')
        if os.path.isdir(train_dir) and os.path.isdir(test_dir):
            dataset_audit = audit_dataset_splits(
                src,
                group_by=settings.get('cv_group_by', 'well'),
                hash_content=settings.get('leakage_hash_content', True),
                require_identity=settings.get(
                    'leakage_require_identity', True),
                raise_on_leakage=settings.get(
                    'evaluation_fail_on_leakage', True),
            )
            audit_path = write_leakage_audit(
                os.path.join(dst, 'train_test_leakage_audit.json'),
                dataset_audit,
            )
            settings['train_test_leakage_audit_path'] = str(audit_path)
            print(
                f"Train/test leakage audit: {'PASS' if dataset_audit.passed else 'FAIL'} "
                f"({audit_path})"
            )

    if settings['train'] and settings.get('holdout_plate'):
        _check_holdout_plate(src, settings['holdout_plate'])

    if settings.get('loss_type') in (None, 'auto'):
        settings['loss_type'] = 'cross_entropy' if num_classes > 1 else 'binary_cross_entropy_with_logits'

    class_balance = settings.get('class_balance', 'none')
    if class_balance not in CLASS_BALANCE_MODES:
        raise ValueError(
            f"class_balance {class_balance!r} is not one of {CLASS_BALANCE_MODES}")
    settings['loss_type'], balance_msg = resolve_class_balance_loss(
        settings['loss_type'], class_balance, num_classes)
    if balance_msg:
        print(balance_msg)

    held_out_split = str(settings.get('train_eval_split') or 'none') != 'none'
    if held_out_split and settings['train']:
        _apply_train_eval_split(settings)
    cv_folds = int(settings.get('cross_validation_folds', 0) or 0)
    if settings.get('cross_validation_enabled') and cv_folds < 2:
        cv_folds = 5
        settings['cross_validation_folds'] = cv_folds
    if cv_folds == 1:
        print("cross_validation_folds=1 is not a cross-validation; falling back "
              "to the single train/validation split (val_split="
              f"{settings.get('val_split')}).")
        cv_folds = 0

    if settings['train'] and settings['test']:
        save_settings(settings, name=f"train_test_{settings['model_type']}_{settings['epochs']}", show=True)
    elif settings['train']:
        save_settings(settings, name=f"train_{settings['model_type']}_{settings['epochs']}", show=True)
    elif settings['test']:
        save_settings(settings, name=f"test_{settings['model_type']}_{settings['epochs']}", show=True)

    try:
        pd.DataFrame(list(settings.items()), columns=['Key', 'Value']).to_csv(
            os.path.join(dst, 'settings.csv'), index=False)
    except Exception as e:
        print(f"Could not write the per-run settings snapshot to {dst}: {e}")

    model = None
    model_path = None
    cv_result_loc = None

    if settings['train']:
        _flowview_advance("split")

    if (settings['train'] and cv_folds >= 2
            and str(settings.get('crop_scaling', 'legacy')).lower() == 'fixed'):
        raise ValueError(
            "crop_scaling='fixed' is not available with cross-validation yet. "
            "Use the single validation split, or crop_scaling='legacy'.")
    if settings['train'] and cv_folds >= 2:
        model_run = {} if held_out_split else None
        cv_result_loc = _cross_validate_model(settings, num_classes, collect=model_run)
        if model_run:
            _held_out_evaluation(settings, num_classes, model_run)

    elif settings['train']:
        crop_loading_policy = initialization_policy(
            _classifier_model_input(settings, 'resume_checkpoint')
            or _classifier_model_input(settings, 'custom_model_path'))
        fixed_scaling = str(settings.get('crop_scaling', 'legacy')).lower() == 'fixed'
        if fixed_scaling:
            crop_loading_policy = RAW_FIXED_SCALE
        train, val, _ = generate_loaders(
            src,
            mode='train',
            image_size=settings['image_size'],
            batch_size=settings['batch_size'],
            classes=_class_folder_names(settings),
            n_jobs=settings['n_jobs'],
            validation_split=settings['val_split'],
            pin_memory=settings['pin_memory'],
            preload_threads=settings.get('preload_threads', 32),
            normalize=settings['normalize'],
            channels=settings['train_channels'],
            augment=settings['augment'],
            verbose=settings['verbose'],
            class_balance=class_balance,
            seed=settings.get('random_seed', 42),
            group_by=settings.get('cv_group_by', 'well'),
            crop_loading_policy=crop_loading_policy,
            crop_scaling=settings.get('crop_scaling', 'legacy'),
            input_statistics=settings.get('input_statistics', 'auto'),
            model_type=(settings['model_type']
                        if settings.get('init_weights', True) else None),
            crop_scale_clip=float(settings.get('crop_scale_clip', 1.5)),
            crop_scale_file=settings.get('crop_scale_file') or None,
            shuffle_labels=bool(settings.get('control_shuffled_labels', False)),
        )

        train_objects = _loader_object_count(train)
        validation_objects = _loader_object_count(val)
        if train_objects is not None:
            _flowview_metric("train_objects", train_objects)
        if validation_objects is not None:
            _flowview_metric("validation_objects", validation_objects)

        if hasattr(train, 'dataset') and hasattr(val, 'dataset'):
            from .classifier_evaluation import (
                audit_split_leakage, write_leakage_audit,
            )
            from .io import dataset_filenames
            validation_audit = audit_split_leakage(
                dataset_filenames(train.dataset),
                dataset_filenames(val.dataset),
                group_by=settings.get('cv_group_by', 'well'),
                raise_on_leakage=settings.get(
                    'evaluation_fail_on_leakage', True),
                split_name='train_vs_validation',
                hash_content=settings.get('leakage_hash_content', True),
                require_identity=settings.get(
                    'leakage_require_identity', True),
            )
            validation_audit_path = write_leakage_audit(
                os.path.join(dst, 'train_validation_leakage_audit.json'),
                validation_audit,
            )
            settings['train_validation_leakage_audit_path'] = str(
                validation_audit_path
            )
            print(
                f"Train/validation leakage audit: "
                f"{'PASS' if validation_audit.passed else 'FAIL'} "
                f"({validation_audit_path})"
            )

        model, model_path = train_model(
            src=src,
            dst=settings['dst'],
            model_type=settings['model_type'],
            train_loaders=train,
            epochs=settings['epochs'],
            learning_rate=settings['learning_rate'],
            init_weights=settings['init_weights'],
            weight_decay=settings['weight_decay'],
            amsgrad=settings['amsgrad'],
            optimizer_type=settings['optimizer_type'],
            use_checkpoint=settings['use_checkpoint'],
            dropout_rate=settings['dropout_rate'],
            n_jobs=settings['n_jobs'],
            val_loaders=val,
            test_loaders=None,
            intermedeate_save=settings['intermedeate_save'],
            schedule=settings['schedule'],
            loss_type=settings['loss_type'],
            label_smoothing=settings.get('label_smoothing', 0.1),
            focal_gamma=settings.get('focal_gamma', 2.0),
            focal_alpha=settings.get('focal_alpha'),
            logit_adjust_tau=settings.get('logit_adjust_tau', 1.0),
            gradient_accumulation=int(
                settings['gradient_accumulation_steps']) > 1,
            gradient_accumulation_steps=settings['gradient_accumulation_steps'],
            channels=settings['train_channels'],
            num_classes=num_classes,
            image_size=settings.get('image_size', 224),
            plot=settings.get('plot', False),
            tensorboard=settings.get('tensorboard', True),
            early_stopping_patience=settings.get('early_stopping_patience', 0),
            custom_model_path=_classifier_model_input(settings, 'custom_model_path') or None,
            resume_checkpoint=_classifier_model_input(settings, 'resume_checkpoint') or None,
            preprocessing=_legacy_contract(settings, crop_loading_policy, train),
            classes=_class_folder_names(settings),
            settings=settings,
            split_rule=(
                f"{settings['val_split']:.0%} of train/ held out for "
                f"validation by generate_loaders, grouped by "
                f"{settings.get('cv_group_by', 'well')}; test/ is a separate "
                f"folder tree audited for leakage before training"
                if settings.get('val_split') else
                f"held out by generate_loaders, grouped by "
                f"{settings.get('cv_group_by', 'well')}"),
        )

        if model is None:
            print(f"Training aborted: model_type {settings['model_type']!r} could not be built.")
            return None

    if settings['test']:
        _flowview_advance("evaluation")
        if model_path and os.path.isfile(model_path):
            print(f'Loading selected checkpoint for testing: {model_path}')
            model, metadata = _load_inference_model(model_path, torch.device('cpu'))
        elif model is None:
            fold_model = settings.get('cv_best_model_path') if cv_result_loc else None
            model_path = fold_model or pick_best_model(src + '/model')
            print(f'Best model: {model_path}')
            model, metadata = _load_inference_model(model_path, torch.device('cpu'))
            _check_test_classes(model, metadata, _class_folder_names(settings), model_path)
        else:
            metadata = {'preprocessing': {'crop_loading_policy': crop_loading_policy}}
        saved = metadata.get('preprocessing') or {}
        test_contract = saved if saved.get('crop_scaling') == 'fixed' else None
        test, _, _ = generate_loaders(
            src,
            mode='test',
            image_size=settings['image_size'],
            batch_size=settings['batch_size'],
            classes=_class_folder_names(settings),
            n_jobs=settings['n_jobs'],
            validation_split=0.0,
            pin_memory=settings['pin_memory'],
            preload_threads=settings.get('preload_threads', 32),
            normalize=settings['normalize'],
            channels=settings['train_channels'],
            augment=False,
            verbose=settings['verbose'],
            crop_loading_policy=checkpoint_policy(metadata, announce=True),
            preprocessing_contract=test_contract,
        )
        if test_contract is None and saved.get('contract_version') is not None:
            _check_preprocessing(
                metadata, _legacy_contract(settings, checkpoint_policy(metadata), test),
                on_mismatch=settings.get('preprocessing_mismatch', 'refuse'))

        model_fldr = dst
        time_now = datetime.date.today().strftime('%y%m%d')
        result_loc = f"{model_fldr}/{settings['model_type']}_time_{time_now}_test_result.csv"
        acc_loc = f"{model_fldr}/{settings['model_type']}_time_{time_now}_test_acc.csv"
        print(f'Results will be saved in: {result_loc}')

        result, accuracy = test_model_performance(loaders=test,
                                                  model=model,
                                                  loader_name_list='test',
                                                  epoch=1,
                                                  loss_type=settings['loss_type'])
        _flowview_metric("objects", len(result))

        result.to_csv(result_loc, index=True, header=True, mode='w')
        accuracy.to_csv(acc_loc, index=True, header=True, mode='w')
        _copy_misclassified(accuracy)

    _empty_device_cache()
    gc.collect()

    if settings['train']:
        return cv_result_loc if cv_folds >= 2 else model_path
    if settings['test']:
        return result_loc

#: Colours the per-class accuracy panel cycles through. Deliberately not the
#: train/val blue and red used by the two aggregate panels, so a class line is
#: never mistaken for a split.
#: The first four colours are teal, blue, purple, and grey, followed by a tail
#: for runs with more classes. Chosen to read on both a light and a
#: dark background, because the figure itself is transparent now and spaCR
#: does not know which one is behind it -- a palette tuned for dark alone
#: disappears on the light theme.
_CLASS_CURVE_COLORS = ('#2aa198', '#4A9EFF', '#9b7fd4', '#8a8f98',
                       '#2ec27e', '#c061cb', '#e5a50a', '#62a0ea',
                       '#ed333b', '#ff7800')

#: The two series every training run has. Teal and blue, from the same list.
_TRAIN_CURVE_COLOR = _CLASS_CURVE_COLORS[1]
_VAL_CURVE_COLOR = _CLASS_CURVE_COLORS[0]


def _per_class_series(history, classes=None):
    """``(epochs, {class name: [accuracy per epoch]})`` out of an epoch history.

    Epochs whose metrics carry no per-class breakdown contribute ``nan``
    rather than being dropped, so the x-axis of the per-class panel stays
    aligned with the two panels beside it.

    :param history: list of per-epoch metrics dicts.
    :param classes: optional class names in head order.
    """
    names = []
    for entry in history:
        rows = per_class_accuracy(entry, classes)
        if len(rows) > len(names):
            names = [name for name, _, _ in rows]
    if not names:
        return [], {}
    epochs = [d.get('epoch', i + 1) for i, d in enumerate(history)]
    series = {name: [] for name in names}
    for entry in history:
        by_name = {name: acc for name, acc, _ in per_class_accuracy(entry, classes)}
        for name in names:
            series[name].append(float(by_name.get(name, float('nan'))))
    return epochs, series


def _plot_training_curves(train_hist, val_hist, total_epochs=None, figure=None,
                          classes=None):
    """Render or refresh live loss + accuracy + per-class curves for the run.

    Three panels, not two. The aggregate accuracy panel answers "is it
    learning"; the per-class panel answers "is it learning *all of it*",
    which is the question a 96 % aggregate hiding a class at 40 % gets wrong
    — and that failure is invisible for the whole run if the only live number
    is the mean. Per-class lines come from the validation history when there
    is one, because train accuracy on a minority class is the number least
    worth trusting.

    ``figure`` lets the GUI update one zoomable monitor in place instead of
    adding an epoch snapshot to the figure gallery every time.  ``plt.show``
    is captured by the Qt bridge and re-renders figures marked as live.

    The show is ``block=False``, and that is load-bearing rather than a
    style choice. This runs *inside* the epoch loop, so on any interpreter
    whose matplotlib backend is interactive — which is every machine with
    PySide6 installed, i.e. every spaCR install, because matplotlib then
    picks 'qtagg' — a blocking ``plt.show()`` enters the Qt main loop and
    never comes back. Training stops dead at the end of epoch 1 with no
    error and no output; measured on the classify demo, which hung for as
    long as it was left running with the whole stack parked in
    ``backend_qt.start_main_loop``. Inside the Qt GUI the bridge's
    ``_capture_show(*args, **kwargs)`` replaces ``plt.show`` entirely and
    ignores the keyword, so the GUI path is unchanged.
    """
    import matplotlib.pyplot as plt
    if not train_hist:
        return None
    tr_ep = [d.get('epoch', i + 1) for i, d in enumerate(train_hist)]
    tr_loss = [d.get('loss', float('nan')) for d in train_hist]
    tr_acc = [d.get('accuracy', float('nan')) for d in train_hist]

    class_hist = val_hist if val_hist else train_hist
    class_split = 'val' if val_hist else 'train'
    cls_ep, cls_series = _per_class_series(class_hist, classes)

    if figure is None:
        with figure_style(theme_target()):
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4))
            fig._spacr_live_update = True
            fig.patch.set_alpha(0.0)
    else:
        fig = figure
        fig.clear()
        ax1, ax2, ax3 = fig.subplots(1, 3)
        fig.patch.set_alpha(0.0)
    from .figures.bundle import _register_figure_data
    _register_figure_data(fig, lambda: pd.DataFrame([{"split": split, "epoch": d.get("epoch", i + 1), "loss": d.get("loss", float("nan")), "accuracy": d.get("accuracy", float("nan"))} for split, hist in (("train", train_hist), ("val", val_hist or [])) for i, d in enumerate(hist)]), x="epoch", y="loss", hue="split", kind="line")
    ax1.plot(tr_ep, tr_loss, marker='o', ms=3, color=_TRAIN_CURVE_COLOR,
             label='train')
    ax2.plot(tr_ep, tr_acc, marker='o', ms=3, color=_TRAIN_CURVE_COLOR,
             label='train')
    if val_hist:
        v_ep = [d.get('epoch') for d in val_hist]
        ax1.plot(v_ep, [d.get('loss', float('nan')) for d in val_hist],
                 marker='s', ms=3, color=_VAL_CURVE_COLOR, label='val')
        ax2.plot(v_ep, [d.get('accuracy', float('nan')) for d in val_hist],
                 marker='s', ms=3, color=_VAL_CURVE_COLOR, label='val')
    for axis in (ax1, ax2, ax3):
        axis.patch.set_alpha(0.0)
    ax1.set_title('Loss'); ax1.set_xlabel('epoch'); ax1.legend(loc='best')
    ax2.set_title('Accuracy'); ax2.set_xlabel('epoch')
    ax2.set_ylim(0, 1.02); ax2.legend(loc='best')

    if cls_series:
        for i, (name, values) in enumerate(cls_series.items()):
            ax3.plot(cls_ep, values, marker='o', ms=3,
                     color=_CLASS_CURVE_COLORS[i % len(_CLASS_CURVE_COLORS)],
                     label=str(name))
        ax3.set_title(f'Per-class accuracy ({class_split})')
        ax3.set_ylim(0, 1.02)
        ax3.legend(loc='best', fontsize='small')
        latest = {name: values[-1] for name, values in cls_series.items()
                  if values and np.isfinite(values[-1])}
        if len(latest) > 1:
            worst = min(latest, key=latest.get)
            ax3.set_xlabel(f'epoch — worst: {worst} at {latest[worst]:.3f}')
        else:
            ax3.set_xlabel('epoch')
    else:
        ax3.set_title('Per-class accuracy')
        ax3.set_xlabel('epoch')
        ax3.text(0.5, 0.5, 'no per-class metrics', ha='center', va='center',
                 transform=ax3.transAxes, fontsize='small', color='#888888')

    last = tr_ep[-1] if tr_ep else 0
    suffix = f' / {total_epochs}' if total_epochs else ''
    fig.suptitle(f'Training — epoch {last}{suffix}')
    plt.tight_layout()
    _show_if_interactive(block=False)
    return fig


def _open_tensorboard_writer(dst, enabled=True):
    """Create a PyTorch TensorBoard writer for a training run.

    TensorBoard is a declared dependency, but keeping the import guarded makes
    old editable environments fail soft and tells the user how to repair them.
    """
    log_dir = os.path.abspath(os.path.join(dst, 'tensorboard'))
    if not enabled:
        return None, log_dir
    try:
        from torch.utils.tensorboard import SummaryWriter
    except (ImportError, ModuleNotFoundError) as exc:
        print(
            "TensorBoard logging is unavailable. Install the current package "
            "dependencies (or `pip install tensorboard`) to enable it. "
            f"Details: {exc}"
        )
        return None, log_dir

    writer = SummaryWriter(log_dir=log_dir, flush_secs=5)
    print(f"TensorBoard log: {log_dir}")
    print(f"Open it with: tensorboard --logdir {log_dir}")
    return writer, log_dir


def _log_tensorboard_epoch(writer, train_dict, val_dict, epoch, classes=None):
    """Write the scalar metrics produced by one epoch and flush immediately.

    Per-class accuracy goes in as one scalar per class under
    ``accuracy_<class>/<split>``, so the class that is not learning shows up
    as a flat line beside the rising aggregate rather than being averaged
    into it.
    """
    if writer is None:
        return
    groups = (('train', train_dict), ('validation', val_dict))
    for split, metrics in groups:
        if not metrics:
            continue
        for metric in ('loss', 'accuracy', 'f1_macro'):
            value = metrics.get(metric)
            if value is not None:
                writer.add_scalar(f'{metric}/{split}', float(value), epoch)
        for name, acc, _support in per_class_accuracy(metrics, classes):
            if np.isfinite(acc):
                writer.add_scalar(f'accuracy_{name}/{split}', float(acc), epoch)
    lr = train_dict.get('lr')
    if lr is not None:
        writer.add_scalar('learning_rate', float(lr), epoch)
    writer.flush()



#: Written beside ``<model>.pth`` as ``<model>.card.json``. A sidecar rather
#: than a key inside the checkpoint, on purpose: the card has to be readable
#: without ``torch.load``, which is how a reviewer, a shell script and a
#: registry all get to it.
MODEL_CARD_SUFFIX = '.card.json'

#: The human-readable twin of the JSON, same stem.
MODEL_CARD_MD_SUFFIX = '.card.md'

#: The registry role a card is registered under. The weights themselves are
#: registered as :data:`spacr.ports.MODEL_WEIGHTS` by the run; the card is a
#: separate artifact so a checkpoint whose card is missing is visibly missing
#: rather than silently uncarded.
MODEL_CARD_ROLE = 'model-card'


def held_out_report(y_true, probs, classes=None):
    """Return held-out performance metrics and the confusion matrix behind them.

    The confusion matrix is returned alongside every derived figure, so each
    figure in the card can be checked against it. Each figure is the
    standard function of that matrix:
    ``accuracy = trace / total`` and
    ``per_class_accuracy[c] = M[c, c] / M[c, :].sum()``. Recomputing them
    from ``confusion_matrix`` must reproduce them exactly, and the test suite
    pins that.

    :param y_true: integer class ids, shape ``(N,)``.
    :param probs: ``(N,)`` positive-class probabilities for a single-logit
        head, or ``(N, C)`` softmax rows for a C-logit head. The same two
        shapes :func:`evaluate_model_performance` returns.
    :param classes: class names in head order, when known.
    :returns: dict with ``n``, ``num_classes``, ``classes``, ``accuracy``,
        ``f1_macro``, ``per_class_accuracy``, ``class_support``,
        ``predicted_support`` and ``confusion_matrix``.

    The implementation lives in :func:`spacr.active_learning.holdout_report`,
    which is torch-free, so a card written by a CNN round and a card written
    by an in-Annotate classical round carry the identical shape and are
    comparable side by side. Imported lazily: that module deliberately does
    not pull torch, and this one already has.
    """
    from .active_learning import holdout_report
    return holdout_report(y_true, probs, classes)


def dataset_class_balance(src, classes=None):
    """Count the images the classifier was trained on, per split, per class.

    Reads the ``train/<class>/`` and ``test/<class>/`` folder tree
    :func:`spacr.io.generate_dataset` writes, because that tree *is* the
    training set, or the selected rows of ``crop_index.csv`` for native OME-Zarr
    datasets. A class balance quoted from the settings would describe
    what was requested rather than what ended up on disk.

    :param src: dataset root holding ``train/`` (and optionally ``test/``).
    :param classes: class names to count; discovered from the folder names
        when omitted.
    :returns: ``{split: {class: count}}`` for the splits that exist.
    """
    out = {}
    root = str(src or '')
    for split in ('train', 'test', 'val', 'validation'):
        split_dir = os.path.join(root, split)
        if not os.path.isdir(split_dir):
            continue
        from .classification_pixels import _indexed_crop_samples
        indexed = _indexed_crop_samples(split_dir, classes)
        if indexed is not None:
            _references, labels = indexed
            names = list(map(str, classes)) if classes else sorted(set(labels))
            out[split] = {name: labels.count(name) for name in names}
            continue
        names = [str(c) for c in classes] if classes else sorted(
            d for d in os.listdir(split_dir)
            if os.path.isdir(os.path.join(split_dir, d)) and not d.startswith('.'))
        counts = {}
        for name in names:
            class_dir = os.path.join(split_dir, name)
            if not os.path.isdir(class_dir):
                counts[name] = 0
                continue
            with os.scandir(class_dir) as entries:
                counts[name] = sum(
                    1 for entry in entries
                    if not entry.name.startswith('.') and entry.is_file())
        if counts:
            out[split] = counts
    return out


def _training_counts(balance):
    """``{class: n}`` for the split a card should judge balance on.

    ``balance`` arrives as ``{split: {class: n}}`` from
    :func:`dataset_class_balance`, but a caller with a single population
    (the in-Annotate rounds pass ``{'annotated': {...}}``) or a flat
    ``{class: n}`` is just as legitimate. Resolving the shape here means no
    caller has to know which one the note expects — the flat fallback used to
    be taken literally, so a dict of dicts reached ``int()`` and the whole
    card write failed, silently, with only a note to show for it.
    """
    if not isinstance(balance, dict) or not balance:
        return {}
    if isinstance(balance.get('train'), dict):
        return balance['train']
    nested = [v for v in balance.values() if isinstance(v, dict)]
    if nested:
        return nested[0] if len(nested) == 1 else {}
    return balance


def _imbalance_note(balance):
    """A sentence when one class dominates the training set, else ``''``."""
    counts = {}
    for key, value in (balance or {}).items():
        try:
            count = int(value)
        except (TypeError, ValueError):
            continue
        if count > 0:
            counts[key] = count
    total = sum(counts.values())
    if len(counts) < 2 or not total:
        return ''
    biggest = max(counts, key=counts.get)
    smallest = min(counts, key=counts.get)
    share = counts[biggest] / total
    if share < 0.7:
        return ''
    return (f"Class {biggest!r} is {share:.0%} of the training set and "
            f"{smallest!r} is {counts[smallest] / total:.0%}. A model that "
            f"always answered {biggest!r} would score {share:.0%} accuracy, "
            f"so read the per-class numbers, not the aggregate.")


def build_model_card(model_path, *, settings=None, classes=None,
                     split_rule='', held_out=None, train_metrics=None,
                     dataset_src=None, class_balance=None, module='train',
                     epochs=None, history=None, extra=None):
    """Build the model-card dict that is written beside a checkpoint.

    The card records the training data and its class balance, how the
    held-out split was drawn, held-out and per-class performance, the spaCR
    version, the material settings and their hash, and the creation time
    (UTC).

    :param model_path: the checkpoint the card describes.
    :param settings: the run's settings; only the material ones are hashed
        and stored (:func:`spacr.artifacts.material_settings`).
    :param classes: class names in head order.
    :param split_rule: how the held-out set was drawn, in words ("random
        20 % of objects" leaks across wells; "grouped by well" does not).
        When empty, the card stores ``'not recorded'`` and adds a warning.
    :param held_out: a :func:`held_out_report` dict.
    :param train_metrics: the training-split metrics of the same epoch.
    :param dataset_src: dataset root, for the class balance on disk.
    :param class_balance: override for the counted balance.
    :param module: producing module key for the registry.
    :param epochs: epochs requested, when known.
    :param history: per-epoch metrics, trimmed into the card as a curve.
    :param extra: anything else worth recording.
    :returns: a JSON-safe dict.
    """
    from .artifacts import material_settings, settings_hash
    from .version import get_version

    balance = class_balance if class_balance is not None else \
        dataset_class_balance(dataset_src, classes) if dataset_src else {}
    training_balance = _training_counts(balance)
    card = {
        'card_version': 1,
        'model_path': os.path.abspath(str(model_path)),
        'model_file': os.path.basename(str(model_path)),
        'module': str(module),
        'created_utc': datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        'spacr_version': get_version(),
        'settings_hash': settings_hash(settings),
        'settings': material_settings(settings),
        'classes': [str(c) for c in (classes or [])],
        'epochs': (int(epochs) if epochs is not None else None),
        'training_set': {
            'src': (os.path.abspath(str(dataset_src)) if dataset_src else ''),
            'class_balance': balance,
            'n_train': sum(int(v) for v in training_balance.values()
                           if isinstance(v, (int, float))),
            'imbalance_note': _imbalance_note(training_balance),
        },
        'split_rule': str(split_rule or 'not recorded'),
        'held_out': dict(held_out or {}),
        'train_metrics': {
            k: v for k, v in (train_metrics or {}).items()
            if not isinstance(v, (dict, list, tuple))
            or k in ('per_class_accuracy', 'class_support')
        },
        'history': [
            {k: v for k, v in entry.items()
             if k in ('epoch', 'loss', 'accuracy', 'f1_macro',
                      'per_class_accuracy', 'class_support')}
            for entry in (history or [])
        ],
        'extra': dict(extra or {}),
    }
    if not card['split_rule'] or card['split_rule'] == 'not recorded':
        card.setdefault('warnings', []).append(
            "The split rule was not recorded, so nothing here says whether "
            "the held-out numbers are leakage-free.")
    if not card['held_out']:
        card.setdefault('warnings', []).append(
            "No held-out evaluation is attached: every number in this card "
            "describes data the model was fitted on.")
    return card


def format_model_card(card):
    """Return a model card as Markdown text.

    :param card: the model card dict, as built by :func:`build_model_card`;
        missing keys render as ``?`` or "not recorded".
    """
    lines = [f"# Model card — {card.get('model_file', '?')}", '']
    lines.append(f"* **spaCR version**: {card.get('spacr_version', '?')}")
    lines.append(f"* **Created (UTC)**: {card.get('created_utc', '?')}")
    lines.append(f"* **Settings hash**: `{card.get('settings_hash', '')}`")
    lines.append(f"* **Produced by**: `{card.get('module', '?')}`")
    classes = card.get('classes') or []
    if classes:
        lines.append(f"* **Classes** (head order): {', '.join(map(str, classes))}")
    lines.append('')

    training = card.get('training_set') or {}
    lines.append('## Training set')
    lines.append('')
    lines.append(f"Source: `{training.get('src') or 'not recorded'}`")
    lines.append('')
    balance = training.get('class_balance') or {}
    if balance:
        for split, counts in balance.items():
            total = sum(int(v) for v in counts.values()) or 1
            lines.append(f"**{split}** ({total} images)")
            lines.append('')
            lines.append('| class | n | share |')
            lines.append('| --- | ---: | ---: |')
            for name, n in counts.items():
                lines.append(f"| {name} | {int(n)} | {int(n) / total:.1%} |")
            lines.append('')
    if training.get('imbalance_note'):
        lines.append(f"> {training['imbalance_note']}")
        lines.append('')

    lines.append('## Split rule')
    lines.append('')
    lines.append(str(card.get('split_rule', 'not recorded')))
    lines.append('')

    held = card.get('held_out') or {}
    lines.append('## Held-out metrics')
    lines.append('')
    if not held:
        lines.append('_None recorded._')
        lines.append('')
    else:
        lines.append(f"n = {held.get('n', 0)} · accuracy "
                     f"{held.get('accuracy', float('nan')):.4f} · macro-F1 "
                     f"{held.get('f1_macro', float('nan')):.4f}")
        lines.append('')
        for note in held.get('notes') or []:
            lines.append(f"> {note}")
            lines.append('')
        names = held.get('classes') or []
        lines.append('| class | accuracy | support |')
        lines.append('| --- | ---: | ---: |')
        for i, acc in enumerate(held.get('per_class_accuracy') or []):
            name = names[i] if i < len(names) else f'class_{i}'
            support = (held.get('class_support') or [0] * (i + 1))[i]
            lines.append(f"| {name} | {float(acc):.4f} | {int(support)} |")
        lines.append('')
        matrix = held.get('confusion_matrix') or []
        if matrix:
            lines.append('Confusion matrix (rows = true, columns = predicted):')
            lines.append('')
            header = ' | '.join(str(n) for n in names) or '?'
            lines.append(f"| true \\ pred | {header} |")
            lines.append('| --- |' + ' ---: |' * len(matrix[0]))
            for i, row in enumerate(matrix):
                name = names[i] if i < len(names) else f'class_{i}'
                lines.append(f"| {name} | " +
                             ' | '.join(str(int(v)) for v in row) + ' |')
            lines.append('')
            lines.append('Every figure above is a function of this matrix: '
                         '`accuracy = trace / total`, '
                         '`per-class[c] = M[c, c] / M[c, :].sum()`.')
            lines.append('')

    for warning in card.get('warnings') or []:
        lines.append(f"> **Warning** {warning}")
        lines.append('')
    return '\n'.join(lines).rstrip() + '\n'


def write_model_card(model_path, card, *, markdown=True):
    """Write ``card`` beside ``model_path``; return the JSON card's path.

    :param model_path: the checkpoint the card belongs to.
    :param card: a :func:`build_model_card` dict.
    :param markdown: also write the Markdown twin.
    :returns: absolute path of the ``.card.json``.
    """
    from .checkpoint import json_safe
    import json as _json

    stem = os.path.splitext(os.path.abspath(str(model_path)))[0]
    json_path = stem + MODEL_CARD_SUFFIX
    os.makedirs(os.path.dirname(json_path) or '.', exist_ok=True)
    with open(json_path, 'w', encoding="utf-8") as handle:
        _json.dump(json_safe(card), handle, indent=2, sort_keys=True)
    if markdown:
        with open(stem + MODEL_CARD_MD_SUFFIX, 'w', encoding='utf-8') as handle:
            handle.write(format_model_card(card))
    return json_path


def read_model_card(model_path):
    """The card beside ``model_path``, or ``None`` when there is not one.

    :param model_path: path to the model weights; the card is the JSON file
        with the same stem and the ``.card.json`` suffix.
    """
    import json as _json
    stem = os.path.splitext(os.path.abspath(str(model_path)))[0]
    json_path = stem + MODEL_CARD_SUFFIX
    if not os.path.isfile(json_path):
        return None
    with open(json_path, encoding="utf-8") as handle:
        return _json.load(handle)


def register_model_card(model_path, card, *, project=None, registry=None,
                        inputs=(), run_id=''):
    """Register the checkpoint and its card in the artifact registry.

    The *weights* are registered, with the card stored as ``extra``, so the
    registry row carries the content fingerprint of the ``.pth``, the
    settings hash, the spaCR version and the ids of the artifacts it was
    derived from. Whether a model is stale can then be checked against the
    registry rather than against a JSON file beside the weights.

    :param model_path: the checkpoint.
    :param card: a :func:`build_model_card` dict, stored as provenance.
    :param project: project root; defaults to the checkpoint's own tree.
    :param registry: an open :class:`spacr.artifacts.Registry`.
    :param inputs: upstream artifact ids or :class:`spacr.artifacts.Artifact`.
    :param run_id: the run this came out of.
    :returns: the stored :class:`spacr.artifacts.Artifact`, or ``None`` when
        the registry could not be written. Any exception from opening the
        registry or registering is caught and printed, not raised.
    """
    from . import artifacts as artifacts_module
    from .ports import MODEL_WEIGHTS

    root = project or os.path.dirname(os.path.abspath(str(model_path)))
    try:
        store = registry if registry is not None else \
            artifacts_module.open_registry(root)
        return store.register(
            module=str(card.get('module') or 'train'),
            kind=MODEL_WEIGHTS,
            role=MODEL_CARD_ROLE,
            path=model_path,
            project=root,
            settings=card.get('settings') or {},
            settings_digest=str(card.get('settings_hash') or ''),
            inputs=inputs,
            run_id=run_id,
            extra=card,
        )
    except Exception as exc:
        print(f"Model card written but not registered ({type(exc).__name__}: "
              f"{exc}). The card is still on disk beside the weights.")
        return None


def model_card(model_path, *, registry=None, project=None, inputs=(),
               run_id='', **card_kwargs):
    """Build, write and register a card for ``model_path`` in one call.

    :param model_path: the checkpoint the card describes. Only the path is
        used: a checkpoint that does not exist still gets a card written
        beside it (its folder is created) and still registers, but with an
        empty content fingerprint, so that row is not content-addressed.
    :param registry: an open :class:`spacr.artifacts.Registry` to store the
        row in; without one, a registry is opened at ``project``.
    :param project: project root recorded on the artifact, and where the
        registry is opened when ``registry`` is None. Defaults to the
        checkpoint's own folder, which is where an ``artifacts.db`` then
        appears. It still sets the recorded root when ``registry`` is passed.
    :param inputs: upstream artifact ids or :class:`spacr.artifacts.Artifact`
        objects this checkpoint was derived from.
    :param run_id: the run this came out of, stored on the artifact row.
    :param card_kwargs: passed to :func:`build_model_card` — ``settings``,
        ``classes``, ``split_rule``, ``held_out`` and the rest.
    :returns: ``(card, card_path, artifact_or_None)``. On a successful
        registration the card is written twice, the second time carrying
        ``artifact_id``. If the registry cannot be reached the artifact is
        ``None`` and the card keeps no ``artifact_id``; nothing raises either
        way, because losing the card must not lose the weights.
    """
    card = build_model_card(model_path, **card_kwargs)
    card_path = write_model_card(model_path, card)
    artifact = register_model_card(model_path, card, project=project,
                                   registry=registry, inputs=inputs,
                                   run_id=run_id)
    if artifact is not None:
        card['artifact_id'] = artifact.artifact_id
        write_model_card(model_path, card)
    return card, card_path, artifact


def _set_aside_curves(dst):
    """Move the epoch tables an earlier run left in ``dst`` out of a new run's way.

    :func:`spacr.io._save_progress` appends one row per epoch, so a second
    run into the same folder would continue the first run's table and its
    curves, plots and advice would describe both.

    :param dst: the training output folder.
    :returns: the folder the tables were moved to, or None when there were none.
    """
    found = [name for name in ('train.csv', 'validation.csv')
             if os.path.isfile(os.path.join(dst, name))]
    if not found:
        return None
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    kept = os.path.join(dst, f'previous_curves-{stamp}')
    os.makedirs(kept)
    for name in found:
        os.replace(os.path.join(dst, name), os.path.join(kept, name))
    print(f"The epoch tables of an earlier run in this folder were moved to {kept}")
    return kept


def train_model(src,dst, model_type, train_loaders, epochs=100, learning_rate=0.0001,
                weight_decay=0.05, amsgrad=False, optimizer_type='adamw',
                use_checkpoint=False, dropout_rate=0, n_jobs=20, val_loaders=None,
                test_loaders=None, init_weights='imagenet', intermedeate_save=None,
                chan_dict=None, schedule=None, loss_type='auto',
                gradient_accumulation=False, gradient_accumulation_steps=4,
                channels=None, verbose=False, num_classes=2,
                image_size=224, plot=False, tensorboard=True,
                early_stopping_patience=0,
                custom_model_path=None, resume_checkpoint=None,
                preprocessing=None, classes=None,
                label_smoothing=0.1, focal_gamma=2.0, focal_alpha=None,
                logit_adjust_tau=1.0,
                settings=None, split_rule='', write_card=True,
                ):
    """
    Train a classifier and return it together with its checkpoint path.

    Supports 2-class and >2-class heads via CrossEntropy and a single-logit
    head via BCE; the loss itself is built by :func:`spacr.utils.build_loss`.

    :param src: Dataset root. Class images are counted in ``<src>/train``, or in
        ``crop_index.csv`` when the dataset has one.
    :param dst: Output folder for checkpoints, progress CSVs and TensorBoard
        logs.
    :param model_type: Architecture name passed to
        :func:`spacr.utils.choose_model`.
    :param train_loaders: DataLoader yielding ``(data, target, filenames)``.
    :param epochs: Final epoch number to train through. Default ``100``.
    :param learning_rate: Optimizer learning rate. Default ``0.0001``.
    :param weight_decay: Optimizer weight decay. Default ``0.05``.
    :param amsgrad: AMSGrad variant, honoured by ``adamw`` and ``adam`` only.
    :param optimizer_type: One of ``'adamw'``, ``'adam'``, ``'adamax'``,
        ``'adagrad'``, ``'adadelta'``, ``'asgd'``, ``'sgd'``, ``'rmsprop'``,
        ``'nadam'``, ``'radam'``. Default ``'adamw'``.
    :param use_checkpoint: Enable gradient checkpointing in the architecture.
    :param dropout_rate: Dropout rate passed to the architecture.
    :param n_jobs: Unused; accepted for call-site compatibility.
    :param val_loaders: Validation loader driving best-checkpoint selection and
        early stopping. Without one, training accuracy is used instead.
    :param test_loaders: Only its batch count is printed; it is not evaluated
        here.
    :param init_weights: Pretrained-weight selection, ignored (passed as
        ``False``) when ``custom_model_path`` or ``resume_checkpoint`` is set.
    :param intermedeate_save: Accuracy thresholds that trigger intermediate
        checkpoints, forwarded to :func:`spacr.io._save_model`.
    :param chan_dict: Unused; accepted for call-site compatibility.
    :param schedule: ``None``, ``'step_lr'``, ``'reduce_lr_on_plateau'``,
        ``'cosine'``, ``'cosine_warm_restarts'``, ``'exponential'`` or
        ``'linear'``.
    :param loss_type: Loss identifier passed to
        :func:`spacr.utils.build_loss`; ``'auto'`` picks one from the head.
    :param gradient_accumulation: Accumulate gradients over several batches.
    :param gradient_accumulation_steps: Batches per optimizer step when
        ``gradient_accumulation`` is on. Default ``4``.
    :param channels: Channel names recorded with the checkpoint. Default
        ``['r', 'g', 'b']``.
    :param verbose: Verbose architecture construction.
    :param num_classes: Size of the classifier head; ``1`` selects the binary
        BCE path. Default ``2``.
    :param image_size: Square input size in pixels. Default ``224``.
    :param plot: Refresh a live training-curve figure after every epoch.
    :param tensorboard: Write TensorBoard event files into ``dst``.
    :param early_stopping_patience: Number of epochs with no val improvement
        before stopping. Set to 0 to disable (original behavior).
    :param custom_model_path: Checkpoint whose weights are fine-tuned.
    :param resume_checkpoint: spaCR training artifact whose weights, optimizer,
        scheduler and epoch counter are restored.
    :param preprocessing: Preprocessing description stored in the checkpoint.
    :param classes: Class names in label order, saved with the model. Without
        them the class list of the training dataset is used. The sorted folder
        names of ``<src>/train`` are used when a name has no folder there.
    :param label_smoothing: Label-smoothing epsilon for the smoothed losses.
        Default ``0.1``.
    :param focal_gamma: Focal-loss focusing parameter. Default ``2.0``.
    :param focal_alpha: Focal-loss class-balancing factor.
    :param logit_adjust_tau: Strength of the logit adjustment; ``0`` disables
        it. Default ``1.0``.
    :param settings: the run's settings dict, recorded (hashed) in the model card.
        Its ``mixed_precision`` key turns on autocast for training, and its
        ``train_metrics_full_pass`` key chooses how the per-epoch training
        metrics are measured: off (the default), they are accumulated from
        the training batches themselves, in the mode and precision training
        uses, while the weights change through the epoch; on, the model is
        re-evaluated over the whole training loader after each epoch in eval
        mode and full precision, which costs one more pass over the data.
        Validation metrics are the same either way. When ``<src>/train`` does
        not exist, class counts for the loss come from the ``labels`` or
        ``targets`` attribute of the training dataset.
    :param split_rule: how the held-out set was drawn, in words, for the card.
    :param write_card: write ``<model>.card.json`` beside the weights and
        register it as an artifact. On by default, so each checkpoint has a
        record of its training data, split and settings.
    :returns: ``(model, model_path)`` — the trained model and the best
        checkpoint, which on a resumed run where no epoch beat the restored
        best metric is ``resume_checkpoint`` itself, or ``(None, None)`` when
        ``model_type`` could not be built.
    :raises ValueError: on an unknown ``optimizer_type``, a checkpoint whose
        class count differs from ``num_classes``, a ``resume_checkpoint``
        carrying no optimizer state, or a checkpoint that already completed
        ``epochs``.
    :raises spacr.model_zoo.ModelZooError: if ``custom_model_path`` or
        ``resume_checkpoint`` names neither an existing checkpoint nor an
        exact compatible model-zoo identity.
    """

    _flowview_advance("model")
    if channels is None:
        channels = ['r', 'g', 'b']
    from .io import _save_model, _save_progress
    from .utils import choose_model, suggest_training_changes, build_loss, estimate_class_counts

    print(f'Train batches:{len(train_loaders)}, Validation batches:{len(val_loaders) if val_loaders else 0}')
    if test_loaders is not None:
        print(f'Test batches:{len(test_loaders)}')

    device, note = pick_device(what="training")
    if note:
        print(note)
    use_cuda = device.type == "cuda"
    print(f'Using {device} for Torch')

    head_dim = max(1, int(num_classes))


    train_data_dir = os.path.join(src, 'train')

    if os.path.isdir(train_data_dir):
        folders = sorted([d for d in os.listdir(train_data_dir) if os.path.isdir(os.path.join(train_data_dir, d)) and not d.startswith('.')])
        if not classes:
            dataset = getattr(train_loaders, 'dataset', None)
            while isinstance(dataset, Subset):
                dataset = dataset.dataset
            classes = getattr(dataset, 'classes', None)
        classes = [str(name) for name in classes or []]
        if not classes or not set(classes) <= set(folders):
            classes = folders
    elif not classes:
        classes = None

    counts = None
    if head_dim >= 2 and classes:
        if not os.path.isdir(train_data_dir):
            counts = _labelled_class_counts(train_loaders, head_dim)
            if counts is not None:
                print(f"Class counts (from the training labels): "
                      f"{dict(zip(classes, counts.tolist()))}")
        if counts is None:
            counts = estimate_class_counts(train_loaders, head_dim, src=train_data_dir, classes=classes)

    loss_fn = build_loss(
        loss_type=loss_type,
        num_classes=head_dim,
        class_counts=counts,
        label_smoothing=label_smoothing,
        focal_gamma=focal_gamma,
        focal_alpha=focal_alpha,
        logit_adjust_tau=logit_adjust_tau
    )

    initialization_path = resume_checkpoint or custom_model_path
    model = choose_model(model_type, device,
                         False if initialization_path else init_weights,
                         dropout_rate,
                         use_checkpoint, verbose=verbose, num_classes=head_dim,
                         height=image_size, width=image_size)

    resume_payload = None
    loaded_payload = None
    if initialization_path:
        if not os.path.isfile(initialization_path):
            from .model_zoo import ModelZooError, _ensure_model_file, _model_resolution_context
            initialization_setting = 'resume_checkpoint' if resume_checkpoint else 'custom_model_path'
            downloaded = _ensure_model_file(
                initialization_path, kinds=("classifier",), setting=initialization_setting)
            if downloaded is None:
                raise ModelZooError(_model_resolution_context(
                    initialization_path, setting=initialization_setting, kinds=("classifier",)))
            initialization_path = str(downloaded)
        loaded_model, loaded_payload = load_model_artifact(
            initialization_path, map_location=device, model=model)
        loaded_classes = int(getattr(loaded_model, 'num_classes', head_dim))
        if loaded_classes != head_dim:
            raise ValueError(
                f"Checkpoint has {loaded_classes} output classes but this run "
                f"requests {head_dim}. Use matching classes or train a new head.")
        model = loaded_model
        if resume_checkpoint:
            if loaded_payload.get('optimizer_state_dict') is None:
                raise ValueError(
                    "resume_checkpoint is not a resumable spaCR training "
                    "artifact (optimizer state is missing). Use "
                    "custom_model_path to fine-tune its weights instead.")
            resume_payload = loaded_payload
            print(f"Resuming training state from {resume_checkpoint}")
        else:
            print(f"Fine-tuning model weights from {custom_model_path}")

    preprocessing = training_preprocessing(
        train_loaders, val_loaders, preprocessing, checkpoint=loaded_payload)
    training_preprocessing(train_loaders, test_loaders, preprocessing)

    print(f'Loading Model to {device}...')
    model.to(device)

    import torch.optim as _optim
    ot = str(optimizer_type).lower()
    if ot == 'adamw':
        optimizer = AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.999),
                          weight_decay=weight_decay, amsgrad=amsgrad)
    elif ot == 'adam':
        optimizer = _optim.Adam(model.parameters(), lr=learning_rate,
                                betas=(0.9, 0.999), weight_decay=weight_decay,
                                amsgrad=amsgrad)
    elif ot == 'adagrad':
        optimizer = Adagrad(model.parameters(), lr=learning_rate, eps=1e-8,
                            weight_decay=weight_decay)
    elif ot == 'sgd':
        optimizer = _optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9,
                               nesterov=True, weight_decay=weight_decay)
    elif ot == 'rmsprop':
        optimizer = _optim.RMSprop(model.parameters(), lr=learning_rate,
                                   momentum=0.9, weight_decay=weight_decay)
    elif ot == 'nadam':
        optimizer = _optim.NAdam(model.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay)
    elif ot == 'radam':
        optimizer = _optim.RAdam(model.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay)
    elif ot == 'adamax':
        optimizer = _optim.Adamax(model.parameters(), lr=learning_rate,
                                  weight_decay=weight_decay)
    elif ot == 'adadelta':
        optimizer = _optim.Adadelta(model.parameters(), lr=learning_rate,
                                    weight_decay=weight_decay)
    elif ot == 'asgd':
        optimizer = _optim.ASGD(model.parameters(), lr=learning_rate,
                                weight_decay=weight_decay)
    else:
        raise ValueError(
            f"Unknown optimizer_type: {optimizer_type!r}. Choose from: "
            "adamw, adam, adamax, adagrad, adadelta, asgd, sgd, rmsprop, "
            "nadam, radam.")

    if schedule == 'step_lr':
        scheduler = StepLR(optimizer, step_size=max(1, int(epochs / 5)), gamma=0.75)
    elif schedule == 'reduce_lr_on_plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.1, patience=10)
    elif schedule == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)
    elif schedule == 'cosine_warm_restarts':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=max(1, int(epochs / 5)), eta_min=1e-7)
    elif schedule == 'exponential':
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=0.95)
    elif schedule == 'linear':
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=0.1,
            total_iters=max(1, epochs))
    else:
        scheduler = None

    start_epoch = 1
    best_val_acc = -1.0
    best_model_path = None
    epochs_without_improvement = 0
    if resume_payload is not None:
        training_state = restore_training_state(
            resume_payload, optimizer=optimizer, scheduler=scheduler)
        start_epoch = int(training_state.get('epoch') or 0) + 1
        restored_best = training_state.get('best_metric')
        if restored_best is not None:
            best_val_acc = float(restored_best)
        epochs_without_improvement = int(
            training_state.get('epochs_without_improvement') or 0)
        best_model_path = os.path.abspath(initialization_path)
        if start_epoch > epochs:
            raise ValueError(
                f"Checkpoint already completed epoch {start_epoch - 1}, but "
                f"epochs={epochs}. Increase epochs to continue training.")

    if resume_payload is None:
        _set_aside_curves(dst)
    accumulated_train_dicts, accumulated_val_dicts = [], []
    live_train_hist, live_val_hist = [], []
    live_figure = None
    held_out_raw = None
    _curve_ledger = RunLedger('train_model:live_curves')
    tensorboard_writer, _ = _open_tensorboard_writer(dst, tensorboard)

    mixed_precision, amp_note = resolve_mixed_precision(
        settings.get('mixed_precision', False) if isinstance(settings, dict) else False,
        device)
    if amp_note:
        print(amp_note)
    scaler = _gradient_scaler(device, enabled=mixed_precision)
    full_train_pass = bool(settings.get('train_metrics_full_pass', False)
                           if isinstance(settings, dict) else False)

    _flowview_metric("classes", head_dim)
    train_objects = _loader_object_count(train_loaders)
    if train_objects is not None:
        _flowview_metric("train_objects", train_objects)
    _flowview_advance("training")
    print('Training ...')
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        start_time = time.time()

        if gradient_accumulation:
            optimizer.zero_grad(set_to_none=True)

        n_batches = len(train_loaders)
        pass_metrics = None if full_train_pass else _TrainingPassMetrics()

        for batch_idx, (data, target, filenames) in enumerate(train_loaders, start=1):
            data = _prepare_batch(train_loaders, data, filenames, device, train=True)
            _train_batch(model, data, target, loss_fn=loss_fn, scaler=scaler,
                         mixed_precision=mixed_precision, device=device,
                         head_dim=head_dim, metrics=pass_metrics,
                         divisor=(gradient_accumulation_steps
                                  if gradient_accumulation else 1))

            if (not gradient_accumulation) or (batch_idx % gradient_accumulation_steps == 0):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        if gradient_accumulation and (n_batches % gradient_accumulation_steps != 0):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        train_time = time.time() - start_time
        loop_loss_type = 'ce' if head_dim >= 2 else 'bce'
        if pass_metrics is not None:
            train_dict, _ = pass_metrics.metrics(epoch, num_classes=head_dim)
        else:
            train_dict, _ = evaluate_model_performance(
                model, train_loaders, epoch,
                loss_type=loop_loss_type,
                loss_fn=loss_fn,
                num_classes=head_dim
            )
        train_dict['train_time'] = train_time
        train_dict['lr'] = float(optimizer.param_groups[0]['lr'])
        attach_per_class_columns(train_dict, classes)
        accumulated_train_dicts.append(train_dict)

        val_dict = None

        is_best = False
        if val_loaders is not None and len(val_loaders) > 0:
            val_dict, val_raw = evaluate_model_performance(
                model, val_loaders, epoch,
                loss_type=loop_loss_type,
                loss_fn=loss_fn,
                num_classes=head_dim
            )
            attach_per_class_columns(val_dict, classes)
            accumulated_val_dicts.append(val_dict)
            if schedule == 'reduce_lr_on_plateau':
                scheduler.step(val_dict['loss'])

            print(f"Progress: {train_dict.get('epoch', epoch)}/{epochs}, operation_type: Training, "
                  f"Train Loss: {train_dict.get('loss', float('nan')):.3f}, "
                  f"Val Loss: {val_dict.get('loss', float('nan')):.3f}, "
                  f"Train acc.: {train_dict.get('accuracy', float('nan')):.3f}, "
                  f"Val acc.: {val_dict.get('accuracy', float('nan')):.3f}, "
                  f"Train F1(macro): {train_dict.get('f1_macro', float('nan')):.3f}, "
                  f"Val F1(macro): {val_dict.get('f1_macro', float('nan')):.3f}")
            class_line = format_per_class_accuracy(val_dict, classes, 'Val ')
            if class_line:
                print(f"  {class_line}")

            current_val_acc = val_dict.get('accuracy', 0.0)
            if current_val_acc > best_val_acc:
                best_val_acc = current_val_acc
                is_best = True
                epochs_without_improvement = 0
                held_out_raw = (epoch, val_dict, val_raw)
            else:
                epochs_without_improvement += 1
        else:
            print(f"Progress: {train_dict.get('epoch', epoch)}/{epochs}, operation_type: Training, "
                  f"Train Loss: {train_dict.get('loss', float('nan')):.3f}, "
                  f"Train acc.: {train_dict.get('accuracy', float('nan')):.3f}, "
                  f"Train F1(macro): {train_dict.get('f1_macro', float('nan')):.3f}")
            class_line = format_per_class_accuracy(train_dict, classes, 'Train ')
            if class_line:
                print(f"  {class_line}")
            current_train_acc = train_dict.get('accuracy', 0.0)
            if current_train_acc > best_val_acc:
                best_val_acc = current_train_acc
                is_best = True
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

        try:
            _log_tensorboard_epoch(
                tensorboard_writer, train_dict, val_dict, epoch, classes)
        except Exception as exc:
            print(f"TensorBoard logging disabled after an error: {exc}")
            try:
                tensorboard_writer.close()
            except Exception:
                pass
            tensorboard_writer = None

        live_train_hist.append(train_dict)
        if val_dict is not None:
            live_val_hist.append(val_dict)
        if plot:
            with _curve_ledger.item(f'epoch_{epoch}', stage='live_curves'):
                live_figure = _plot_training_curves(
                    live_train_hist, live_val_hist, epochs, live_figure)

        if scheduler and schedule in (
                'step_lr', 'cosine', 'cosine_warm_restarts',
                'exponential', 'linear'):
            scheduler.step()

        if accumulated_val_dicts:
            _save_progress(dst, pd.DataFrame(accumulated_train_dicts),
                           pd.DataFrame(accumulated_val_dicts))
        else:
            _save_progress(dst, pd.DataFrame(accumulated_train_dicts), None)
        accumulated_train_dicts, accumulated_val_dicts = [], []
        will_stop = (
            early_stopping_patience > 0
            and epochs_without_improvement >= early_stopping_patience
        )
        model_path = _save_model(model, model_type, train_dict, dst, epoch, epochs,
                                 intermedeate_save=intermedeate_save,
                                 channels=channels,
                                 val_dict=val_dict,
                                 optimizer=optimizer,
                                 scheduler=scheduler,
                                 best_metric=best_val_acc,
                                 is_best=is_best,
                                 epochs_without_improvement=epochs_without_improvement,
                                 preprocessing=preprocessing,
                                 classes=classes,
                                 force_last=will_stop)

        if model_path is not None and is_best:
            best_model_path = model_path
        elif model_path is not None and best_model_path is None:
            best_model_path = model_path

        if will_stop:
            print(f"\nEarly stopping at epoch {epoch}: no val improvement for "
                  f"{early_stopping_patience} epochs. Best val acc: {best_val_acc:.4f}")
            break

        if (epoch % 25 == 0) or (epoch == epochs):
            try:
                report = suggest_training_changes(dst)
                print("== Summary ==")
                for k, v in report["summary"].items():
                    print(f"{k}: {v}")
                print("\n== Flags ==")
                print(", ".join(report["flags"]) or "none")
                print("\n== Suggestions ==")
                for i, s in enumerate(report["suggestions"], 1):
                    print(f"{i}. {s}")
            except Exception as e:
                print(f"[suggest_training_changes] Skipped at epoch {epoch}: {e}")

    _curve_ledger.finalize()
    if tensorboard_writer is not None:
        tensorboard_writer.close()

    final_path = best_model_path if best_model_path is not None else model_path

    if write_card and final_path:
        try:
            held_epoch, held_metrics, held_raw = (
                held_out_raw if held_out_raw is not None else (None, None, None))
            held = (held_out_report(held_raw[1], held_raw[0], classes)
                    if held_raw is not None else {})
            if held:
                held['epoch'] = int(held_epoch)
                held['selected_by'] = 'best validation accuracy'
            rule = split_rule or (
                f"validation split held out by generate_loaders "
                f"(val_split={settings.get('val_split')}, grouped by "
                f"{settings.get('cv_group_by', 'well')})"
                if isinstance(settings, dict) and settings.get('val_split')
                else '')
            card, card_path, _artifact = model_card(
                final_path,
                settings=settings,
                classes=classes,
                split_rule=rule,
                held_out=held,
                train_metrics=(held_metrics if held_metrics is not None
                               else train_dict),
                dataset_src=src,
                module='train',
                epochs=epochs,
                history=live_val_hist or live_train_hist,
                extra={'model_type': model_type, 'channels': list(channels),
                       'image_size': image_size, 'loss_type': loss_type,
                       'optimizer_type': optimizer_type, 'schedule': schedule,
                       'best_metric': float(best_val_acc)},
            )
            print(f"Model card: {card_path}")
        except Exception as exc:
            print(f"Could not write the model card for {final_path} "
                  f"({type(exc).__name__}: {exc}). The weights are unaffected.")

    if train_objects is not None:
        _flowview_metric("objects", train_objects)
    return model, final_path

def _activation_progress_counts(batch_idx, batch_size, n_batches):
    """Images done and images in all, once batch ``batch_idx`` (counted from 0) is finished.

    :param batch_idx: zero-based index of the batch just processed.
    :param batch_size: images per batch.
    :param n_batches: batches in the data loader.
    :returns: ``(done, total)``; ``done`` reaches ``total`` on the last batch.
    """
    total = n_batches * batch_size
    return min((batch_idx + 1) * batch_size, total), total


def _attribution_method_options(method, settings):
    """The settings of one attribution method, as its keyword arguments.

    :param method: a key of :data:`spacr.attribution.ATTRIBUTION_METHODS`.
    :param settings: the activation-map settings.
    :returns: ``ig_steps`` and ``ig_baseline`` for integrated gradients,
        ``occlusion_window`` and ``occlusion_stride`` for occlusion, else ``{}``.
    """
    names = {
        'integrated_gradients': {'ig_steps': 'n_steps', 'ig_baseline': 'baseline'},
        'occlusion': {'occlusion_window': 'window', 'occlusion_stride': 'stride'},
    }.get(method, {})
    return {option: settings[key] for key, option in names.items()
            if settings.get(key) not in (None, '')}


def generate_activation_map(settings):
    """Generate saliency or Grad-CAM activation maps for every image in a tar dataset.

    Loads the model, iterates the dataset, computes the requested map
    type per batch, saves per-image maps into class/plate/well folders,
    optionally plots batch grids, computes activation-image correlations,
    and pushes both maps and correlations into the measurement database.

    :param settings: Settings dict — see
        ``settings.get_default_generate_activation_map_settings`` for
        keys (``dataset``, ``model_path``, ``cam_type``, ``target_layer``,
        ``image_size``, ``batch_size``, ``channels``, ``normalize``,
        ``save``, ``plot``, ``correlation``, ...). With
        ``counterfactual_crops`` above 0, up to that many crops also train a small
        class-conditional generator against the loaded model, and the
        held-out crops are morphed toward the other class with the
        classifier's score written at every step (see
        ``_run_counterfactuals``).
    :returns: None
    """
    from .utils import SaliencyMapGenerator, GradCAMGenerator, SelectChannels, activation_maps_to_database, activation_correlations_to_database
    from .utils import print_progress, save_settings, calculate_activation_correlations
    from .attribution import (AttributionMapGenerator, UnknownMethodError,
                              cam_type_applicability, resolve_cam_type)
    from .io import TarImageDataset
    from .settings import get_default_generate_activation_map_settings

    _empty_device_cache()
    gc.collect()
    
    plt.clf()
    device, note = pick_device(what="training")
    if note:
        print(note)
    use_cuda = device.type == "cuda"
    
    source_folder = os.path.dirname(os.path.dirname(settings['dataset']))
    settings['src'] = source_folder
    settings = get_default_generate_activation_map_settings(settings)
    save_settings(settings, name=f"{settings['cam_type']}_settings", show=False)
    
    if settings['model_type'] == 'maxvit' and settings['target_layer'] == None:
        settings['target_layer'] = 'base_model.blocks.3.layers.1.layers.MBconv.layers.conv_b'
    if settings['cam_type'] in ['saliency_image', 'saliency_channel']:
        settings['target_layer'] = None

    cam_type = settings['cam_type']
    try:
        attribution_method = resolve_cam_type(cam_type)
    except UnknownMethodError as exc:
        raise ValueError(str(exc)) from exc
    use_attribution = attribution_method is not None
    settings.setdefault('smoothgrad_samples', 0)
    settings.setdefault('smoothgrad_sigma', 0.15)

    n_jobs = settings['n_jobs']
    if n_jobs is None:
        n_jobs = max(1, cpu_count() - 4)

    transform_steps = [
        transforms.ToTensor(),
        transforms.CenterCrop(size=(settings['image_size'], settings['image_size'])),
        SelectChannels(settings['channels']),
    ]
    stats = None
    if settings['normalize_input']:
        from .normalization import normalization_stats
        stats = normalization_stats(
            settings.get('input_statistics', 'symmetric'),
            mean=settings.get('input_mean'), std=settings.get('input_std'),
            channels=len(settings.get('channels') or (0, 1, 2)))
        if stats is not None:
            transform_steps.append(
                transforms.Normalize(mean=stats[0], std=stats[1]))
    transform = transforms.Compose(transform_steps)

    if not os.path.exists(settings['dataset']):
        print(f"Dataset not found at {settings['dataset']}")
        return

    model, metadata = _load_inference_model(_classifier_model_input(settings, 'model_path'), device)
    model.to(device)
    model.eval()
    applies, reason = cam_type_applicability(cam_type, model=model)
    if not applies:
        raise ValueError(
            f"cam_type {cam_type!r} does not apply to the loaded "
            f"{type(model).__name__} (model_type="
            f"{settings.get('model_type')!r}): {reason}.")

    dataset_dir = os.path.dirname(settings['dataset'])
    dataset_name = os.path.splitext(os.path.basename(settings['dataset']))[0]
    save_dir = os.path.join(dataset_dir, dataset_name, settings['cam_type'])
    batch_grid_fldr = os.path.join(save_dir, 'batch_grids')
    
    if settings['save']:
        os.makedirs(save_dir, exist_ok=True)
        print(f"Activation maps will be saved in: {save_dir}")
        
    if settings['plot']:
        os.makedirs(batch_grid_fldr, exist_ok=True)
        print(f"Batch grid maps will be saved in: {batch_grid_fldr}")
    
    dataset = TarImageDataset(settings['dataset'], transform=transform,
                              crop_loading_policy=checkpoint_policy(metadata, announce=True))
    if n_jobs:
        from .resource_log import _guard_workers, _loader_unit_bytes
        n_jobs = _guard_workers('classify', n_jobs, _loader_unit_bytes(
            settings['batch_size'], settings.get('image_size')), settings=settings)
    data_loader = DataLoader(dataset, batch_size=settings['batch_size'], shuffle=settings['shuffle'], num_workers=n_jobs, pin_memory=True,
                             generator=torch_generator(stream='activation_maps'),
                             worker_init_fn=seed_worker if n_jobs else None)

    if use_attribution:
        cam_generator = AttributionMapGenerator(
            model, method=attribution_method,
            target_layer=settings['target_layer'],
            model_type=settings.get('model_type'),
            smoothgrad_samples=settings['smoothgrad_samples'],
            smoothgrad_sigma=settings['smoothgrad_sigma'],
            **_attribution_method_options(attribution_method, settings))
    elif settings['cam_type'] in ['gradcam', 'gradcam_pp']:
        cam_generator = GradCAMGenerator(model, target_layer=settings['target_layer'], cam_type=settings['cam_type'])
    else:
        cam_generator = SaliencyMapGenerator(model)

    time_ls = []
    cf_limit = int(settings.get('counterfactual_crops') or 0)
    cf_crops, cf_names = [], []
    for batch_idx, (inputs, filenames) in enumerate(data_loader):
        start = time.time()
        img_paths = []
        taken = sum(len(c) for c in cf_crops)
        if taken < cf_limit:
            cf_crops.append(inputs[:cf_limit - taken].detach().cpu())
            cf_names.extend(list(filenames)[:cf_limit - taken])
        inputs = inputs.to(device)

        with _deterministic_attribution(settings.get('seed') or 0):
            if use_attribution:
                activation_maps, predicted_classes = cam_generator.compute_maps_and_predictions(inputs)
            elif settings['cam_type'] in ['gradcam', 'gradcam_pp']:
                activation_maps, predicted_classes = cam_generator.compute_gradcam_and_predictions(inputs)
            else:
                activation_maps, predicted_classes = cam_generator.compute_saliency_and_predictions(inputs)

        activation_maps = activation_maps.cpu()

        if settings['cam_type'] == 'saliency_image':
            summed_activation_maps = []
            for i in range(activation_maps.size(0)):
                activation_map = activation_maps[i]                
                activation_map_sum = activation_map.sum(dim=0, keepdim=False)
                activation_map_sum = np.squeeze(activation_map_sum, axis=0)
                summed_activation_maps.append(activation_map_sum)
            activation_maps = torch.stack(summed_activation_maps)

        if settings['plot']:
            fig = cam_generator.plot_activation_grid(inputs, activation_maps, predicted_classes, overlay=settings['overlay'], normalize=settings['normalize'])
            pdf_save_path = os.path.join(batch_grid_fldr,f"batch_{batch_idx}_grid.pdf")
            pdf_save_path = save_figure(fig, pdf_save_path)
            print(f"Saved batch grid to {pdf_save_path}")
            display(fig)
                    
        for i in range(inputs.size(0)):
            activation_map = activation_maps[i].detach().numpy()

            if use_attribution or settings['cam_type'] in ['saliency_image', 'gradcam', 'gradcam_pp']:
                lo = activation_map.min()
                rng = activation_map.max() - lo
                activation_map = (activation_map - lo) / rng if rng > 0 else np.zeros_like(activation_map)
                activation_map = (activation_map * 255).astype(np.uint8)
                activation_image = Image.fromarray(activation_map, mode='L')

            else:
                rgb_activation_map = np.zeros((activation_map.shape[1], activation_map.shape[2], 3), dtype=np.uint8)
                for c in range(min(activation_map.shape[0], 3)):
                    channel_map = activation_map[c]
                    lo = channel_map.min()
                    rng = channel_map.max() - lo
                    channel_map = (channel_map - lo) / rng if rng > 0 else np.zeros_like(channel_map)
                    rgb_activation_map[:, :, c] = (channel_map * 255).astype(np.uint8)
                activation_image = Image.fromarray(rgb_activation_map, mode='RGB')

            class_pred = predicted_classes[i].item()
            parts = filenames[i].split('_')
            plate = parts[0]
            well = parts[1]
            save_class_dir = os.path.join(save_dir, f'class_{class_pred}', str(plate), str(well))
            os.makedirs(save_class_dir, exist_ok=True)
            save_path = os.path.join(save_class_dir, f'{filenames[i]}')
            if settings['save']:
                activation_image.save(save_path)
            img_paths.append(save_path)
        
        if settings['save']:
            activation_maps_to_database(img_paths, source_folder, settings)
            
        if settings['correlation']:
            df = calculate_activation_correlations(inputs, activation_maps, filenames, manders_thresholds=settings['manders_thresholds'])
            if settings['plot']:
                display(df)
            if settings['save']:
                activation_correlations_to_database(df, img_paths, source_folder, settings)

        stop = time.time()
        duration = stop - start
        time_ls.append(duration)
        files_processed, files_to_process = _activation_progress_counts(
            batch_idx, settings['batch_size'], len(data_loader))
        print_progress(files_processed, files_to_process, n_jobs=n_jobs, time_ls=time_ls, batch_size=settings['batch_size'], operation_type="Generating Activation Maps")

    if cf_limit:
        description = None
        if metadata.get('classes'):
            description = {
                'schema': 1,
                'channel_ids': ['stored_rgb_plane_0', 'stored_rgb_plane_1',
                                'stored_rgb_plane_2'],
                'class_labels': list(metadata['classes']),
                'condition_key': str(settings.get('counterfactual_condition') or 'class').lower(),
                'preprocessing': {
                    'pipeline': 'activation_map_model_input_v1',
                    'crop_loading_policy': dataset.crop_loading_policy,
                    'center_crop': [settings['image_size'], settings['image_size']],
                    'normalization': None if stats is None else {
                        'mean': list(stats[0]), 'std': list(stats[1])},
                    'selected_channels_1based': list(settings['channels']),
                    'selection_semantics': 'zero_unselected_stored_rgb_planes',
                    'classifier_preprocessing': metadata.get('preprocessing'),
                },
            }
        _run_counterfactuals(settings, model, cf_crops, cf_names,
                             os.path.join(save_dir, 'counterfactuals'), device,
                             input_contract=description)
    _empty_device_cache()
    gc.collect()
    print("Activation map generation complete.")


def _run_counterfactuals(settings, model, crops, names, out_dir, device, *,
                         input_contract=None):
    """Train the counterfactual generator on collected crops and write its report.

    The crops are split into a training and a held-out part; the held-out
    crops are morphed toward the other class and scored by ``model``. The
    per-crop table, the summary (flip rate, monotone fraction, edit size and
    the class-mean baseline) and a figure of the first sequences go to
    ``out_dir``. Fewer than four crops print a note and write nothing.

    With ``counterfactual_condition`` set to ``plate``, ``well``, ``row`` or
    ``column`` the crops morph between those conditions, read from their
    file names, instead of between the classifier's classes; fewer than two
    conditions print a note and write nothing. ``counterfactual_target``
    names one class index or condition every crop morphs toward; empty
    morphs each crop to the next one. ``counterfactual_generator`` picks the
    model that draws them, ``autoencoder`` or ``diffusion``.

    :param settings: the activation-map settings (``counterfactual_epochs``,
        ``counterfactual_condition``, ``counterfactual_target``,
        ``counterfactual_generator``, ``counterfactual_strength`` and
        ``counterfactual_structure_weight``). The latter two apply only to
        diffusion; a zero strength is retained as an identity setting.
    :param model: the loaded classifier, in eval mode.
    :param crops: list of ``(B, C, H, W)`` tensors in model input space.
    :param names: one file name per crop.
    :param out_dir: folder for the tables and the figure.
    :param device: torch device for training or checkpoint reuse.
    :param input_contract: actual preprocessing and ordered channel/class
        metadata; required for verified explicit checkpoint reuse.
    :returns: the summary dict, or ``None`` when too few crops were collected.
    """
    from .attribution import _cf_condition_of, _counterfactual_report
    batch = torch.cat(crops, dim=0) if crops else torch.zeros(0)
    if batch.shape[0] < 4:
        print(f"Counterfactuals skipped: {batch.shape[0]} crops collected, "
              "at least 4 are needed.")
        return None
    key = str(settings.get('counterfactual_condition') or 'class').lower()
    conditions = (None if key == 'class' else
                  [_cf_condition_of(name, key) for name in names])
    try:
        kind = settings.get('counterfactual_generator') or 'autoencoder'
        options = {}
        if str(kind).strip().lower() == 'diffusion':
            options = {
                'strength': settings.get('counterfactual_strength', .95),
                'structure_weight': settings.get('counterfactual_structure_weight', 0),
            }
        summary, _rows, _frames = _counterfactual_report(
            model, batch, names=names,
            epochs=int(settings.get('counterfactual_epochs') or 30),
            device=device, out_dir=out_dir, conditions=conditions,
            target=settings.get('counterfactual_target') or None,
            generator=kind, generator_options=options,
            checkpoint=settings.get('counterfactual_checkpoint') or None,
            checkpoint_sha256=settings.get('counterfactual_checkpoint_sha256') or None,
            input_contract=input_contract)
    except ValueError as exc:
        print(f"Counterfactuals skipped: {exc}")
        return None
    print(f"Counterfactuals: flip rate {summary['flip_rate']:.2f} "
          f"(class-mean shift {summary['baseline_flip_rate']:.2f}), "
          f"monotone {summary['monotone_fraction']:.2f}, median edit "
          f"{summary['median_edit_l1']:.3f} of the intensity range. "
          f"Written to {out_dir}")
    return summary

def analyze_activation_maps(model, images, methods=None, *, masks=None,
                            target=None, target_layer=None, model_type=None,
                            n_steps=12, baseline='blur', sanity_check=True,
                            sanity_threshold=0.5, verbose=True):
    """Compute and evaluate attribution maps for one or more images.

    By default, the analysis evaluates ``gradcam``, ``saliency``,
    ``integrated_gradients``, and ``occlusion``. For each successful
    attribution it computes deletion and insertion AUC; when an object mask is
    supplied it also evaluates the pointing game. Rank correlation summarizes
    agreement between non-flat methods for the first image.

    When ``sanity_check`` is enabled, the first image is re-attributed while
    model parameters are randomized layer by layer. A map that remains too
    similar after randomization has insufficient sensitivity to the learned
    parameters and should not be interpreted as a model-specific explanation.

    :param model: Trained classifier.
    :param images: Image tensor or iterable of tensors with shape ``(C, H, W)``.
    :param methods: Attribution methods from
        :data:`spacr.attribution.ATTRIBUTION_METHODS`. ``None`` uses
        ``gradcam``, ``saliency``, ``integrated_gradients``, and ``occlusion``.
    :param masks: Optional per-image boolean object masks used by the pointing
        game.
    :param target: Class index to explain. ``None`` uses each image's predicted
        class.
    :param target_layer: CAM target layer. ``None`` selects the final
        convolutional layer.
    :param model_type: Optional architecture name used in diagnostic messages.
    :param n_steps: Number of perturbation steps for deletion and insertion
        curves.
    :param baseline: Replacement used for removed pixels: ``"blur"``,
        ``"zero"``, ``"mean"``, or ``"uniform"``.
    :param sanity_check: Whether to run parameter-randomization analysis on the
        first image.
    :param sanity_threshold: Maximum rank correlation at which a randomized map
        is considered sufficiently different.
    :param verbose: Whether to print per-method validation results.
    :returns: Mapping with ``table``, ``attributions``, ``agreement``,
        ``sanity``, and ``notes``.
    """
    import pandas as pd

    from .attribution import (NOT_AN_EXPLANATION, compare_methods,
                              faithfulness, method_agreement,
                              randomization_sanity_check)

    if isinstance(images, torch.Tensor) and images.ndim == 3:
        images = [images]
    images = list(images)
    if not images:
        raise ValueError(
            "analyze_activation_maps needs at least one image; nothing was "
            "given, so there is nothing to attribute.")
    methods = list(methods or ['gradcam', 'saliency', 'integrated_gradients',
                               'occlusion'])
    masks = list(masks) if masks is not None else None

    rows = []
    per_image = []
    for i, image in enumerate(images):
        atts = compare_methods(model, image, methods, target=target,
                               layer=target_layer, model_type=model_type)
        per_image.append(atts)
        mask = masks[i] if masks is not None and i < len(masks) else None
        for att in atts:
            failed = any(n.startswith('FAILED:') for n in att.notes)
            row = {'image': i, 'method': att.method, 'family': att.family,
                   'backend': att.backend, 'target': att.target,
                   'predicted': att.predicted, 'flat': att.is_flat(),
                   'failed': failed}
            if not failed:
                scores = faithfulness(model, image, att, target=att.target,
                                      n_steps=n_steps, baseline=baseline,
                                      mask=mask)
                row.update({'deletion_auc': scores['deletion_auc'],
                            'insertion_auc': scores['insertion_auc'],
                            'pointing_game': scores['pointing_game']})
            else:
                row.update({'deletion_auc': float('nan'),
                            'insertion_auc': float('nan'),
                            'pointing_game': None})
            rows.append(row)

    agreement = method_agreement([a for a in per_image[0]
                                  if not a.is_flat()]) \
        if sum(1 for a in per_image[0] if not a.is_flat()) >= 2 else None

    sanity = {}
    if sanity_check:
        for name in methods:
            try:
                sanity[name] = randomization_sanity_check(
                    model, images[0], name, target=target, layer=target_layer,
                    model_type=model_type, threshold=sanity_threshold)
            except Exception as exc:
                sanity[name] = f"{type(exc).__name__}: {exc}"

    table = pd.DataFrame(rows)
    table = table.sort_values(['image', 'deletion_auc'],
                              na_position='last').reset_index(drop=True)

    notes = [NOT_AN_EXPLANATION]
    if masks is None:
        notes.append(
            "No object masks were given, so the pointing game was not scored. "
            "spaCR's merged/*.npy files carry the label planes if you want it.")
    if not sanity_check:
        notes.append(
            "The model-randomisation sanity check was skipped. Without it, a "
            "method that returns the same map for a randomised model is "
            "indistinguishable here from one that does not.")

    if verbose:
        print(NOT_AN_EXPLANATION)
        for name, check in sanity.items():
            print(check if isinstance(check, str) else check.verdict())
        if agreement is not None:
            print(agreement.verdict())

    return {'table': table, 'attributions': per_image,
            'agreement': agreement, 'sanity': sanity, 'notes': notes}


def visualize_classes(model, dtype, class_names, **kwargs):
    """Show one synthesised class-visualisation image for class 0 and class 1.

    The loop is hard-coded to the first two classes, so a model with more than
    two classes has only those two visualised.

    :param model: Trained classifier.
    :param dtype: Tensor dtype used for optimisation.
    :param class_names: Ordered class names; at least two are required, since
        indices 0 and 1 are both looked up.
    :param kwargs: Extra keyword arguments forwarded to
        ``utils.class_visualization``.
    :returns: None
    """
    from .utils import class_visualization

    for target_y in range(2):
        print(f"Visualizing class: {class_names[target_y]}")
        visualization = class_visualization(target_y, model, dtype, **kwargs)
        plt.imshow(visualization)
        plt.title(f"Class {class_names[target_y]} Visualization")
        plt.axis('off')
        _show_if_interactive()

def visualize_integrated_gradients(src, model_path, target_label_idx=0, image_size=224, channels=None, normalize=True, save_integrated_grads=False, save_dir='integrated_grads'):
    """Compute and plot Integrated Gradients maps for every PNG under ``src``.

    :param src: Folder of PNG images.
    :param model_path: Path to the trained model checkpoint.
    :param target_label_idx: Target class index for the attribution.
        Default ``0``.
    :param image_size: Square input size in pixels. Default ``224``.
    :param channels: Channel subset to keep. Default ``[1, 2, 3]``.
    :param normalize: Apply per-channel normalisation. Default ``True``.
    :param save_integrated_grads: If True, save each map as PNG.
        Default ``False``.
    :param save_dir: Output folder for saved maps. Default
        ``'integrated_grads'``.
    :returns: None
    """
    if channels is None:
        channels = [1,2,3]
    from .utils import IntegratedGradients, preprocess_image

    device, note = pick_device(what="training")
    if note:
        print(note)
    use_cuda = device.type == "cuda"

    model, _ = _load_inference_model(model_path, device)
    model.to(device)
    integrated_gradients = IntegratedGradients(model)

    if save_integrated_grads and not os.path.exists(save_dir):
        os.makedirs(save_dir)

    images = []
    filenames = []
    for file in os.listdir(src):
        if not file.endswith('.png'):
            continue
        image_path = os.path.join(src, file)
        image, input_tensor = preprocess_image(image_path, normalize=normalize, image_size=image_size, channels=channels)
        images.append(image)
        filenames.append(file)

        input_tensor = input_tensor.to(device)
        integrated_grads = integrated_gradients.generate_integrated_gradients(input_tensor, target_label_idx)
        integrated_grads = np.mean(integrated_grads, axis=1).squeeze()

        with figure_style(theme_target()):
            fig, ax = plt.subplots(1, 3, figsize=(20, 5))
            from .figures.bundle import _register_figure_data
            _register_figure_data(fig, [np.asarray(image), np.asarray(integrated_grads)], kind="overlay", title="Integrated gradients")
            ax[0].imshow(image)
            ax[0].axis('off')
            ax[0].set_title("Original Image")
            ax[1].imshow(integrated_grads, cmap='hot')
            ax[1].axis('off')
            ax[1].set_title("Integrated Gradients")
            overlay = np.array(image.resize((image_size, image_size)))
            overlay = overlay / overlay.max()
            integrated_grads_rgb = np.stack([integrated_grads] * 3, axis=-1)
            overlay = (overlay * 0.5 + integrated_grads_rgb * 0.5).clip(0, 1)
            ax[2].imshow(overlay)
            ax[2].axis('off')
            ax[2].set_title("Overlay")
            _show_if_interactive()

            if save_integrated_grads:
                os.makedirs(save_dir, exist_ok=True)
                integrated_grads_image = Image.fromarray((integrated_grads * 255).astype(np.uint8))
                integrated_grads_image.save(os.path.join(save_dir, f'integrated_grads_{file}'))

class SmoothGrad:
    """SmoothGrad attribution: average gradients over noisy copies of the input.

    :param model: PyTorch classifier used for gradient computation.
    :param n_samples: Number of noisy samples to average over. Default ``50``.
    :param stdev_spread: Noise standard deviation as a fraction of the
        input's dynamic range. Default ``0.15``.
    """

    def __init__(self, model, n_samples=50, stdev_spread=0.15):
        """Store the model and noise parameters."""
        self.model = model
        self.n_samples = n_samples
        self.stdev_spread = stdev_spread

    def compute_smooth_grad(self, input_tensor, target_class):
        """Return the averaged gradient map for ``target_class`` given ``input_tensor``.

        :param input_tensor: Input tensor to attribute (single sample or batch).
        :param target_class: Class index whose logit is differentiated.
        :returns: Tensor of the same shape as ``input_tensor`` holding
            the averaged gradients.
        """
        self.model.eval()
        stdev = self.stdev_spread * (input_tensor.max() - input_tensor.min())
        total_gradients = torch.zeros_like(input_tensor)
        
        for i in range(self.n_samples):
            noise = torch.normal(mean=0, std=stdev, size=input_tensor.shape).to(input_tensor.device)
            noisy_input = input_tensor + noise
            noisy_input.requires_grad_()
            output = self.model(noisy_input)
            self.model.zero_grad()
            output[:, target_class].sum().backward()
            total_gradients += noisy_input.grad

        avg_gradients = total_gradients / self.n_samples
        return avg_gradients.abs()

def visualize_smooth_grad(src, model_path, target_label_idx, image_size=224, channels=None, normalize=True, save_smooth_grad=False, save_dir='smooth_grad'):
    """Compute and plot SmoothGrad maps for every PNG under ``src``.

    :param src: Folder of PNG images.
    :param model_path: Path to the trained model checkpoint.
    :param target_label_idx: Target class index for the attribution.
    :param image_size: Square input size in pixels. Default ``224``.
    :param channels: Channel subset to keep. Default ``[1, 2, 3]``.
    :param normalize: Apply per-channel normalisation. Default ``True``.
    :param save_smooth_grad: If True, save each map as PNG. Default ``False``.
    :param save_dir: Output folder for saved maps. Default ``'smooth_grad'``.
    :returns: None
    """
    if channels is None:
        channels = [1,2,3]
    from .utils import preprocess_image

    device, note = pick_device(what="training")
    if note:
        print(note)
    use_cuda = device.type == "cuda"

    model, _ = _load_inference_model(model_path, device)
    model.to(device)
    smooth_grad = SmoothGrad(model)

    if save_smooth_grad and not os.path.exists(save_dir):
        os.makedirs(save_dir)

    images = []
    filenames = []
    for file in os.listdir(src):
        if not file.endswith('.png'):
            continue
        image_path = os.path.join(src, file)
        image, input_tensor = preprocess_image(image_path, normalize=normalize, image_size=image_size, channels=channels)
        images.append(image)
        filenames.append(file)

        input_tensor = input_tensor.to(device)
        smooth_grad_map = smooth_grad.compute_smooth_grad(input_tensor, target_label_idx)
        smooth_grad_map = np.mean(smooth_grad_map.cpu().data.numpy(), axis=1).squeeze()

        with figure_style(theme_target()):
            fig, ax = plt.subplots(1, 3, figsize=(20, 5))
            from .figures.bundle import _register_figure_data
            _register_figure_data(fig, [np.asarray(image), np.asarray(smooth_grad_map)], kind="overlay", title="SmoothGrad")
            ax[0].imshow(image)
            ax[0].axis('off')
            ax[0].set_title("Original Image")
            ax[1].imshow(smooth_grad_map, cmap='hot')
            ax[1].axis('off')
            ax[1].set_title("SmoothGrad")
            overlay = np.array(image.resize((image_size, image_size)))
            overlay = overlay / overlay.max()
            smooth_grad_map_rgb = np.stack([smooth_grad_map] * 3, axis=-1)
            overlay = (overlay * 0.5 + smooth_grad_map_rgb * 0.5).clip(0, 1)
            ax[2].imshow(overlay)
            ax[2].axis('off')
            ax[2].set_title("Overlay")
            _show_if_interactive()

            if save_smooth_grad:
                os.makedirs(save_dir, exist_ok=True)
                smooth_grad_image = Image.fromarray((smooth_grad_map * 255).astype(np.uint8))
                smooth_grad_image.save(os.path.join(save_dir, f'smooth_grad_{file}'))
            
def save_top_class_examples(df, tar_path, dst, n=20, classes=None):
    """Extract the ``n`` most confident images per class from a tar into class-labelled folders.

    For binary classification, class 0 keeps the lowest ``pred`` scores
    and class 1 keeps the highest. Multiclass output is ranked using the
    corresponding ``prob_class_<index>`` column.

    :param df: DataFrame with columns ``path`` (tar member name) and
        ``pred`` (probability). Multiclass results also contain
        ``predicted_label`` and one ``prob_class_<index>`` column per class.
    :param tar_path: Tar archive containing the images.
    :param dst: Output root; ``dst/class_<label>/`` subfolders are
        created.
    :param n: Number of images to keep per class. Default ``20``.
    :param classes: Optional display labels, in model-output order. When
        omitted, multiclass labels are inferred from the probability columns;
        binary output defaults to ``[0, 1]``.
    :returns: ``dst`` — for chaining.
    """
    import os
    import re
    import tarfile

    if 'path' not in df.columns or 'pred' not in df.columns:
        raise ValueError(
            "Top-example export requires prediction columns 'path' and 'pred'.")
    if int(n) < 1:
        raise ValueError("n must be at least 1 when exporting top examples.")
    n = int(n)

    probability_columns = []
    for column in df.columns:
        match = re.fullmatch(r'prob_class_(\d+)', str(column))
        if match:
            probability_columns.append((int(match.group(1)), column))
    probability_columns.sort()

    selections = []
    if probability_columns:
        labels = list(classes) if classes is not None else [
            index for index, _column in probability_columns
        ]
        if len(labels) != len(probability_columns):
            raise ValueError(
                f"Received {len(labels)} class labels for "
                f"{len(probability_columns)} model outputs.")
        for label, (_index, probability_column) in zip(
                labels, probability_columns):
            selections.append(
                (label, df.nlargest(n, probability_column)))
    else:
        labels = list(classes) if classes is not None else [0, 1]
        if len(labels) != 2:
            raise ValueError(
                "More than two class labels require multiclass probability "
                "columns named prob_class_0, prob_class_1, ... .")
        selections = [
            (labels[0], df.nsmallest(n, 'pred')),
            (labels[1], df.nlargest(n, 'pred')),
        ]

    member_destinations = {}
    for label, top in selections:
        safe_label = re.sub(r'[^A-Za-z0-9._-]+', '_', str(label)).strip('_')
        safe_label = safe_label or 'unnamed'
        cls_dir = os.path.join(dst, f'class_{safe_label}')
        os.makedirs(cls_dir, exist_ok=True)
        for _, row in top.iterrows():
            fname = os.path.basename(row['path'])
            dest_file = os.path.join(cls_dir, fname)
            member_destinations.setdefault(row['path'], []).append(dest_file)

    extracted = 0
    with tarfile.open(tar_path, 'r') as tar:
        for member in tar.getmembers():
            if member.name in member_destinations:
                source = tar.extractfile(member)
                if source is None:
                    continue
                img_bytes = source.read()
                for dest_file in member_destinations[member.name]:
                    with open(dest_file, 'wb') as f:
                        f.write(img_bytes)
                    extracted += 1

    print(f"Saved {extracted} top-confidence example images to {dst}")
    return dst

def merge_predictions_into_db(df, db_path, table='png_list', pred_col='pred',
                               class_col='cv_predictions'):
    """Write per-image prediction scores back into a spacr SQLite database.

    Thin wrapper over :func:`spacr.predictions.merge_cv_predictions`, the
    merge path Classify (CV) and Classify (ML) share. The join key is chosen
    from ``prcfo``, ``png_path`` and ``file_name``, whichever matches the most
    rows, with ties going to ``prcfo``; a computed basename is not used. A key
    that arrives with two different values is written nowhere and counted,
    rows that cannot be placed are counted, and the merge runs in one
    transaction. See :mod:`spacr.predictions`.

    :param df: DataFrame with columns ``path``, ``pred`` and
        ``cv_predictions``.
    :param db_path: SQLite database file.
    :param table: Target table. Default ``'png_list'``.
    :param pred_col: Database column for the probability. Default ``'pred'``.
    :param class_col: Database column for the class label. Default
        ``'cv_predictions'``.
    :returns: Number of DB rows updated, or ``None`` if the database is
        missing.

    See Also:
        :func:`spacr.predictions.merge_prediction_results` -- the shared
        implementation, and the full :class:`~spacr.predictions.MergeReport`.
    """
    from .predictions import merge_cv_predictions

    report = merge_cv_predictions(
        df, db_path, table=table, score_col=pred_col, class_col=class_col,
        score_source=pred_col, class_source=class_col)
    if report is None:
        return None
    return report.matched_rows


@_flowview_pipeline("cv")
def deep_spacr(settings=None):
    """Run the full spacr deep-learning pipeline: build dataset, train, apply model, merge predictions into the measurements DB.

    High-level driver that chains :func:`spacr.io.generate_training_dataset`
    -> :func:`train_test_model` -> :func:`spacr.io.generate_dataset` (tar)
    -> :func:`apply_model_to_tar` -> :func:`save_top_class_examples` ->
    :func:`merge_predictions_into_db`. Each stage is toggled by a flag
    in ``settings`` so the same call can (re)train from scratch, only
    apply a saved model, or only merge predictions.

    :param settings: Settings dict; canonicalized via
        :func:`spacr.settings.deep_spacr_defaults`. Key flags/inputs:

        - ``src`` — root folder(s) containing per-object PNGs from
          :func:`spacr.measure.measure_crop`.
        - ``generate_training_dataset`` — build ``train/``/``test/``
          splits via annotation rules before training.
        - ``train`` / ``test`` — pass-through to :func:`train_test_model`.
        - ``apply_model_to_dataset`` — run inference on a tar of PNGs.
        - ``model_path`` — pretrained checkpoint to reuse when
          ``train=False``.
        - ``tar_path`` — pre-built dataset tar; regenerated if missing.
        - ``n_top_examples`` — how many top-confidence images per class
          to copy into ``top_examples/``.
        - ``crop_source`` — ``'auto'`` | ``'png'`` | ``'merged'``, passed
          straight through to :func:`spacr.io.generate_training_dataset`
          and :func:`spacr.io.generate_dataset`. ``'merged'`` builds both
          the training split and the inference tar by cutting each crop out
          of ``merged/*.npy`` through :mod:`spacr.crops`, so neither needs a
          pre-generated PNG folder and neither can be built from a stale one.
        - Plus every key consumed by :func:`train_test_model`,
          :func:`spacr.io.generate_training_dataset`, and
          :func:`spacr.io.generate_dataset`.

    :returns: None. Writes model checkpoints, ``DL_model_settings.csv``,
        a dataset tar, ``top_examples/`` and updates the
        ``measurements.db`` in-place.

    Example:
        .. code-block:: python

            from spacr.deep_spacr import deep_spacr
            settings = {
                'src': '/data/plate01',
                'generate_training_dataset': True,
                'train': True, 'test': True,
                'apply_model_to_dataset': True,
                'model_type': 'maxvit_t', 'classes': ['neg','pos'],
                'epochs': 25, 'batch_size': 32,
            }
            deep_spacr(settings)

    See Also:
        :func:`train_test_model` — training-only entry point.
        :func:`spacr.io.generate_training_dataset` — labeling from
        annotation rules.
        :func:`apply_model_to_tar` — inference on a packed dataset.
    """
    if settings is None:
        settings = {}
    import os
    from .settings import deep_spacr_defaults
    from .io import generate_training_dataset, generate_dataset
    from .utils import save_settings

    settings = deep_spacr_defaults(settings)
    src_before = settings.get('src')

    save_settings(settings, name='DL_model')
    _flowview_advance("tables")

    if settings.get('train') or settings.get('test'):
        if settings.get('generate_training_dataset'):
            _flowview_advance("dataset")
            print("Generating train and test datasets ...")
            train_path, test_path = generate_training_dataset(settings)
            print(f'Generated Train set: {train_path}')
            print(f'Generated Test set: {test_path}')
            
            if train_path:
                settings['src'] = os.path.dirname(train_path)
            else:
                print("Training dataset generation failed; skipping model training step.")
                return
            
            settings['src'] = os.path.dirname(train_path)
        elif isinstance(settings.get('src'), (list, tuple)):
            training_sources = [
                str(path) for path in settings['src'] if str(path).strip()]
            if len(training_sources) != 1:
                raise ValueError(
                    "Training from an existing split needs exactly one dataset "
                    "root containing train/<class>/ and test/<class>/. To use "
                    "multiple plate folders, enable Generate training dataset "
                    "so Classify first combines them into training_all.")
            settings['src'] = training_sources[0]

        print("Training model ...")
        training_result = train_test_model(settings)
        if settings.get('train'):
            if 'model_metadata' in settings:
                from .model_zoo import _invalidate_model_metadata

                settings['model_metadata'] = _invalidate_model_metadata(
                    settings, ['model_path'])['model_metadata']
            cv_best = settings.get('cv_best_model_path')
            if cv_best:
                settings['cv_results_path'] = training_result
                settings['model_path'] = cv_best
            else:
                settings['model_path'] = training_result
        settings['src'] = src_before
        
    tar_path = settings.get('tar_path')
    needs_tar = settings.get('generate_full_dataset') or settings.get(
        'apply_model_to_dataset')
    if needs_tar and (
            not tar_path or not os.path.isabs(tar_path)
            or not os.path.exists(tar_path)):
        _flowview_advance("dataset")
        print("Generating full dataset tar ...")
        tar_path = generate_dataset(settings)
        if not tar_path or not os.path.isfile(tar_path):
            raise RuntimeError(
                "Full dataset generation did not produce a readable tar file.")
        settings['tar_path'] = tar_path

    if settings.get('apply_model_to_dataset'):

        model_path = _classifier_model_input(settings, 'model_path')
        if model_path and os.path.exists(model_path):
            _flowview_advance("evaluation")
            df = apply_model_to_tar(settings)
            _flowview_metric("objects", len(df))

            examples_dst = os.path.join(os.path.dirname(tar_path), 'top_examples')
            n_examples = settings.get('n_top_examples', 20)
            save_top_class_examples(
                df, tar_path, examples_dst, n=n_examples,
                classes=getattr(df, 'attrs', {}).get('class_names')
                or _class_folder_names(settings))

            _flowview_advance("scores")
            src_list = settings['src'] if isinstance(settings['src'], list) else [settings['src']]
            matched_objects = 0
            for src in src_list:
                db_path = os.path.join(src, 'measurements', 'measurements.db')
                matched = merge_predictions_into_db(df, db_path)
                if matched is not None:
                    matched_objects += matched
            _flowview_metric("objects", len(df))
            _flowview_metric("matched_objects", matched_objects)
            _flowview_metric("databases", len(src_list))

        else:
            print(f"Model path {model_path} not found; skipping model application.")
            
def model_knowledge_transfer(teacher_paths, student_save_path, data_loader, device='cpu', student_model_name='maxvit_t', pretrained=True, dropout_rate=None, use_checkpoint=False, alpha=0.5, temperature=2.0, lr=1e-4, epochs=10):
    """Distil an ensemble of teacher models into a single student TorchModel.

    :param teacher_paths: Paths to the teacher checkpoints (each either
        a saved ``TorchModel`` or a state dict).
    :param student_save_path: Destination for the trained student; the
        suffix ``_KD.pth`` is appended.
    :param data_loader: Training DataLoader used during distillation.
    :param device: Torch device string. Default ``'cpu'``.
    :param student_model_name: TorchModel architecture name for the
        student. Default ``'maxvit_t'``.
    :param pretrained: Whether the student uses pretrained weights.
    :param dropout_rate: Optional dropout rate for the student.
    :param use_checkpoint: Whether to enable gradient checkpointing.
    :param alpha: Weight on the true-label loss vs. distillation loss.
        Default ``0.5``.
    :param temperature: Softmax temperature for distillation. Default ``2.0``.
    :param lr: Adam learning rate. Default ``1e-4``.
    :param epochs: Training epochs. Default ``10``.
    :returns: The trained student model.
    :raises ValueError: on unsupported checkpoint types.
    """
    from .utils import TorchModel

    if not teacher_paths:
        raise ValueError("teacher_paths must contain at least one model.")
    if data_loader is None or len(data_loader) == 0:
        raise ValueError("data_loader must contain at least one training batch.")
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be between 0 and 1.")
    if float(temperature) <= 0:
        raise ValueError("temperature must be greater than zero.")
    if int(epochs) < 1:
        raise ValueError("epochs must be at least 1.")

    if student_save_path.endswith('.pth'):
        base, ext = os.path.splitext(student_save_path)
    else:
        base = student_save_path
    student_save_path = base + '_KD.pth'

    teachers = []
    teacher_policies = set()
    student_preprocessing = training_preprocessing(data_loader, None)
    print("Loading teacher models:")
    for path in teacher_paths:
        print(f"  Loading teacher: {path}")
        try:
            teacher, metadata = load_model_artifact(path, map_location=device)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported checkpoint type at {path}: {exc}") from exc
        teacher_policies.add(checkpoint_policy(metadata))
        student_preprocessing = training_preprocessing(
            data_loader, None, student_preprocessing, checkpoint=metadata)
        teacher.to(device).eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        teachers.append(teacher)

    if len(teacher_policies) != 1:
        raise ValueError("Teacher models must share a crop loading policy.")
    student_preprocessing.setdefault('crop_loading_policy', teacher_policies.pop())

    teacher_classes = {
        int(getattr(teacher, 'num_classes',
                    getattr(getattr(teacher, 'spacr_classifier', None),
                            'out_features', 1)))
        for teacher in teachers
    }
    if len(teacher_classes) != 1:
        raise ValueError(
            f"All teachers must have the same output size; found "
            f"{sorted(teacher_classes)}.")
    num_classes = teacher_classes.pop()

    student_model = TorchModel(
        model_name=student_model_name,
        pretrained=pretrained,
        dropout_rate=dropout_rate,
        use_checkpoint=use_checkpoint,
        num_classes=num_classes,
    ).to(device)


    optimizer = optim.Adam(student_model.parameters(), lr=lr)

    for epoch in range(epochs):
        student_model.train()
        running_loss = 0.0

        for batch in data_loader:
            images, labels = _unpack_supervised_batch(batch)
            images, labels = images.to(device), labels.to(device)
            if labels.ndim == 2 and labels.size(1) > 1:
                labels = labels.argmax(dim=1)

            logits_s = student_model(images)
            logits_s_temp = logits_s / temperature

            with torch.no_grad():
                teacher_probs_list = []
                for tm in teachers:
                    logits_t = tm(images) / temperature
                    if num_classes == 1:
                        positive = torch.sigmoid(logits_t.reshape(-1))
                        teacher_probs_list.append(
                            torch.stack((1.0 - positive, positive), dim=1))
                    else:
                        teacher_probs_list.append(F.softmax(logits_t, dim=1))
                teacher_probs_ensemble = torch.mean(torch.stack(teacher_probs_list), dim=0)

            if num_classes == 1:
                flat = logits_s_temp.reshape(-1)
                student_log_probs = torch.stack(
                    (F.logsigmoid(-flat), F.logsigmoid(flat)), dim=1)
            else:
                student_log_probs = F.log_softmax(logits_s_temp, dim=1)

            loss_distill = F.kl_div(
                student_log_probs,
                teacher_probs_ensemble,
                reduction='batchmean'
            ) * (temperature ** 2)

            if num_classes == 1:
                loss_ce = F.binary_cross_entropy_with_logits(
                    logits_s.reshape(-1), labels.float().reshape(-1))
            else:
                loss_ce = F.cross_entropy(logits_s, labels.long().reshape(-1))

            loss = alpha * loss_ce + (1 - alpha) * loss_distill

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(data_loader)
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f}")

    save_model_artifact(
        student_model, student_save_path,
        optimizer=optimizer, epoch=epochs,
        metrics={'distillation_loss': float(avg_loss)},
        preprocessing=student_preprocessing,
        artifact_role='knowledge_distillation')
    print(f"Knowledge-distilled student saved to: {student_save_path}")

    return student_model
            
def model_fusion(model_paths,save_path,device='cpu',model_name='maxvit_t',pretrained=True,dropout_rate=None,use_checkpoint=False,aggregator='mean'):
    """Fuse the weights of several identically-shaped model checkpoints into one.

    :param model_paths: Paths to source checkpoints (dicts or ``TorchModel`` objects).
    :param save_path: Base output path; suffix ``_<aggregator>.pth`` is
        appended.
    :param device: Torch device string. Default ``'cpu'``.
    :param model_name: TorchModel architecture name for the fused model.
    :param pretrained: Whether pretrained weights are expected.
    :param dropout_rate: Optional dropout rate.
    :param use_checkpoint: Whether to enable gradient checkpointing.
    :param aggregator: Reduction over stacked weights — one of
        ``'mean'``, ``'geomean'``, ``'median'``, ``'sum'``, ``'max'``,
        ``'min'``. Default ``'mean'``.
    :returns: The fused ``TorchModel``.
    :raises ValueError: on unsupported ``aggregator``, mismatched state
        dict keys, or unsupported checkpoint types.
    """
    if not model_paths:
        raise ValueError("model_paths must contain at least one checkpoint.")
    if save_path.endswith('.pth'):
        save_path_part1, ext = os.path.splitext(save_path)
    else:
        save_path_part1 = save_path
    
    save_path = save_path_part1 + f'_{aggregator}.pth'

    valid_aggregators = {'mean', 'geomean', 'median', 'sum', 'max', 'min'}
    if aggregator not in valid_aggregators:
        raise ValueError(f"Invalid aggregator '{aggregator}'. "
                         f"Must be one of {valid_aggregators}.")

    print(f"Loading the first model from: {model_paths[0]} to derive architecture")
    try:
        fused_model, first_metadata = load_model_artifact(
            model_paths[0], map_location=device)
    except ValueError as exc:
        raise ValueError(
            "Unsupported checkpoint format. Must be a spaCR artifact, "
            "legacy state dict, or TorchModel instance.") from exc
    fused_model = fused_model.to(device)
    state_dicts = [fused_model.state_dict()]
    fusion_preprocessing = dict(first_metadata.get('preprocessing') or {})
    fusion_policy = checkpoint_policy(first_metadata)
    fusion_preprocessing['crop_loading_policy'] = fusion_policy

    for path in model_paths[1:]:
        print(f"Loading model from: {path}")
        try:
            loaded, metadata = load_model_artifact(path, map_location=device)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(
                f"Unsupported checkpoint format in {path}; it must be a "
                "spaCR artifact, dict or TorchModel with an identical "
                "architecture.") from exc
        if checkpoint_policy(metadata) != fusion_policy:
            raise ValueError("Fused models must share a crop loading policy.")
        state_dicts.append(loaded.state_dict())

    fused_sd = fused_model.state_dict()
    for sd in state_dicts:
        if fused_sd.keys() != sd.keys() or any(
                fused_sd[key].shape != sd[key].shape for key in fused_sd):
            raise ValueError("All models must have identical architecture/state_dict keys.")

    def combine_tensors(tensor_list, mode='mean'):
        """Given a list of Tensors, combine them using the chosen aggregator."""
        first = tensor_list[0]
        if not first.is_floating_point() and not first.is_complex():
            return first.clone()
        stacked = torch.stack(
            [tensor.to(device=first.device, dtype=torch.float64)
             for tensor in tensor_list], dim=0)

        if mode == 'mean':
            combined = stacked.mean(dim=0)
        elif mode == 'geomean':
            zero = (stacked == 0).any(dim=0)
            magnitude = torch.exp(
                torch.log(stacked.abs().clamp_min(torch.finfo(stacked.dtype).tiny))
                .mean(dim=0))
            combined = torch.sign(stacked.mean(dim=0)) * magnitude
            combined = torch.where(zero, torch.zeros_like(combined), combined)
        elif mode == 'median':
            combined = stacked.median(dim=0).values
        elif mode == 'sum':
            combined = stacked.sum(dim=0)
        elif mode == 'max':
            combined = stacked.max(dim=0).values
        elif mode == 'min':
            combined = stacked.min(dim=0).values
        else:
            raise ValueError(f"Unsupported aggregator: {mode}")
        return combined.to(dtype=first.dtype)

    for key in fused_sd.keys():
        all_tensors = [sd[key] for sd in state_dicts]
        fused_sd[key] = combine_tensors(all_tensors, mode=aggregator)

    fused_model.load_state_dict(fused_sd)

    save_model_artifact(
        fused_model, save_path,
        metrics={'aggregator': str(aggregator),
                 'source_models': len(model_paths)},
        preprocessing=fusion_preprocessing,
        artifact_role='model_fusion')
    print(f"Fused model (aggregator='{aggregator}') saved to: {save_path}")

    return fused_model

def annotate_filter_vision(settings):
    """Annotate and filter vision-model score CSVs, then optionally drop training images.

    For every ``src`` CSV the plate metadata is corrected and annotated, rows
    whose ``filter_column`` value lies between ``lower_threshold`` and
    ``upper_threshold`` are dropped, and the result is written to
    ``<src>_annotated_filtered.csv``. Only afterwards, and only when
    ``remove_train`` is set, are rows matching a PNG under the sibling
    ``datasets/training/train`` folders removed and the same CSV rewritten.

    :param settings: Settings dict with ``src`` (path or list of paths); the
        ``annotate_conditions`` keys ``cells``, ``cell_loc``, ``pathogens``,
        ``pathogen_loc``, ``treatments`` and ``treatment_loc``; the filter keys
        ``filter_column`` (``None``, or a name absent from the frame, leaves it
        unfiltered), ``upper_threshold`` and ``lower_threshold``; and
        ``remove_train``.
    :returns: None
    """
    from .utils import annotate_conditions, correct_metadata

    def filter_csv_by_png(csv_file):
        """Return a DataFrame with rows matching any PNG in the sibling ``training/train`` folders removed.

        :param csv_file: Path to the score CSV.
        :returns: Filtered DataFrame.
        """
        csv_file = os.path.normpath(csv_file)
        marker = os.sep + "datasets" + os.sep
        if marker not in csv_file:
            raise ValueError(
                f"remove_train=True needs the score CSV to sit inside a "
                f"'...{marker}...' folder so the training images can be found, "
                f"but got: {csv_file}")
        before_datasets = csv_file.split(marker, 1)[0]
        train_fldr = os.path.join(before_datasets, 'datasets', 'training', 'train')

        df = pd.read_csv(csv_file)

        from .classifier_evaluation import dataset_split_paths

        training = {os.path.basename(str(path))
                    for path in dataset_split_paths(os.path.dirname(train_fldr), 'train')}
        filtered_df = df[~df['path'].map(lambda path: os.path.basename(str(path))).isin(training)]
        print(f'Removed {len(df) - len(filtered_df)} scored crops that are among the '
              f'{len(training)} training crops in {train_fldr}.')

        return filtered_df
    
    if isinstance(settings['src'], str):
        settings['src'] = [settings['src']]
    
    for src in settings['src']:
        ann_src, ext = os.path.splitext(src)
        output_csv = ann_src+'_annotated_filtered.csv'
        print(output_csv)

        df = pd.read_csv(src)
        
        df = correct_metadata(df)
            
        df = annotate_conditions(df, 
                            cells=settings['cells'],
                            cell_loc=settings['cell_loc'],
                            pathogens=settings['pathogens'],
                            pathogen_loc=settings['pathogen_loc'],
                            treatments=settings['treatments'],
                            treatment_loc=settings['treatment_loc'])
        
        if not settings['filter_column'] is None:
            if settings['filter_column'] in df.columns:
                filtered_df = df[(df[settings['filter_column']] > settings['upper_threshold']) | (df[settings['filter_column']] < settings['lower_threshold'])]
                print(f'Filtered DataFrame with {len(df)} rows to {len(filtered_df)} rows.')
            else:
                print(f"{settings['filter_column']} not in DataFrame columns.")
                filtered_df = df
        else:
            filtered_df = df
                
        filtered_df.to_csv(output_csv, index=False)
        
        if settings['remove_train']:
            df = filter_csv_by_png(output_csv)
            df.to_csv(output_csv, index=False)


_VS_SUFFIXES = ('.npy', '.tif', '.tiff')


def _vs_normalize(image, low: float = 1.0, high: float = 99.8):
    """Scale one plane so its ``low`` and ``high`` percentiles map to 0 and 1.

    Values are clipped to ``[0, 1]``, so a few saturated pixels cannot set
    the scale. A flat plane becomes all zeros.

    :param image: 2-D array.
    :param low: lower percentile.
    :param high: upper percentile.
    :returns: float32 array of the same shape.
    """
    image = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(image, (low, high))
    if hi - lo <= 1e-6:
        return np.zeros_like(image)
    return np.clip((image - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _vs_downscale(image, scale: int):
    """Block-average a 2-D plane by an integer factor, trimming the edge."""
    scale = max(int(scale), 1)
    if scale == 1:
        return np.asarray(image, dtype=np.float32)
    height = image.shape[0] // scale * scale
    width = image.shape[1] // scale * scale
    blocks = np.asarray(image[:height, :width], dtype=np.float32)
    return blocks.reshape(height // scale, scale, width // scale,
                          scale).mean(axis=(1, 3))


def _vs_read_field(path):
    """One multichannel field as a ``(height, width, channels)`` array.

    ``.npy`` files are read as saved (spaCR's merged arrays are channels
    last). TIFF stacks whose first axis is shorter than the other two are
    moved to channels last.

    :param path: a ``.npy``, ``.tif`` or ``.tiff`` file.
    :returns: the array.
    """
    path = str(path)
    if path.lower().endswith('.npy'):
        array = np.load(path)
    else:
        import tifffile
        array = tifffile.imread(path)
    array = np.asarray(array)
    if array.ndim == 2:
        array = array[..., None]
    if array.ndim == 3 and array.shape[0] < min(array.shape[1:]):
        array = np.moveaxis(array, 0, -1)
    return array


def _vs_folder_fields(folder):
    """The multichannel fields of a folder, sorted by file name."""
    names = sorted(name for name in os.listdir(folder)
                   if name.lower().endswith(_VS_SUFFIXES))
    return [os.path.join(folder, name) for name in names]


class _VirtualStainUNet(torch.nn.Module):
    """A small U-Net that maps input planes to one predicted stain plane.

    Each level is two 3x3 convolutions with batch normalisation and ReLU;
    the image is halved ``depth`` times and brought back up with transposed
    convolutions and skip connections. The last layer is a linear 1x1
    convolution, so the output is an intensity rather than a probability.

    :param in_channels: input planes.
    :param base: filters at the first level, doubled at each level down.
    :param depth: number of down-sampling steps.
    """

    def __init__(self, in_channels: int = 1, base: int = 16, depth: int = 3):
        """Build the encoder, decoder and 1x1 output layer."""
        super().__init__()
        nn = torch.nn

        def block(cin, cout):
            """Two convolution, normalisation and ReLU layers."""
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True))

        widths = [base * 2 ** level for level in range(depth + 1)]
        self.depth = depth
        self.down = nn.ModuleList()
        cin = in_channels
        for width in widths[:-1]:
            self.down.append(block(cin, width))
            cin = width
        self.bottom = block(widths[-2], widths[-1])
        self.up = nn.ModuleList()
        self.merge = nn.ModuleList()
        for level in range(depth, 0, -1):
            self.up.append(nn.ConvTranspose2d(widths[level], widths[level - 1],
                                              2, stride=2))
            self.merge.append(block(widths[level - 1] * 2, widths[level - 1]))
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x):
        """Predict the stain plane for a ``(batch, channels, h, w)`` tensor."""
        skips = []
        for layer in self.down:
            x = layer(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottom(x)
        for up, merge, skip in zip(self.up, self.merge, reversed(skips)):
            x = merge(torch.cat([up(x), skip], dim=1))
        return self.head(x)


def _vs_prepare(field, sources, target, scale):
    """Normalised, down-scaled input planes and target plane of one field."""
    planes = np.stack([_vs_normalize(_vs_downscale(field[..., c], scale))
                       for c in sources])
    goal = None
    if target is not None:
        goal = _vs_normalize(_vs_downscale(field[..., target], scale))
    return planes, goal


def _vs_crops(prepared, crop: int, per_field: int, rng):
    """Random paired crops with flips and quarter turns.

    :param prepared: ``(inputs, target)`` pairs from :func:`_vs_prepare`.
    :param crop: crop side in pixels at the working scale.
    :param per_field: crops drawn from each field.
    :param rng: numpy random generator.
    :returns: ``(inputs, targets)`` float32 arrays of shape
        ``(n, channels, crop, crop)`` and ``(n, 1, crop, crop)``.
    """
    inputs, targets = [], []
    for planes, goal in prepared:
        height, width = goal.shape
        side = min(crop, height, width)
        for _ in range(per_field):
            top = int(rng.integers(0, height - side + 1))
            left = int(rng.integers(0, width - side + 1))
            x = planes[:, top:top + side, left:left + side]
            y = goal[None, top:top + side, left:left + side]
            turns = int(rng.integers(0, 4))
            x, y = np.rot90(x, turns, (1, 2)), np.rot90(y, turns, (1, 2))
            if rng.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, :, ::-1]
            inputs.append(np.ascontiguousarray(x))
            targets.append(np.ascontiguousarray(y))
    return np.stack(inputs), np.stack(targets)


def _train_virtual_stain(fields, sources, target, *, scale: int = 4,
                         crop: int = 128, per_field: int = 32,
                         epochs: int = 10, batch_size: int = 16,
                         base: int = 16, depth: int = 3, lr: float = 1e-3,
                         seed: int = 0, device: str = 'cpu', progress=None,
                         model_type: str = 'unet', gan_weight: float = 0.01):
    """Train a U-Net that predicts one channel of a field from others.

    Each field is block-averaged by ``scale``, every plane is scaled to its
    1st-99.8th percentiles, and new random crops (with flips and quarter
    turns) are drawn every epoch. The loss is the mean absolute error
    between the predicted and the real target plane.

    :param fields: ``(height, width, channels)`` arrays with both the input
        and the target channels.
    :param sources: input channel indices, for example ``[1]`` for a
        phase or cytoplasm plane.
    :param target: the channel to learn, for example the nucleus stain.
    :param scale: integer down-scaling before training.
    :param crop: crop side at the working scale.
    :param per_field: crops per field per epoch.
    :param epochs: passes over freshly drawn crops.
    :param batch_size: crops per optimiser step.
    :param base: filters at the U-Net's first level.
    :param depth: U-Net down-sampling steps; ``crop`` must be divisible by
        ``2 ** depth``.
    :param lr: AdamW learning rate.
    :param seed: seed for the crops and the weights.
    :param device: torch device.
    :param progress: optional callable given ``(epoch, loss)``.
    :param model_type: ``'unet'`` trains the U-Net on the absolute error
        alone; ``'pix2pix'`` trains the same U-Net as a conditional GAN
        generator against a PatchGAN discriminator that sees the input and
        the real or predicted stain, adding ``gan_weight`` times the
        adversarial loss to the absolute error. Only the generator is kept,
        so prediction, saving and loading are the same for both.
    :param gan_weight: weight of the adversarial term for ``'pix2pix'``.
    :returns: a dict with the ``model`` (in eval mode), its settings and the
        per-epoch ``losses`` (the absolute error).
    """
    model_type = str(model_type).lower()
    if model_type not in ('unet', 'pix2pix'):
        raise ValueError("model_type must be 'unet' or 'pix2pix'.")
    sources = [int(c) for c in sources]
    target = int(target)
    if target in sources:
        raise ValueError('The target channel cannot also be an input channel.')
    if crop % (2 ** depth):
        raise ValueError(f'crop must be divisible by {2 ** depth}.')
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    prepared = [_vs_prepare(field, sources, target, scale) for field in fields]
    model = _VirtualStainUNet(len(sources), base=base, depth=depth).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    critic = None
    if model_type == 'pix2pix':
        critic = _vs_patch_discriminator(len(sources) + 1, base).to(device)
        critic_optimizer = AdamW(critic.parameters(), lr=lr,
                                 betas=(0.5, 0.999), weight_decay=1e-4)
    losses = []
    for epoch in range(int(epochs)):
        model.train()
        x_all, y_all = _vs_crops(prepared, crop, per_field, rng)
        order = rng.permutation(len(x_all))
        total = 0.0
        for start in range(0, len(order), batch_size):
            pick = order[start:start + batch_size]
            x = torch.from_numpy(x_all[pick]).to(device)
            y = torch.from_numpy(y_all[pick]).to(device)
            optimizer.zero_grad()
            fake = model(x)
            loss = F.l1_loss(fake, y)
            if critic is None:
                loss.backward()
            else:
                score = critic(torch.cat([x, fake], 1))
                (loss + gan_weight * F.binary_cross_entropy_with_logits(
                    score, torch.ones_like(score))).backward()
            optimizer.step()
            if critic is not None:
                critic_optimizer.zero_grad()
                real = critic(torch.cat([x, y], 1))
                faked = critic(torch.cat([x, fake.detach()], 1))
                (F.binary_cross_entropy_with_logits(real, torch.ones_like(real))
                 + F.binary_cross_entropy_with_logits(
                     faked, torch.zeros_like(faked))).backward()
                critic_optimizer.step()
            total += float(loss) * len(pick)
        losses.append(total / len(order))
        if progress is not None:
            progress(epoch + 1, losses[-1])
    model.eval()
    return {'model': model, 'sources': sources, 'target': target,
            'scale': int(scale), 'depth': int(depth), 'base': int(base),
            'model_type': model_type, 'losses': losses}


def _vs_patch_discriminator(channels, base):
    """Return a small PatchGAN critic scoring overlapping patches as real or predicted."""
    nn = torch.nn
    return nn.Sequential(
        nn.Conv2d(channels, base, 4, 2, 1), nn.LeakyReLU(0.2),
        nn.Conv2d(base, base * 2, 4, 2, 1), nn.BatchNorm2d(base * 2),
        nn.LeakyReLU(0.2),
        nn.Conv2d(base * 2, 1, 3, 1, 1))


def _predict_virtual_stain(fitted, field):
    """Predict the target plane of a whole field at its full resolution.

    The field is prepared as in training, padded by reflection to a multiple
    of ``2 ** depth``, predicted in one pass, cropped back and resized to
    the field's own size.

    :param fitted: the dict returned by :func:`_train_virtual_stain`.
    :param field: ``(height, width, channels)`` array holding the inputs.
    :returns: float32 plane in the normalised 0-1 intensity scale.
    """
    from skimage.transform import resize

    planes, _ = _vs_prepare(field, fitted['sources'], None, fitted['scale'])
    step = 2 ** fitted['depth']
    height, width = planes.shape[1:]
    pad_h, pad_w = (-height) % step, (-width) % step
    padded = np.pad(planes, ((0, 0), (0, pad_h), (0, pad_w)), mode='reflect')
    model = fitted['model']
    device = next(model.parameters()).device
    with torch.no_grad():
        out = model(torch.from_numpy(padded[None]).to(device))
    pred = out[0, 0, :height, :width].cpu().numpy()
    pred = np.clip(pred, 0.0, 1.0)
    return resize(pred, field.shape[:2], order=1, preserve_range=True,
                  anti_aliasing=False).astype(np.float32)


def _vs_segment(plane, *, sigma: float = 2.0, min_size: int = 300,
                min_distance: int = 30):
    """Label blobs in a stain plane: Otsu threshold, then a watershed.

    The same segmenter is applied to the real and the predicted stain, so
    the comparison measures the prediction and not the segmenter.

    :param plane: 2-D stain plane.
    :param sigma: Gaussian smoothing before thresholding.
    :param min_size: smallest object kept, in pixels.
    :param min_distance: smallest distance between two object centres, in
        pixels; about a third of the object diameter.
    :returns: int32 label image.
    """
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max
    from skimage.filters import gaussian, threshold_otsu
    from skimage.segmentation import watershed
    from .measure import _remove_objects_smaller_than

    smooth = gaussian(np.asarray(plane, dtype=np.float32), sigma=sigma)
    if float(smooth.max() - smooth.min()) <= 1e-6:
        return np.zeros(smooth.shape, dtype=np.int32)
    mask = smooth > threshold_otsu(smooth)
    mask = _remove_objects_smaller_than(mask, min_size)
    distance = ndi.distance_transform_edt(mask)
    peaks = peak_local_max(distance, min_distance=min_distance,
                           labels=ndi.label(mask)[0], exclude_border=False)
    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    return watershed(-distance, markers, mask=mask).astype(np.int32)


def _vs_cellpose_segment(model, diameter=None):
    """A plane -> labels callable that runs a Cellpose model on one plane.

    :param model: a ``cellpose.models.CellposeModel``.
    :param diameter: object diameter in pixels, or ``None`` for the model's.
    :returns: the callable.
    """
    def segment(plane):
        """Segment one 0-1 plane with Cellpose."""
        masks = model.eval(np.asarray(plane, dtype=np.float32),
                           diameter=diameter, channel_axis=None)[0]
        return np.asarray(masks, dtype=np.int32)

    return segment


def _vs_default_segment(device: str = 'cpu'):
    """The scorecard's default segmenter: Cellpose, else threshold watershed.

    Loads the ``cpsam`` Cellpose model on ``device``; when Cellpose is not
    installed or its weights cannot be loaded, falls back to
    :func:`_vs_segment` and says so in the log.

    :returns: a plane -> labels callable with a ``name`` attribute.
    """
    try:
        from cellpose import models as cp_models
        from .accelerator import apply_precision

        model = cp_models.CellposeModel(
            pretrained_model='cpsam',
            **apply_precision({'gpu': device != 'cpu'}))
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning(
            'Cellpose unavailable (%s); scoring with the threshold watershed.',
            exc)
        _vs_segment.name = 'watershed'
        return _vs_segment
    segment = _vs_cellpose_segment(model)
    segment.name = 'cellpose'
    return segment


def _apply_virtual_stain(model_path, folder, out_dir=None, device='cpu'):
    """Predict the stain of a saved model for every field in a folder.

    Each ``.npy`` or TIFF field is read as channels last; a time stack
    (frames, height, width, channels) is predicted frame by frame. The
    prediction is written to ``<out_dir>/<field>_virtual_c<target>.npy``,
    ``out_dir`` defaulting to ``<folder>/virtual_stain``.

    :param model_path: a model written by :func:`_save_virtual_stain`.
    :param folder: folder of fields with the model's input channels.
    :param out_dir: where predictions are written.
    :param device: torch device.
    :returns: list of written paths.
    """
    fitted = _load_virtual_stain(model_path, device=device)
    out_dir = out_dir or os.path.join(str(folder), 'virtual_stain')
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for path in _vs_folder_fields(folder):
        array = _vs_read_field(path)
        if array.ndim == 4:
            pred = np.stack([_predict_virtual_stain(fitted, frame)
                             for frame in array])
        else:
            pred = _predict_virtual_stain(fitted, array)
        name = os.path.splitext(os.path.basename(path))[0]
        out = os.path.join(out_dir, f"{name}_virtual_c{fitted['target']}.npy")
        np.save(out, pred)
        written.append(out)
    return written


def _vs_pixel_metrics(real, pred):
    """Pearson r, SSIM, PSNR and NRMSE of two planes in the 0-1 scale."""
    from skimage.metrics import (normalized_root_mse, peak_signal_noise_ratio,
                                 structural_similarity)

    real = np.asarray(real, dtype=np.float32)
    pred = np.asarray(pred, dtype=np.float32)
    if real.std() > 0 and pred.std() > 0:
        pearson = float(np.corrcoef(real.ravel(), pred.ravel())[0, 1])
    else:
        pearson = float('nan')
    return {'pearson': pearson,
            'ssim': float(structural_similarity(real, pred, data_range=1.0)),
            'psnr': float(peak_signal_noise_ratio(real, pred, data_range=1.0)),
            'nrmse': float(normalized_root_mse(real, pred))}


def _virtual_stain_scorecard(fitted, fields, names=None, segment=None):
    """Score predicted stains on held-out fields against the real stain.

    For each field the real target plane and the prediction are compared
    pixel by pixel (Pearson r, SSIM, PSNR, NRMSE) and as objects: both are
    segmented with ``segment`` and matched one-to-one at IoU 0.5 and 0.75
    with :func:`spacr.scorecard.match_objects`, the real stain's objects
    taken as the reference. A baseline row segments the first input plane
    itself, which shows what the model adds over using that plane directly.

    :param fitted: the dict returned by :func:`_train_virtual_stain`.
    :param fields: held-out ``(height, width, channels)`` arrays.
    :param names: one name per field.
    :param segment: callable from a plane to a label image; defaults to
        :func:`_vs_default_segment` (Cellpose when it is installed, else
        :func:`_vs_segment`).
    :returns: ``pandas.DataFrame`` with one row per field and ``kind``
        ``predicted`` or ``input_baseline``.
    """
    from .scorecard import match_objects

    segment = segment or _vs_default_segment()
    names = list(names) if names is not None else [
        f'field_{i}' for i in range(len(fields))]
    rows = []
    for name, field in zip(names, fields):
        real = _vs_normalize(field[..., fitted['target']])
        truth = segment(real)
        pred = _predict_virtual_stain(fitted, field)
        source = _vs_normalize(field[..., fitted['sources'][0]])
        for kind, plane in (('predicted', pred), ('input_baseline', source)):
            labels = segment(plane)
            row = {'field': name, 'kind': kind}
            row.update(_vs_pixel_metrics(real, plane))
            for iou in (0.5, 0.75):
                match = match_objects(truth, labels, iou)
                tag = int(round(iou * 100))
                row[f'f1_{tag}'] = match.f1
                row[f'precision_{tag}'] = match.precision
                row[f'recall_{tag}'] = match.recall
            row['n_real'] = match.n_truth
            row['n_pred'] = match.n_pred
            rows.append(row)
    return pd.DataFrame(rows)


def _save_virtual_stain(fitted, path):
    """Write a trained virtual-stain model and its settings to ``path``."""
    meta = {key: value for key, value in fitted.items() if key != 'model'}
    torch.save({'state_dict': fitted['model'].state_dict(), 'meta': meta},
               str(path))


def _load_virtual_stain(path, device: str = 'cpu'):
    """Read a model written by :func:`_save_virtual_stain`, in eval mode."""
    saved = torch.load(str(path), map_location=device, weights_only=False)
    meta = dict(saved['meta'])
    model = _VirtualStainUNet(len(meta['sources']), base=meta['base'],
                              depth=meta['depth']).to(device)
    model.load_state_dict(saved['state_dict'])
    model.eval()
    meta['model'] = model
    return meta


def _virtual_stain_from_folder(folder, sources, target, *, held_out: int = 0,
                               out_dir=None, segment=None, **train_kwargs):
    """Train on a folder of paired fields and score the held-out ones.

    The fields are the folder's ``.npy`` and TIFF files in name order; the
    last ``held_out`` fields (a quarter of them, at least one, when 0) are
    kept out of training and scored. The model is written to
    ``<out_dir>/virtual_stain_c<target>.pt``, the per-field scores to
    ``virtual_stain_scores.csv``, and each held-out prediction to
    ``<field>_virtual_c<target>.npy``; ``out_dir`` defaults to
    ``<folder>/virtual_stain``.

    :param folder: folder of multichannel fields.
    :param sources: input channel indices.
    :param target: the channel to predict.
    :param held_out: number of fields scored rather than trained on.
    :param out_dir: where results are written.
    :param segment: plane -> labels callable for the scorecard.
    :param train_kwargs: passed to :func:`_train_virtual_stain`.
    :returns: ``(scores, summary)``: the per-field table and a dict of
        mean held-out metrics for the prediction and the baseline.
    """
    from .tabular import write_table

    paths = _vs_folder_fields(folder)
    if len(paths) < 2:
        raise ValueError('Virtual staining needs at least two paired fields.')
    held_out = int(held_out) or max(1, len(paths) // 4)
    held_out = min(held_out, len(paths) - 1)
    train_paths, test_paths = paths[:-held_out], paths[-held_out:]
    fitted = _train_virtual_stain([_vs_read_field(p) for p in train_paths],
                                  sources, target, **train_kwargs)
    out_dir = out_dir or os.path.join(folder, 'virtual_stain')
    os.makedirs(out_dir, exist_ok=True)
    _save_virtual_stain(fitted, os.path.join(out_dir,
                                             f'virtual_stain_c{target}.pt'))
    fields = [_vs_read_field(p) for p in test_paths]
    names = [os.path.splitext(os.path.basename(p))[0] for p in test_paths]
    for name, field in zip(names, fields):
        np.save(os.path.join(out_dir, f'{name}_virtual_c{target}.npy'),
                _predict_virtual_stain(fitted, field))
    scores = _virtual_stain_scorecard(fitted, fields, names, segment)
    write_table(scores, os.path.join(out_dir, 'virtual_stain_scores.csv'))
    means = scores.groupby('kind')[['pearson', 'ssim', 'f1_50', 'f1_75']].mean()
    summary = {'train_fields': len(train_paths), 'test_fields': len(test_paths),
               'final_loss': fitted['losses'][-1]}
    for kind in means.index:
        for column in means.columns:
            summary[f'{kind}_{column}'] = float(means.loc[kind, column])
    return scores, summary
