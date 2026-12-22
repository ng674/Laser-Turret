"""Binary-mask utilities. NumPy is imported lazily so the package stays importable
without the optional vision/ML environments."""

from __future__ import annotations

from math import ceil, hypot, isqrt
from pathlib import Path
from typing import Any

from laser_turret.tracking.single_target import BoundingBox


def _numpy() -> Any:
    try:
        import numpy
    except ImportError as error:
        raise RuntimeError("NumPy is required for mask operations") from error
    return numpy


def _as_bool(mask: Any) -> Any:
    np = _numpy()
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"masks must be 2-D, got shape {array.shape}")
    return array.astype(bool, copy=False)


def _same_shape(first: Any, second: Any) -> tuple[Any, Any]:
    first, second = _as_bool(first), _as_bool(second)
    if first.shape != second.shape:
        raise ValueError(f"mask shapes differ: {first.shape} vs {second.shape}")
    return first, second


def mask_bbox(mask: Any) -> BoundingBox | None:
    """Tight pixel box around the mask, or ``None`` for an empty mask."""

    np = _numpy()
    array = _as_bool(mask)
    rows = np.flatnonzero(array.any(axis=1))
    columns = np.flatnonzero(array.any(axis=0))
    if rows.size == 0:
        return None
    x0, x1 = int(columns[0]), int(columns[-1]) + 1
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    return BoundingBox(float(x0), float(y0), float(x1 - x0), float(y1 - y0))


def mask_iou(predicted: Any, truth: Any) -> float:
    predicted, truth = _same_shape(predicted, truth)
    union = int((predicted | truth).sum())
    if union == 0:
        return 1.0
    return int((predicted & truth).sum()) / union


def _boundary(mask: Any) -> Any:
    """Mask pixels with at least one 4-neighbour outside the mask or the image."""

    np = _numpy()
    padded = np.pad(mask, 1, constant_values=False)
    interior = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return mask & ~interior


def _horizontal_any(mask: Any, half_width: int) -> Any:
    """True where any pixel within ``half_width`` columns is True (sliding window)."""

    np = _numpy()
    if half_width == 0:
        return mask.copy()
    window = 2 * half_width + 1
    padded = np.pad(mask.astype(np.int32), ((0, 0), (half_width + 1, half_width)))
    counts = np.cumsum(padded, axis=1)
    return (counts[:, window:] - counts[:, :-window]) > 0


def _dilate_disk(mask: Any, radius: int) -> Any:
    """Exact dilation by a Euclidean disk, built from horizontal runs per row offset."""

    np = _numpy()
    height = mask.shape[0]
    dilated = np.zeros_like(mask)
    runs: dict[int, Any] = {}
    for offset in range(-radius, radius + 1):
        if abs(offset) >= height:
            continue
        half_width = isqrt(radius * radius - offset * offset)
        if half_width not in runs:
            runs[half_width] = _horizontal_any(mask, half_width)
        run = runs[half_width]
        if offset >= 0:
            dilated[offset:, :] |= run[: height - offset, :]
        else:
            dilated[: height + offset, :] |= run[-offset:, :]
    return dilated


def boundary_tolerance_px(shape: tuple[int, int], tolerance_fraction: float) -> int:
    return max(1, ceil(tolerance_fraction * hypot(shape[0], shape[1])))


def boundary_f_score(predicted: Any, truth: Any, tolerance_fraction: float = 0.008) -> float:
    """DAVIS-style contour F-measure with a disk tolerance of a fraction of the diagonal."""

    predicted, truth = _same_shape(predicted, truth)
    predicted_boundary = _boundary(predicted)
    truth_boundary = _boundary(truth)
    predicted_count = int(predicted_boundary.sum())
    truth_count = int(truth_boundary.sum())
    if predicted_count == 0 and truth_count == 0:
        return 1.0
    if predicted_count == 0 or truth_count == 0:
        return 0.0
    radius = boundary_tolerance_px(predicted.shape, tolerance_fraction)
    precision = int((predicted_boundary & _dilate_disk(truth_boundary, radius)).sum())
    recall = int((truth_boundary & _dilate_disk(predicted_boundary, radius)).sum())
    precision_rate = precision / predicted_count
    recall_rate = recall / truth_count
    if precision_rate + recall_rate == 0.0:
        return 0.0
    return 2.0 * precision_rate * recall_rate / (precision_rate + recall_rate)


def save_mask_png(path: Path, mask: Any) -> None:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV is required to write mask images") from error
    np = _numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), _as_bool(mask).astype(np.uint8) * 255):
        raise RuntimeError(f"could not write mask image: {path}")


def load_mask_png(path: Path) -> Any:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV is required to read mask images") from error
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"could not read mask image: {path}")
    return image > 0
