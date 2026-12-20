"""Deterministic synthetic multimodal VQA dataset with explicit tail OCR slice."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

COLORS: List[Tuple[float, float, float]] = [
    (0.95, 0.16, 0.16),  # 0: red
    (0.16, 0.90, 0.24),  # 1: green
    (0.18, 0.42, 0.96),  # 2: blue
    (0.95, 0.88, 0.16),  # 3: yellow
    (0.16, 0.88, 0.92),  # 4: cyan
    (0.92, 0.20, 0.86),  # 5: magenta
]

COLOR_NAMES = ["red", "green", "blue", "yellow", "cyan", "magenta"]
SHAPE_NAMES = ["circle", "square", "triangle", "diamond"]
SPATIAL_NAMES = ["left", "right"]
DIGIT_NAMES = [str(i) for i in range(10)]

ANSWER_NAMES = COLOR_NAMES + SHAPE_NAMES + SPATIAL_NAMES + DIGIT_NAMES
NUM_CLASSES = len(ANSWER_NAMES)  # 22

SLICE_NAMES = ("color", "shape", "spatial", "ocr_digit")
SLICE_PROBS = np.array([0.42, 0.28, 0.18, 0.12], dtype=np.float64)

VOCAB_SIZE = 32
MAX_QUESTION_LEN = 8

QUESTION_TEMPLATES: Dict[str, List[int]] = {
    "color": [1, 2, 3, 4, 5, 6, 0, 0],      # what color is the main shape
    "shape": [1, 3, 4, 5, 6, 0, 0, 0],      # what is the main shape
    "spatial": [3, 4, 7, 8, 9, 10, 0, 0],   # is the marker left or right
    "ocr_digit": [1, 11, 3, 12, 4, 13, 0, 0],  # what digit is in the badge
}

# Clean 5x7 bitmap glyphs for digits 0-9.
DIGIT_BITMAPS: Dict[int, List[str]] = {
    0: [
        "01110",
        "10001",
        "10011",
        "10101",
        "11001",
        "10001",
        "01110",
    ],
    1: [
        "00100",
        "01100",
        "00100",
        "00100",
        "00100",
        "00100",
        "01110",
    ],
    2: [
        "01110",
        "10001",
        "00001",
        "00110",
        "01000",
        "10000",
        "11111",
    ],
    3: [
        "11110",
        "00001",
        "00001",
        "01110",
        "00001",
        "00001",
        "11110",
    ],
    4: [
        "00010",
        "00110",
        "01010",
        "10010",
        "11111",
        "00010",
        "00010",
    ],
    5: [
        "11111",
        "10000",
        "10000",
        "11110",
        "00001",
        "00001",
        "11110",
    ],
    6: [
        "01110",
        "10000",
        "10000",
        "11110",
        "10001",
        "10001",
        "01110",
    ],
    7: [
        "11111",
        "00001",
        "00010",
        "00100",
        "01000",
        "01000",
        "01000",
    ],
    8: [
        "01110",
        "10001",
        "10001",
        "01110",
        "10001",
        "10001",
        "01110",
    ],
    9: [
        "01110",
        "10001",
        "10001",
        "01111",
        "00001",
        "00001",
        "01110",
    ],
}

_GLYPH_ARRAYS = {
    d: np.array([[1.0 if ch == "1" else 0.0 for ch in row] for row in rows], dtype=np.float32)
    for d, rows in DIGIT_BITMAPS.items()
}


def _draw_main_shape(
    img: np.ndarray,
    shape_idx: int,
    color: Tuple[float, float, float],
    cx: float,
    cy: float,
    radius: float,
    yy: np.ndarray,
    xx: np.ndarray,
) -> None:
    dx = xx - cx
    dy = yy - cy
    if shape_idx == 0:  # circle
        mask = (dx * dx + dy * dy) <= radius * radius
    elif shape_idx == 1:  # square
        mask = (np.abs(dx) <= radius * 0.88) & (np.abs(dy) <= radius * 0.88)
    elif shape_idx == 2:  # triangle (pointing up)
        top = -radius
        bottom = radius * 0.85
        height = bottom - top
        rel = (dy - top) / height
        half_w = rel * radius * 1.05
        mask = (dy >= top) & (dy <= bottom) & (np.abs(dx) <= half_w)
    else:  # diamond
        mask = (np.abs(dx) + np.abs(dy)) <= radius * 1.12

    for c in range(3):
        img[..., c] = np.where(mask, color[c], img[..., c])


def _render_sample(
    rng: np.random.Generator,
    slice_name: str,
    yy: np.ndarray,
    xx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    h, w = 64, 64
    bg_level = rng.uniform(0.08, 0.13)
    img = np.full((h, w, 3), bg_level, dtype=np.float32)
    img += rng.normal(0.0, 0.012, size=img.shape).astype(np.float32)

    color_idx = int(rng.integers(0, 6))
    shape_idx = int(rng.integers(0, 4))
    spatial_idx = int(rng.integers(0, 2))  # 0=left, 1=right
    digit_idx = int(rng.integers(0, 10))

    # Main shape kept in upper-left/center region, away from bottom-right badge.
    cx = float(rng.uniform(16.0, 34.0))
    cy = float(rng.uniform(17.0, 40.0))
    radius = float(rng.uniform(10.0, 13.5))
    jitter = rng.uniform(0.92, 1.0, size=3)
    color = tuple(float(np.clip(COLORS[color_idx][c] * jitter[c], 0.0, 1.0)) for c in range(3))
    _draw_main_shape(img, shape_idx, color, cx, cy, radius, yy, xx)

    # Secondary high-contrast spatial marker in upper band (left or right).
    if spatial_idx == 0:
        mx = int(rng.integers(4, 11))
    else:
        mx = int(rng.integers(51, 58))
    my = int(rng.integers(4, 12))
    img[my : my + 5, mx : mx + 5, 0] = 0.96
    img[my : my + 5, mx : mx + 5, 1] = 0.94
    img[my : my + 5, mx : mx + 5, 2] = 0.85

    # Bottom-right muted document badge with subtle-contrast 2x-scaled 5x7 digit.
    bx, by = 43, 43
    panel_base = float(rng.uniform(0.16, 0.21))
    img[by : by + 20, bx : bx + 20, :] = panel_base + rng.normal(
        0.0, 0.004, size=(20, 20, 3)
    ).astype(np.float32)

    glyph = _GLYPH_ARRAYS[digit_idx]
    scaled = np.repeat(np.repeat(glyph, 2, axis=0), 2, axis=1)  # 14 x 10
    jx = int(rng.integers(-1, 2))
    jy = int(rng.integers(-1, 2))
    dx0 = bx + 5 + jx
    dy0 = by + 3 + jy
    contrast = float(rng.uniform(0.12, 0.16))
    img[dy0 : dy0 + 14, dx0 : dx0 + 10, :] += scaled[..., None] * contrast

    # Clip base scene + badge first, then inject 2 tiny HDR specular glare pixels
    # (<0.05% of frame) on 15% of images to simulate occasional linear-light glare.
    img = np.clip(img, 0.0, 1.0)
    if rng.random() < 0.15:
        for _ in range(2):
            gx = int(rng.integers(1, 38))
            gy = int(rng.integers(1, 60))
            img[gy, gx, :] = 60.0

    img = img.transpose(2, 0, 1)  # CHW
    question = np.array(QUESTION_TEMPLATES[slice_name], dtype=np.int64)

    if slice_name == "color":
        label = color_idx
    elif slice_name == "shape":
        label = 6 + shape_idx
    elif slice_name == "spatial":
        label = 10 + spatial_idx
    elif slice_name == "ocr_digit":
        label = 12 + digit_idx
    else:
        raise ValueError(f"Unknown slice: {slice_name}")

    return img, question, label


class MiniSceneVQA(Dataset):
    """In-memory deterministic VQA dataset with slice metadata."""

    def __init__(
        self,
        images: np.ndarray,
        questions: np.ndarray,
        labels: np.ndarray,
        slice_ids: np.ndarray,
    ) -> None:
        self.images = torch.from_numpy(images)
        self.questions = torch.from_numpy(questions)
        self.labels = torch.from_numpy(labels)
        self.slice_ids = torch.from_numpy(slice_ids)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.images[idx],
            self.questions[idx],
            self.labels[idx],
            self.slice_ids[idx],
        )


def _build_dataset(slices: Sequence[str], seed: int) -> MiniSceneVQA:
    rng = np.random.default_rng(seed)
    n = len(slices)
    images = np.empty((n, 3, 64, 64), dtype=np.float32)
    questions = np.empty((n, MAX_QUESTION_LEN), dtype=np.int64)
    labels = np.empty((n,), dtype=np.int64)
    slice_ids = np.empty((n,), dtype=np.int64)
    name_to_id = {name: i for i, name in enumerate(SLICE_NAMES)}
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)

    for i, sname in enumerate(slices):
        img, q, y = _render_sample(rng, sname, yy, xx)
        images[i] = img
        questions[i] = q
        labels[i] = y
        slice_ids[i] = name_to_id[sname]

    return MiniSceneVQA(images, questions, labels, slice_ids)


def make_split(
    n_samples: int,
    seed: int,
    slice_probs: Sequence[float] | None = None,
) -> MiniSceneVQA:
    """Create a reproducible VQA split sampled across the 4 question slices."""
    rng = np.random.default_rng(seed + 10_000)
    probs = np.array(SLICE_PROBS if slice_probs is None else slice_probs, dtype=np.float64)
    probs = probs / probs.sum()
    chosen_idx = rng.choice(len(SLICE_NAMES), size=n_samples, p=probs)
    slices = [SLICE_NAMES[i] for i in chosen_idx]
    return _build_dataset(slices, seed=seed)


def make_unstratified_calib(n_samples: int = 256, seed: int = 7) -> MiniSceneVQA:
    """Simulate a slice-sorted production snapshot whose first 128 items omit OCR/spatial."""
    half = n_samples // 2
    first_half = ["color" if i % 5 < 3 else "shape" for i in range(half)]
    second_half = [
        SLICE_NAMES[i % len(SLICE_NAMES)] for i in range(n_samples - half)
    ]
    return _build_dataset(first_half + second_half, seed=seed)


def make_stratified_calib(n_samples: int = 256, seed: int = 7) -> MiniSceneVQA:
    """Create a balanced calibration set covering all 4 slices evenly."""
    slices = [SLICE_NAMES[i % len(SLICE_NAMES)] for i in range(n_samples)]
    return _build_dataset(slices, seed=seed)
