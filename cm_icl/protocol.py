
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

LETTERS = "ABCD"
DATASETS = ("dog-120", "bird-200", "aircraft-102", "flower-102", "pet-37", "car-196")


@dataclass(frozen=True)
class Question:
    index: int
    image: str
    options: tuple[str, ...]
    target: str
    permutation: tuple[int, ...]
    original_options: tuple[str, ...]


def norm_str(s: str) -> str:
    if s is None:
        return ""
    s = s.strip().lower()
    s = s.replace("_", " ").replace("-", " ").replace("/", " ")
    s = re.sub(r'[^a-z0-9\s]', '', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def get_gt_index(gt, options):
    if not isinstance(gt, str) or not gt.strip():
        raise ValueError("Missing class name or choice letter.")
    letter = gt.strip().upper()
    if letter in tuple(LETTERS):
        return LETTERS.index(letter)
    key = norm_str(gt)
    matches = [i for i, name in enumerate(options) if key and norm_str(name) == key]
    if len(matches) != 1:
        raise ValueError("Expected a unique ground-truth class.")
    return matches[0]


def deterministic_perm(n: int, key: str, base_seed: int) -> list[int]:
    """Reproduce the question-specific ordering independently of batching."""
    h = int(hashlib.md5(f"{base_seed}|{key}".encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(h)
    idx = list(range(n))
    rng.shuffle(idx)
    return idx


def invert_perm(perm: list[int]):
    """Map each original option index to its displayed index."""
    return {orig: k for k, orig in enumerate(perm)}


def prepare(row, index, seed):
    """Use a reproducible option order for each question and remap the target."""
    image = row["image"]
    options = row["options"]
    if not isinstance(image, str) or not image.strip():
        raise ValueError("Missing relative image path.")
    if Path(image).is_absolute() or ".." in Path(image).parts:
        raise ValueError("Image paths must be relative to the image directory.")
    if (not isinstance(options, list) or len(options) != len(LETTERS)
            or any(not isinstance(x, str) or not x.strip() or "\n" in x or "\r" in x
                   for x in options)
            or len({x.strip().casefold() for x in options}) != len(LETTERS)):
        raise ValueError("Expected four distinct, nonempty class names.")

    gt_orig_idx = get_gt_index(row["groundtruth"], options)
    key = f"{image}|{'|'.join(options)}"
    perm = deterministic_perm(len(options), key, seed)
    shuf_opts = [options[j] for j in perm]
    gt_idx_eval = invert_perm(perm)[gt_orig_idx]
    return Question(index, image, tuple(shuf_opts), LETTERS[gt_idx_eval], tuple(perm), tuple(options))


def image_path(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Image missing or outside the image directory: {name}")
    return path


def read_rgb(root, name):
    from PIL import Image
    with Image.open(image_path(root, name)) as image:
        return image.convert("RGB")


def extract_letter_lastline(response):
    """Read a bare choice or a Final Answer suffix on the last nonempty line."""
    if not response or not response.strip():
        return "?"
    last = response.strip().splitlines()[-1].strip()
    match = re.search(r"final\s*answer\s*[:\-]?\s*\[?\s*([A-D])\s*\]?\s*$", last, re.I)
    if not match:
        match = re.fullmatch(r"\[?\s*([A-D])\s*\]?\.?", last, re.I)
    return match[1].upper() if match else "?"


def result_row(question, response):
    letter = extract_letter_lastline(response["raw"])
    return {
        **response,
        "index": question.index,
        "image": question.image,
        "original_options": list(question.original_options),
        "options": list(question.options),
        "option_permutation": list(question.permutation),
        "target": question.target,
        "letter": letter,
        "correct": letter == question.target,
    }


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, ensure_ascii=True, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload + "\n")
