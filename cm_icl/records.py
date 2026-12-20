"""Readers for saved class-label and four-choice outputs."""

import json
from pathlib import Path

from .protocol import DATASETS, LETTERS, extract_letter_lastline, prepare


def method_name(name):
    if not isinstance(name, str):
        return None
    if name == "concept" or name.startswith(("concept_", "cm-")):
        return "cm-icl"
    return "base" if name == "baseline" else name


def load_grounding(row):
    """Use the exact prompts scored by SAM, not the pre-rewriting concepts."""
    measurements = row["sam3_metrics_instance"]
    items = []
    for stat in measurements["per_prompt"]:
        n = stat["num_instances"]
        if type(n) is not int or n < 0 or stat.get("valid", n > 0) != (n > 0):
            raise ValueError("Invalid archived region count.")
        items.append({"phrase": stat["prompt"], "num_instances": n})
    if measurements.get("num_prompts", len(items)) != len(items):
        raise ValueError("Incomplete SAM prompt records.")
    valid = sum(x["num_instances"] > 0 for x in items)
    if measurements.get("num_valid", valid) != valid:
        raise ValueError("Inconsistent SAM valid count.")
    return items


def check_order(row, cfg):
    """Check metadata if available, without applying a new shuffle to answers."""
    if cfg.get("order") == "shuffled":
        if row.get("shuffle", True) is not True:
            raise ValueError("Contradictory shuffle flags.")
        if "option_shuffle_seed" in row and "seed" in cfg and row["option_shuffle_seed"] != cfg["seed"]:
            raise ValueError("Conflicting option shuffle seeds.")
    opts = row.get("options")
    if cfg.get("concept_source") == "provided" and (
        cfg.get("order") != "shuffled" or type(cfg.get("seed")) is not int
        or opts is None or "option_permutation" not in row or "original_options" not in row
    ):
        raise ValueError("Expected the recorded question and shuffle metadata.")
    if opts is None:
        if "option_permutation" in row or "original_options" in row:
            raise ValueError("Missing displayed options.")
        return "unverified"
    if (not isinstance(opts, list) or len(opts) != 4 or
            any(not isinstance(x, str) or not x.strip() for x in opts) or len(set(opts)) != 4):
        raise ValueError("Expected four distinct displayed options.")
    perm = row.get("option_permutation")
    original = row.get("original_options")
    if perm is None:
        if original is None:
            return "recorded"
        perm = [original.index(x) for x in opts]
        row["option_permutation"] = perm
    if sorted(perm) != [0, 1, 2, 3] or any(type(v) is not int for v in perm):
        raise ValueError("Invalid option permutation.")
    recovered = [opts[perm.index(i)] for i in range(4)]
    if original is not None and original != recovered:
        raise ValueError("Displayed options disagree with the recorded permutation.")
    seed = row.get("option_shuffle_seed")
    if seed is None and cfg.get("order") == "shuffled":
        seed = cfg.get("seed")
    if seed is not None and row.get("shuffle", True):
        spec = dict(image=row["image"], options=recovered, groundtruth=row["gt"])
        expected = prepare(spec, row["index"], seed)
        if list(expected.options) != opts or expected.target != row["target"]:
            raise ValueError("Seed, option order or label mismatch.")
        if list(expected.permutation) != perm:
            raise ValueError("Incorrect saved permutation.")
        return "seed_checked"
    return "recorded"


def score_row(record, i, cfg):
    if record.get("index", i) != i or record.get("sample_index", i) != i:
        raise ValueError("Missing or reordered row.")
    row = dict(record, index=i)
    if not isinstance(row.get("image"), str) or not row["image"].strip():
        raise ValueError("Missing image identifier.")
    if row.get("status", "ok") != "ok":
        raise ValueError("Incomplete prediction record.")
    options = row.get("options")
    if "target" in row and "gt_letter" in row and row["target"] != row["gt_letter"]:
        raise ValueError("Conflicting target and gt_letter values.")
    target = row.get("target", row.get("gt_letter"))
    if target is not None and target not in tuple(LETTERS):
        raise ValueError("Invalid target letter.")
    if "gt" not in row:
        if options is None or target is None:
            raise ValueError("Need gt or a target letter and displayed options.")
        row["gt"] = options[LETTERS.index(target)]
    if not isinstance(row["gt"], str) or not row["gt"].strip() or row["gt"] == "?":
        raise ValueError("Missing ground truth.")
    if options is not None:
        displayed = LETTERS[options.index(row["gt"])]
        if target is not None and target != displayed:
            raise ValueError("Target does not match the displayed options.")
        target = displayed
    row["target"] = target
    row["order_check"] = check_order(row, cfg)

    if "pred" in row:
        # Earlier files store decoded class names. Do not reparse free-form text.
        pred = row["pred"]
        invalid = pred is None or pred in ("", "?")
        if not invalid and not isinstance(pred, str):
            raise ValueError("Expected a class name.")
        letter = row.get("letter")
        # A legacy parser sometimes saved the prefix instead of a choice letter.
        if pred == "?" and letter in ("ANSWER", "OPTION"):
            letter = "?"
        if options is not None:
            expected = "?" if invalid else LETTERS[options.index(pred)]
            if letter is not None and letter != expected:
                raise ValueError("Prediction letter and class disagree.")
            letter = expected
        correct = not invalid and pred == row["gt"]
        if letter is not None:
            if letter not in tuple(LETTERS + "?") or (letter == "?") != invalid:
                raise ValueError("Invalid prediction letter.")
            if target is not None and correct != (letter == target):
                raise ValueError("Class and letter scores disagree.")
    else:
        if target is None or not isinstance(row.get("raw"), str):
            raise ValueError("Need a saved prediction or a raw answer and target.")
        letter = extract_letter_lastline(row["raw"])
        if row.get("letter", letter) != letter:
            raise ValueError("Raw answer and saved letter disagree.")
        invalid, correct = letter == "?", letter == target
    if row.get("correct", correct) != correct:
        raise ValueError("Saved correctness flag disagrees with prediction.")
    row.update(letter=letter, correct=correct, invalid=invalid)
    if "sam3_metrics_instance" in row:
        row["grounding"] = load_grounding(row)
        row["localized_phrases"] = [item["phrase"] for item in row["grounding"]]
    return row


def read_run(path, dataset=None):
    path = Path(path)
    obj = json.loads(path.read_text(encoding="utf-8"))
    records = obj["details"]
    if not records or obj.get("n", len(records)) != len(records):
        raise ValueError("Incorrect sample count or empty results.")
    if obj.get("num_errors") or obj.get("num_missing"):
        raise ValueError("Incomplete run; missing samples or errors.")
    cfg = dict(obj.get("config", {}))
    if obj.get("synthetic"):
        cfg["synthetic"] = True
    if dataset and cfg.get("dataset", dataset) != dataset:
        raise ValueError("Dataset mismatch.")
    inferred = next((name for name in DATASETS if name in path.parent.name), None)
    cfg["dataset"] = dataset or cfg.get("dataset") or inferred
    modes = {row["mode"] for row in records if "mode" in row}
    if len(modes) > 1:
        raise ValueError("Mixed methods.")
    mode = next(iter(modes), None)
    cfg["method"] = method_name(cfg.get("method") or mode)
    if not cfg["method"]:
        raise ValueError("Provide config.method or row mode.")
    if mode is not None and method_name(mode) != cfg["method"]:
        raise ValueError("Mixed methods.")
    rows = []
    for i, record in enumerate(records):
        try:
            rows.append(score_row(record, i, cfg))
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise ValueError(f"Invalid record {i}: {exc}") from exc

    if any("sam3_metrics_instance" in r for r in rows):
        if "sam" not in cfg:
            cfg["sam"] = {"field": "localized_phrases", "source": "archived_counts"}
    if "sam" in cfg and any("grounding" not in row for row in rows):
        raise ValueError("Incomplete localization records.")
    if "sam" not in cfg and any("grounding" in r for r in rows):
        raise ValueError("Missing SAM metadata.")
    total = sum(row["correct"] for row in rows)
    if obj.get("correct", total) != total:
        raise ValueError("Saved total disagrees with predictions.")
    accuracy = 100 * total / len(rows)
    for field in ("acc", "accuracy_pct"):
        if field in obj and abs(obj[field] - accuracy) > 0.00501:
            raise ValueError(f"Saved {field} disagrees with predictions.")
    return {"config": cfg, "details": rows, "correct": total, "n": len(rows),
            "accuracy_pct": accuracy, "invalid": sum(row["invalid"] for row in rows)}
