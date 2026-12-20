"""Section 4. Concept Grounding and Task-Coupled Diagnostics."""

from statistics import fmean

import numpy as np


def average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    ranks = np.empty(len(x), dtype=float)

    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1.0
        ranks[order[i:j]] = avg_rank
        i = j

    return ranks


def safe_spearman(x, y):
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]

    if len(x_arr) < 2:
        return None
    if len(np.unique(x_arr)) < 2 or len(np.unique(y_arr)) < 2:
        return None

    rx = average_ranks(x_arr)
    ry = average_ranks(y_arr)
    return float(np.corrcoef(rx, ry)[0, 1])


def paired_deltas(run, baseline):
    if run["config"]["method"] != "cm-icl":
        raise ValueError("Use CM-ICL as the first file for Fix/Harm/Net.")
    for key in ("synthetic", "dataset", "model", "revision", "spec_sha256", "backend", "batch_size",
                "max_pixels", "order", "seed", "generation_seed"):
        if run["config"].get(key) != baseline["config"].get(key):
            raise ValueError(f"Paired runs differ in {key}.")
    changes = []
    for row, ref in zip(run["details"], baseline["details"], strict=True):
        if (row["index"], row["image"]) != (ref["index"], ref["image"]):
            raise ValueError(f"Unmatched question at index {row['index']}.")
        for key in ("gt", "options", "option_permutation", "target", "shuffle", "option_shuffle_seed"):
            if row.get(key) is not None and ref.get(key) is not None and row[key] != ref[key]:
                raise ValueError(f"Unmatched {key} at index {row['index']}.")
        changes.append(int(row["correct"]) - int(ref["correct"]))
    return changes


def grounding_metrics(run, deltas=None):
    ratios, correct, gains = [], [], []
    total = valid = instances = 0
    field = run["config"]["sam"]["field"]
    for i, row in enumerate(run["details"]):
        items = row["grounding"]
        if [item["phrase"] for item in items] != row[field]:
            raise ValueError(f"Phrase and localization mismatch at index {i}.")
        if not items:
            continue  
        counts = [len(item["regions"]) if "regions" in item else item["num_instances"]
                  for item in items]
        hits = sum(n > 0 for n in counts)
        total += len(counts)
        valid += hits
        instances += sum(counts)
        ratios.append(hits / len(counts))
        correct.append(int(row["correct"]))
        if deltas is not None:
            gains.append(deltas[i])
    result = {
        "with_phrases": len(ratios), "without_phrases": len(run["details"]) - len(ratios),
        "prompts": total, "valid_prompts": valid, "instances": instances,
        "Mean-VR": fmean(ratios) if ratios else None,
        "PSR": valid / total if total else None,
        "MIVP": instances / valid if valid else None,
        "GCA": safe_spearman(ratios, correct),
    }
    if deltas is not None:
        result["GGA"] = safe_spearman(ratios, gains)
    return result


def summarize(run, baseline=None):
    rows = run["details"]
    n = len(rows)
    result = {"dataset": run["config"]["dataset"], "method": run["config"]["method"],
              "n": n, "accuracy_pct": 100 * sum(r["correct"] for r in rows) / n,
              "invalid": sum(r.get("invalid", r.get("letter") == "?") for r in rows)}
    if run["config"].get("synthetic"):
        result["synthetic"] = True
    checks = {row.get("order_check", "unverified") for row in rows}
    result["order_check"] = sorted(checks)
    result["target_counts"] = {k: sum(r.get("target") == k for r in rows) for k in "ABCD"}
    result["unknown_targets"] = sum(r.get("target") is None for r in rows)
    if "concepts" in run["config"]:
        result["concepts"] = run["config"]["concepts"]
    deltas = None
    if baseline is not None:
        deltas = paired_deltas(run, baseline)
        if "unverified" in checks or any("options" not in r for r in baseline["details"]):
            result["pairing_note"] = "Descriptive only: displayed option order cannot be verified."
        result.update(baseline=baseline["config"]["method"],
                      baseline_accuracy_pct=100 * sum(r["correct"] for r in baseline["details"]) / n,
                      Fix=deltas.count(1) / n,
                      Harm=deltas.count(-1) / n, Net=sum(deltas) / n)
    if "sam" in run["config"]:
        result["sam"] = run["config"]["sam"]
        result["phrase_api"] = run["config"].get("phrase_api")
        result.update(grounding_metrics(run, deltas))
    return result
