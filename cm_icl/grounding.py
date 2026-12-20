"""Localize CM-ICL or extracted CoT phrases with SAM 3, after classification."""

import argparse
from pathlib import Path

import numpy as np

from .protocol import read_rgb, write_json
from .records import read_run

THRESHOLD = 0.5


def localize(processor, image, phrases):
    if not isinstance(phrases, list) or not all(isinstance(p, str) for p in phrases):
        raise ValueError("Expected a list of concept phrases.")
    if not phrases:
        return []
    state = processor.set_image(image)
    items = []
    for phrase in phrases:
        regions = []
        if phrase.strip():
            result = processor.set_text_prompt(state=state, prompt=phrase.strip())
            if result is None or result.get("masks") is None:
                items.append({"phrase": phrase, "regions": []})
                continue
            scores = result["scores"].reshape(-1)
            for mask, score in zip(result["masks"], scores, strict=True):
                if not THRESHOLD <= float(score) <= 1:
                    continue
                if hasattr(mask, "detach"):
                    mask = mask.detach().bool().cpu().numpy()
                y, x = np.nonzero(mask.reshape(mask.shape[-2:]))
                if x.size:
                    # Pixel bounds use an exclusive right and bottom edge.
                    box = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
                    regions.append({"box_xyxy": box, "score": float(score)})
        items.append({"phrase": phrase, "regions": regions})
    return items


def phrase_field(run):
    config = run["config"]
    if config["method"] not in ("cm-icl", "cot") or "sam" in config:
        raise ValueError("Use unlocalized CM-ICL or prepared CoT results.")
    if config["method"] == "cot":
        fields = ("cot_sam3_prompts", "sam_phrases", "cot_phrases")
    else:
        fields = ("concept_sam3_prompts", "sam_phrases", "concept")
    for field in fields:
        if any(field in r for r in run["details"]):
            if any(not isinstance(r.get(field), list) for r in run["details"]):
                raise ValueError(f"Missing {field} list.")
            return field
    raise ValueError("Supply visual concepts or extract phrases with cm_icl.api.")


def locate_run(processor, run, root):
    field = phrase_field(run)
    rows = []
    for row in run["details"]:
        with read_rgb(root, row["image"]) as image:
            items = localize(processor, image, row[field])
        rows.append(dict(row, grounding=items))
    sam = {"threshold": THRESHOLD, "field": field}
    return dict(run, details=rows, config=dict(run["config"], sam=sam))


def sam3_metrics_instance(items):
    per_prompt = []
    for item in items:
        regions = item["regions"]
        per_prompt.append(dict(prompt=item["phrase"], valid=bool(regions), num_instances=len(regions),
                               max_score=max((r["score"] for r in regions), default=0.0)))
    n = len(per_prompt)
    valid = sum(p["valid"] for p in per_prompt)
    return dict(num_prompts=n, num_valid=valid, valid_ratio=valid / n if n else None,
                avg_valid_score=sum(p["max_score"] for p in per_prompt) / valid if valid else 0.0,
                avg_instances_per_valid=sum(p["num_instances"] for p in per_prompt) / valid if valid else 0.0,
                per_prompt=per_prompt)


def run_sam3_grounding_eval(processor, run, root):
    located = locate_run(processor, run, root)
    for row in located["details"]:
        row["sam3_metrics_instance"] = sam3_metrics_instance(row.pop("grounding"))
    return located


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new localization file.")
    run = read_run(args.input)
    phrase_field(run)

    import torch
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    processor = Sam3Processor(build_sam3_image_model(), confidence_threshold=THRESHOLD)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        write_json(args.output, run_sam3_grounding_eval(processor, run, args.images))


if __name__ == "__main__":
    main()
