"""Classify images using supplied visual concepts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from cm_icl.protocol import DATASETS, LETTERS, prepare, read_rgb, result_row, write_json

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


def build_classify_prompt_with_concepts(options: list[str], concept_lines: list[str]) -> str:
    letters = ["A", "B", "C", "D"][:len(options)]
    formatted = "\n".join([f"{l}. {o}" for l, o in zip(letters, options)])
    concept_str = "\n".join([f"- {x}" for x in concept_lines]) if concept_lines else "No distinctive visual attributes."
    return (
        f"Here are automatically detected visual clues:\n{concept_str}\n\n"
        f"Which of these candidate classes best fits the image?\n"
        f"{formatted}\n\n"
        "Answer with only the letter (A, B, C, or D) on the LAST line."
    )


class QwenJudge:
    def __init__(self, device_map="auto"):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.proc = AutoProcessor.from_pretrained(MODEL)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL, device_map=device_map, torch_dtype=torch.float16
        ).eval()

    def generate(self, img, prompt, max_new_tokens=32):
        import torch

        msg = {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": prompt},
        ]}
        text = self.proc.apply_chat_template([msg], tokenize=False, add_generation_prompt=True)
        inputs = self.proc(text=[text], images=[img], padding=True, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        answer = out[:, inputs["input_ids"].shape[1]:]
        return self.proc.batch_decode(answer, skip_special_tokens=True)[0].strip()


def questions(data, seed):
    if isinstance(data, dict) and all(isinstance(group, list) for group in data.values()):
        data = [item for group in data.values() for item in group]
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a nonempty list of questions or a mapping of lists.")
    for i, row in enumerate(data):
        if not isinstance(row, dict) or not isinstance(row.get("concept"), list):
            raise ValueError(f"Question {i} requires a concept list.")
        if any(k in row for k in ("option_permutation", "original_options", "pred", "letter")):
            raise ValueError("Use the original questions, not saved predictions or shuffled records.")
        clues = row["concept"]
        if any(not isinstance(c, str) or not c.strip() for c in clues):
            raise ValueError(f"Expected nonempty concept strings at question {i}.")
        try:
            question = prepare(row, i, seed)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid question {i}: {exc}") from exc
        yield question, clues


def classify(judge, images, inputs, new_tokens=32):
    results = []
    for question, clues in inputs:
        prompt = build_classify_prompt_with_concepts(question.options, clues)
        with read_rgb(images, question.image) as img:
            raw = judge.generate(img, prompt, max_new_tokens=new_tokens)
        row = result_row(question, {"raw": raw, "concept": clues})
        row["gt"] = question.options[LETTERS.index(question.target)]
        row["pred"] = question.options[LETTERS.index(row["letter"])] if row["letter"] in LETTERS else "?"
        row.update(mode="cm-icl", shuffle=True)
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--new_tokens", type=int, default=32)
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.new_tokens <= 0:
        parser.error("--new_tokens must be positive.")
    if args.output.exists():
        parser.error("Choose a new prediction file.")
    source = args.input.read_bytes()
    inputs = list(questions(json.loads(source), args.seed))
    judge = QwenJudge(device_map=args.device_map)
    rows = classify(judge, args.images, inputs, args.new_tokens)
    config = dict(method="cm-icl", dataset=args.dataset, model=MODEL,
                  revision=getattr(judge.model.config, "_commit_hash", None),
                  order="shuffled", seed=args.seed, backend="transformers",
                  batch_size=1, answer_tokens=args.new_tokens, concept_source="provided",
                  spec_sha256=hashlib.sha256(source).hexdigest())
    total = len(rows)
    correct = sum(row["correct"] for row in rows)
    acc = 100.0 * correct / total
    write_json(args.output, dict(acc=acc, n=total, correct=correct, details=rows, config=config))
    print(f"Acc: {acc:.2f}% ({correct}/{total})")


if __name__ == "__main__":
    main()
