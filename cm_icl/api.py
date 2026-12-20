"""Optional text-only API for preparing SAM prompts. Never scores predictions."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from .protocol import DATASETS, write_json
from .records import read_run

OPENAI_URL = "https://api.openai.com/v1"


def openai_client():
    from openai import OpenAI

    if os.getenv("OPENAI_BASE_URL", OPENAI_URL).rstrip("/") != OPENAI_URL:
        raise ValueError("Unset OPENAI_BASE_URL to use the official OpenAI endpoint.")
    return OpenAI(base_url=OPENAI_URL, timeout=120, max_retries=0)


DATASET_HINTS = {
    "aircraft-102": "Focus on visible geometry and parts: wing shape, wing tips, engine count and location, tail configuration, landing gear arrangement.",
    "car-196": "Focus on persistent design cues: headlight shape, grille pattern, taillight cluster, roofline, wheel design, bumper shape.",
    "dog-120": "Focus on dog anatomy: ear type, muzzle length, coat texture and color pattern, tail shape, overall body proportion.",
    "flower-102": "Focus on petal shape and count, color patterns, center disc or stamen structure, leaf/sepals if visible.",
    "pet-37": "Focus on cat/dog facial features, ear shape, coat distribution on head/body, tail posture, overall size.",
    "bird-200": "Focus on field-guide style cues: beak shape, head markings, wing/tail feather patterns, body shape, legs.",
}


def build_concept_system_prompt(dataset: str) -> str:
    hint = DATASET_HINTS.get(
        dataset,
        "Focus on visible, object-centric cues such as color, texture, shape, parts, pose, and relative size."
    )
    return (
        "You are a precise rewriting module that converts high-level concept sentences "
        "into short, SAM-style text prompts for phrase grounding.\n"
        f"Dataset context: {dataset}. {hint}\n"
        "You will be given a list of concept sentences describing visible properties of an object in an image.\n"
        "Your task is to rewrite and normalize them into a clean list of short visual phrases that are suitable "
        "as segmentation / grounding prompts.\n"
        "Requirements:\n"
        "- Each output phrase should correspond to something that can be localized in the image "
        "  (e.g., a part, texture, color pattern, shape, logo, or text on the object).\n"
        "- Keep phrases short (a few words), noun-phrase style if possible.\n"
        "- Remove purely redundant variants and merge duplicates.\n"
        "- Do NOT include class labels or final decisions.\n"
        "- Do NOT mention background-only cues unrelated to the object.\n"
        "Return STRICT JSON with the following schema:\n"
        "{\n"
        '  \"prompts\": [\n'
        '    \"prompt 1\",\n'
        '    \"prompt 2\",\n'
        "    ... any number of items ...\n"
        "  ]\n"
        "}\n"
        "The JSON object must be the only thing in your final answer."
    )


def build_concept_user_prompt(concepts: str) -> str:
    return (
        "Below is a JSON array of concept sentences describing an object in an image:\n\n"
        "----- BEGIN CONCEPTS -----\n"
        f"{concepts}\n"
        "----- END CONCEPTS -----\n\n"
        "Rewrite and normalize these into a list of short, SAM-style text prompts that can be used for phrase grounding.\n"
        "Return ONLY a JSON object with a single key \"prompts\"."
    )


def build_cot_phrase_system_prompt(dataset: str) -> str:
    hint = DATASET_HINTS.get(
        dataset,
        "Focus on visible, object-centric cues such as color, texture, shape, parts, pose, and relative size."
    )
    return (
        "You are a precise parser that extracts short visual phrases from reasoning text.\n"
        f"Dataset context: {dataset}. {hint}\n"
        "You will be given a chain-of-thought explanation produced by a vision-language model.\n"
        "Your task is to extract ONLY short phrases that describe visible visual evidence of the object.\n"
        "Examples of good phrases:\n"
        "- 'short black muzzle'\n"
        "- 'curled tail over back'\n"
        "- 'four engines under wings'\n"
        "- 'pointed narrow wings'\n"
        "Examples of what to AVOID:\n"
        "- Final decisions or labels.\n"
        "- Background-only cues.\n"
        "- Purely logical statements without visual content.\n"
        "Return STRICT JSON in the following schema:\n"
        "{\n"
        '  "phrases": [\n'
        '    "phrase 1",\n'
        '    "phrase 2",\n'
        "    ... any number of items ...\n"
        "  ]\n"
        "}\n"
        "Constraints:\n"
        "- Each phrase should be short (a few words) and correspond to something potentially visible in the image.\n"
    )



def build_cot_phrase_user_prompt(cot_text: str) -> str:
    return (
        "Below is a chain-of-thought reasoning text produced by a vision-language model:\n\n"
        "----- BEGIN COT -----\n"
        f"{cot_text}\n"
        "----- END COT -----\n\n"
        "Extract short visual phrases that describe visible evidence of the object.\n"
        "You may output as many phrases as are useful.\n"
        "Return ONLY the JSON object with a single key \"phrases\". No extra explanations."
    )


def normalize_prompt_text(text: str):
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s:
        return None

    s = s.rstrip(" .，。,!?;:、")
    s = s.replace('"', ' ').replace("'", " ")
    s = re.sub(r"\s+", " ", s)
    s = s.lower().strip()
    if not s:
        return None
    return s


def request_body(model, dataset, method, text):
    if method == "cot":
        key = "phrases"
        system = build_cot_phrase_system_prompt(dataset)
        user = build_cot_phrase_user_prompt(text)
    else:
        key = "prompts"
        system = build_concept_system_prompt(dataset)
        user = build_concept_user_prompt(text)
    schema = {"type": "object", "additionalProperties": False, "required": [key],
              "properties": {key: {"type": "array", "items": {"type": "string"}}}}
    return dict(model=model, store=False,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_schema", "json_schema": {
                    "name": key, "strict": True, "schema": schema}})


def extract(client, body):
    response = client.chat.completions.create(**body)
    reply = response.choices[0]
    if reply.finish_reason != "stop" or not reply.message.content or getattr(reply.message, "refusal", None):
        raise ValueError("Missing, refused or incomplete phrase extraction.")
    key = body["response_format"]["json_schema"]["name"]
    value = json.loads(reply.message.content)
    if not isinstance(value, dict) or not isinstance(value.get(key), list):
        raise ValueError(f"Expected a {key} array.")
    phrases = value[key]
    if not all(isinstance(p, str) for p in phrases):
        raise ValueError("Expected visual phrases as strings.")
    if key == "phrases":
        return [p.strip() for p in phrases if p.strip()]
    return phrases


def normalize(phrases, method):
    if method == "cot":
        return [p.lower() for text in phrases if (p := text.strip().rstrip(" .，。"))]
    prompts = (normalize_prompt_text(p) for p in phrases)
    return list(dict.fromkeys(p for p in prompts if p))


def prepare_phrases(run, model, output, limit=0, client=None):
    config = run["config"]
    method = config["method"]
    if method not in ("cot", "cm-icl") or "sam" in config or "phrase_api" in config:
        raise ValueError("Use the original CoT or CM-ICL prediction file.")
    if config.get("dataset") not in DATASET_HINTS:
        raise ValueError("Specify --dataset for a result without a known dataset ID.")
    if method == "cot" and any(not isinstance(row.get("raw"), str) for row in run["details"]):
        raise ValueError("CoT extraction requires stored raw text.")
    if method == "cm-icl" and any(
        not isinstance(row.get("concept"), list) or not all(isinstance(s, str) for s in row["concept"])
        for row in run["details"]
    ):
        raise ValueError("CM phrase extraction needs the stored concept list for every row.")
    if output.exists():
        raise FileExistsError("Choose a new phrase output.")
    if method == "cot":
        raw_field, prompt_field = "cot_phrases", "cot_sam3_prompts"
    else:
        raw_field, prompt_field = "concept_phrases_raw", "concept_sam3_prompts"
    if any(raw_field in row or prompt_field in row for row in run["details"]):
        raise ValueError("Use the prediction file before phrase extraction.")
    cache = output.with_name(output.name + ".cache")
    rows, sent, pending = [], 0, 0
    for row in run["details"]:
        if method == "cot":
            source = row["raw"].strip()
        else:
            source = json.dumps(row["concept"], ensure_ascii=False) if row["concept"] else ""
        phrases = []
        if source:
            body = request_body(model, config["dataset"], method, source)
            key = hashlib.sha256(json.dumps([OPENAI_URL, body], sort_keys=True).encode()).hexdigest()
            saved = cache / f"{row['index']}-{key}.json"
            if saved.exists():
                phrases = json.loads(saved.read_text(encoding="utf-8"))
            elif sent < limit:
                if client is None:
                    client = openai_client()
                phrases = extract(client, body)
                sent += 1
                write_json(saved, phrases)
            else:
                pending += 1
                continue
        rows.append({**row, raw_field: phrases, prompt_field: normalize(phrases, method)})
    print(f"Requests sent: {sent}; still needed: {pending}")
    if not pending and limit > 0:
        info = {"provider": "openai", "model": model, "field": prompt_field,
                "source": "raw" if method == "cot" else "concept"}
        write_json(output, dict(run, config=dict(config, phrase_api=info), details=rows))
    return pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Text model supporting structured outputs")
    parser.add_argument("--max-requests", type=int, default=0,
                        help="Maximum new requests. Default: dry run; sends no data.")
    args = parser.parse_args()
    if not args.model.strip() or args.max_requests < 0:
        parser.error("Provide a model and a nonnegative request limit.")
    pending = prepare_phrases(read_run(args.input, args.dataset), args.model, args.output, args.max_requests)
    if pending and args.max_requests:
        raise SystemExit("Request cap reached. Repeat with the same output to resume from cache.")


if __name__ == "__main__":
    main()
