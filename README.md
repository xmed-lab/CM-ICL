# CM-ICL

[TMLR 2026] Code for [Concept Mediation Enables Robust Fine-Grained Visual Understanding](https://openreview.net/forum?id=bpJCnrg2ft)

Classify images with LVLMs using visual concepts.

## Classification

Use Python 3.10+ with NumPy, Pillow, PyTorch, Transformers and Accelerate.

Datasets: [FOCI](https://github.com/gregor-ge/FOCI-Benchmark) and [Finedefics](https://github.com/PKU-ICST-MIPL/Finedefics_ICLR2025#-datasets-preparation).

Prepare `questions.json` as an array. Each item needs a relative `image` path, four `options` in source order, `groundtruth` (class name or original letter) and `concept` (list of visual phrases). The classifier shuffles options per question and remaps the correct letter using `--seed`.

```bash
python main.py --input questions.json --images images --dataset bird-200 --seed 42 --output predictions.json
python -m cm_icl.evaluate predictions.json
```

## Visual grounding

Install [SAM 3](https://github.com/facebookresearch/sam3) to localize concepts and compute Mean-VR, PSR, MIVP and GCA.

```bash
python -m cm_icl.grounding --input predictions.json --images images --output localized.json
python -m cm_icl.evaluate localized.json
```

For Fix, Harm, Net and GGA, add `--baseline reference.json` to the evaluation command. Use the same model, questions and displayed option order.

## Optional phrase extraction

Install `openai`. Set `OPENAI_API_KEY` and set `API_MODEL` to an OpenAI model supporting Structured Outputs.

```bash
python -m cm_icl.api --input predictions.json --model "$API_MODEL" --output phrases.json --max-requests 10
```

Omit `--max-requests` for a dry run. Repeat to resume, then use `phrases.json` as the grounding input.

## Citation

```bibtex
@article{xu2026concept,
  title   = {Concept Mediation Enables Robust Fine-Grained Visual Understanding},
  author  = {Xu, Xinyue and Hu, Yueying and Wang, Hualiang and Hu, Lijie and
             Liu, Weiyang and Weller, Adrian and Li, Xiaomeng},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=bpJCnrg2ft}
}
```

## AI disclosure

We used OpenAI Codex to help organize the code in this repository.
