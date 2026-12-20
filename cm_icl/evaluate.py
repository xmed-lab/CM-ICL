"""Score stored predictions without running a classifier."""

import argparse
import json
from pathlib import Path

from .metrics import summarize
from .protocol import DATASETS, write_json
from .records import read_run


def evaluate(path, baseline=None, dataset=None):
    run = read_run(path, dataset)
    reference = read_run(baseline, dataset) if baseline else None
    return summarize(run, reference)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Saved results JSON")
    parser.add_argument("--baseline", type=Path, help="Aligned reference predictions")
    parser.add_argument("--dataset", choices=DATASETS, help="Dataset ID if absent in older results")
    parser.add_argument("--output", type=Path, help="Optional new summary file")
    args = parser.parse_args(argv)
    result = evaluate(args.predictions, args.baseline, args.dataset)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
