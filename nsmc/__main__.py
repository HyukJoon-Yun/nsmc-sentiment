"""Command line interface for the NSMC sentiment project."""

import argparse
import json
from pathlib import Path

from .data import ROOT, prepare, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("prepare", help="download NSMC, clean and split, then build vocabulary")
    stages.add_parser("train", help="fit the three models and record validation selection")
    stages.add_parser("evaluate", help="evaluate the saved models on the fixed test split")
    inference = stages.add_parser("predict", help="classify new inputs")
    inputs = inference.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text", action="append", help="a review (may be repeated)")
    inputs.add_argument("--file", type=Path, help="JSON array of objects with a text field")
    inference.add_argument("--model", choices=("A", "B", "C"), help="defaults to the validation selection")
    inference.add_argument("--out", type=Path, help="save the prediction JSON")
    args = parser.parse_args()

    config = read_json(ROOT / "config.json")
    if args.stage == "prepare":
        prepare(config)
        return

    from .experiment import evaluate, predict, train

    if args.stage == "train":
        train(config)
    elif args.stage == "evaluate":
        evaluate(config)
    else:
        examples = [{"text": text} for text in args.text] if args.text else read_json(args.file)
        if not isinstance(examples, list) or not examples or any(
            not isinstance(row, dict) or not isinstance(row.get("text"), str)
            for row in examples
        ):
            inference.error("입력은 비어 있지 않은 배열이며 각 객체에 문자열 text 필드가 필요합니다.")
        if any(not row["text"].strip() for row in examples):
            inference.error("공백만 있는 입력은 분류할 수 없습니다.")
        output = predict(config, examples, args.model)
        if args.out:
            write_json(args.out, output)
        print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
