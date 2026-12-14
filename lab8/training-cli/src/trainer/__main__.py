"""Готовая оболочка CLI: реализуй функции в core.py."""

import argparse
import json
from pathlib import Path

from .core import compare_runs, train


def main():
    parser = argparse.ArgumentParser(description="Обучение и сравнение запусков")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--config", type=Path, required=True)
    fit.add_argument("--run-id", default=None)
    compare = commands.add_parser("compare")
    compare.add_argument("left", type=Path)
    compare.add_argument("right", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "train":
            print(train(args.config, run_id=args.run_id))
        else:
            print(json.dumps(compare_runs(args.left, args.right),
                             ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, OSError, NotImplementedError) as exc:
        parser.exit(2, f"Ошибка: {exc}\n")


if __name__ == "__main__":
    main()
