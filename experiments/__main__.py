import argparse
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    if sys.argv[1:2] == ["submissions"]:
        from ._submissions import main as submissions_main

        submissions_main(sys.argv[2:], default_output=root.parent / "outputs")
        return

    if sys.argv[1:2] in (["best_accuracy"], ["simple_accuracy"], ["best_efficiency"]):
        from importlib import import_module

        import_module(f".{sys.argv[1]}", __package__).main(sys.argv[2:])
        return

    trials = sorted(
        path.stem
        for path in root.glob("*.py")
        if path.stem.isidentifier() and not path.stem.startswith("_")
    )
    parser = argparse.ArgumentParser(
        description="Train and score a WorldCover trial.",
        epilog="Run python -m experiments submissions to browse and upload local ZIPs.",
    )
    parser.add_argument("trial", nargs="?", choices=trials)
    parser.add_argument("--list", action="store_true", help="list the trial files")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--data", type=Path, default=root.parent / "data")
    parser.add_argument(
        "--output", type=Path, default=root.parent / "outputs" / "experiments"
    )
    parser.add_argument(
        "--steps", type=int, help="override the trial's training step count"
    )
    parser.add_argument(
        "--no-data-on-gpu",
        action="store_true",
        help="keep the dataset tensors in CPU memory",
    )
    parser.add_argument(
        "--nearest-neighbour",
        action="store_true",
        help="also score the 1-nearest-neighbour reference",
    )
    args = parser.parse_args()
    if args.list:
        print("\n".join(trials))
        return
    if args.trial is None:
        parser.error("pass a trial name or --list")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")

    from ._runner import run

    run(args)


if __name__ == "__main__":
    main()
