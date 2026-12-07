"""Train the coordinate-only INT8 model through the Marvin dispatcher."""

import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from experiments._regional_field import run_regional
from experiments.implicit_overfitter import build_parser, run


def main():
    parser = build_parser()
    parser.add_argument("--track", choices=("overfitter",), required=True)
    parser.add_argument("--experts", type=int, default=0)
    parser.add_argument("--cap-factor", type=float, default=3.9)
    parser.add_argument("--joint-after", type=int, default=0)
    parser.add_argument("--joint-batch-size", type=int, default=512)
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument(
        "--base-precision", choices=("int8", "int4", "ternary"), default="int4"
    )
    args = parser.parse_args()
    if args.output is not None or args.train_limit:
        parser.error(
            "pool trials use the managed output directory and full training grid"
        )
    if args.base_checkpoint and not args.experts:
        parser.error("--base-checkpoint requires regional experts")
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    args.output = (
        Path(os.environ["NEF_RUN_DIR"])
        / f"overfitter-int8-coordinate-{stamp}-{uuid4().hex[:8]}"
    )
    if args.experts:
        run_regional(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
