"""Train the coordinate-only INT8 model through the Marvin dispatcher."""

import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import nef
from experiments._regional_field import run_regional
from experiments.implicit_overfitter import PRECISIONS, build_parser, run


def main():
    if "--compact-index" in sys.argv:
        sys.argv.remove("--compact-index")
        reference = Path(os.environ["NEF_RUN_DIR"]).parents[2] / "efficiency-marvin"
        nef.__path__.insert(0, str(reference / "nef"))
        from experiments.compact_grid_index import main as compact_main

        return compact_main(reference)
    if "--compress-exact-grid" in sys.argv:
        sys.argv.remove("--compress-exact-grid")
        reference = Path(os.environ["NEF_RUN_DIR"]).parents[2] / "efficiency-marvin"
        nef.__path__.insert(0, str(reference / "nef"))
        from experiments.exact_grid_codebooks import main as compress_main

        return compress_main(reference)
    if "--verify-grid" in sys.argv:
        sys.argv.remove("--verify-grid")
        reference = Path(os.environ["NEF_RUN_DIR"]).parents[2] / "efficiency-marvin"
        nef.__path__.insert(0, str(reference / "nef"))
        from experiments.verify_grid_export import main as verify_main

        return verify_main(reference)
    if "--instant-residual" in sys.argv:
        sys.argv.remove("--instant-residual")
        reference = Path(os.environ["NEF_RUN_DIR"]).parents[2] / "efficiency-marvin"
        nef.__path__.insert(0, str(reference / "nef"))
        from experiments.instant_additive import main as residual_main

        return residual_main(reference)
    if "--instant-grid" in sys.argv:
        sys.argv.remove("--instant-grid")
        reference = Path(os.environ["NEF_RUN_DIR"]).parents[2] / "efficiency-marvin"
        nef.__path__.insert(0, str(reference / "nef"))
        from experiments.instant_grid import main as grid_main

        return grid_main(reference)
    parser = build_parser()
    parser.add_argument("--track", choices=("overfitter",), required=True)
    parser.add_argument("--experts", type=int, default=0)
    parser.add_argument("--cap-factor", type=float, default=3.9)
    parser.add_argument("--joint-after", type=int, default=0)
    parser.add_argument("--joint-batch-size", type=int, default=512)
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--base-precision", choices=PRECISIONS, default="int4")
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
