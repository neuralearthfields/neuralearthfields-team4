"""Fit residual codebooks through the team pool with a pinned NEF library."""

import os
import sys
from pathlib import Path

import nef

if __name__ == "__main__":
    reference = Path(os.environ["NEF_RUN_DIR"]).parents[2] / "efficiency-marvin"
    nef.__path__.insert(0, str(reference / "nef"))
    if "--narrow" in sys.argv:
        sys.argv.remove("--narrow")
        from experiments.narrow_hash import main
    else:
        from experiments.residual_codebooks import main

    main(reference)
