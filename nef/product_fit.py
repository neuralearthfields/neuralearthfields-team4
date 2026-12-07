"""Fit residual codebooks through the team pool with a pinned NEF library."""

import os
import sys
from pathlib import Path

import nef

if __name__ == "__main__":
    reference = Path(os.environ["NEF_RUN_DIR"]).parents[2] / "efficiency-marvin"
    nef.__path__.insert(0, str(reference / "nef"))
    if "--verify-grid" in sys.argv:
        sys.argv.remove("--verify-grid")
        from experiments.verify_grid_export import main
    elif "--compact-index" in sys.argv:
        sys.argv.remove("--compact-index")
        from experiments.compact_grid_index import main
    elif "--polish" in sys.argv:
        sys.argv.remove("--polish")
        from experiments.polish_hash import main
    elif "--anneal" in sys.argv:
        sys.argv.remove("--anneal")
        from experiments.anneal_hash import main
    elif "--thin" in sys.argv:
        sys.argv.remove("--thin")
        from experiments.thin_hash import main
    elif "--narrow" in sys.argv:
        sys.argv.remove("--narrow")
        from experiments.narrow_hash import main
    else:
        from experiments.residual_codebooks import main

    main(reference)
