"""Rebuild the full study from the project root with python -m drivelens."""

import os

# Keep the large cross-validation run practical on a laptop.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")


def main():
    from .diagnostics import run
    from .download import download
    from .figures import comparison, eda
    from .prepare import prepare
    from .train import fit
    from .tune import tune

    download()
    prepare()
    run()
    tune()
    fit()
    eda()
    comparison()
    print("Wrote diagnostics, validation plots and six-model results to outputs/.")


if __name__ == "__main__":
    main()
