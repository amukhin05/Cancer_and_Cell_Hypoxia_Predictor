"""Notebook defaults, project paths and reporting for the analysis."""

import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


SUPERVISED_RANDOM_STATE = 42
N_JOBS = -1

SUPERVISED_RUN_MODE = "fast"


# Project paths.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
RESULTS_ROOT = PROJECT_ROOT / "results"
SMARTSEQ = DATA_ROOT / "SmartSeq"
DROPSEQ = DATA_ROOT / "DropSeq"


DATASET_ORDER = [
    "MCF7_SmartSeq",
    "HCC1806_SmartSeq",
    "MCF7_DropSeq",
    "HCC1806_DropSeq",
]

DATASET_TITLES = {
    "MCF7_SmartSeq": "MCF7 SmartSeq",
    "HCC1806_SmartSeq": "HCC1806 SmartSeq",
    "MCF7_DropSeq": "MCF7 DropSeq",
    "HCC1806_DropSeq": "HCC1806 DropSeq",
}

DR_COMPONENT_GRID = [32, 64, 128, 256, 512, 1024]
PCA_VARIANCE_THRESHOLDS = [0.80, 0.90]


def configure_selection_warnings():
    """Apply the same narrow filters in this process and new joblib workers."""
    module = "sklearn.feature_selection._univariate_selection"
    # PYTHONWARNINGS uses literal prefixes. The feature lists can span many lines.
    filters = [
        ("Features [", UserWarning),
        ("invalid value encountered in divide", RuntimeWarning),
        ("k=", UserWarning),
    ]
    options = os.environ.get("PYTHONWARNINGS", "").split(",")
    for prefix, category in filters:
        warnings.filterwarnings(
            "ignore", message=re.escape(prefix), category=category, module=re.escape(module) + "$"
        )
        option = f"ignore:{prefix}:{category.__name__}:{module}"
        if option not in options:
            options.append(option)
    os.environ["PYTHONWARNINGS"] = ",".join(filter(None, options))


def configure_analysis():
    warnings.filterwarnings("ignore", category=FutureWarning)
    configure_selection_warnings()

    # Numba needs a writable location for UMAP's compiled functions on Windows.
    if sys.platform == "win32":
        os.environ.setdefault("NUMBA_CACHE_DIR", str(PROJECT_ROOT / "__pycache__" / "numba"))
    try:
        import umap.umap_ as umap
    except ImportError:
        umap = None

    print(f"Python {sys.version.split()[0]}, pandas {pd.__version__}, numpy {np.__version__}")
    print("SmartSeq folder exists:", SMARTSEQ.exists())
    print("DropSeq folder exists: ", DROPSEQ.exists())
    if umap is None:
        print(
            "Optional dependency unavailable: umap-learn. Section 6.4 will be skipped unless it is installed."
        )
    return umap
