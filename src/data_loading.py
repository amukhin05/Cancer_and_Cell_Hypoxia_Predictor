"""Load and validate the expression matrices, metadata and training labels (Section 3)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import visualization as viz
from .config import SMARTSEQ, DROPSEQ


@dataclass
class ExpressionData:
    downstream_inputs: dict[str, pd.DataFrame]
    labels: pd.DataFrame
    counts: dict[tuple[str, str], pd.DataFrame]


def _strip_quotes(idx):
    """Strip surrounding single/double quotes from an index of strings."""
    return idx.str.strip('"').str.strip("'")


def load_expression(path):
    """Load an expression matrix in genes x cells format."""
    df = pd.read_csv(path, sep=r"\s+", engine="python", index_col=0)
    df.columns = _strip_quotes(df.columns)
    df.index = _strip_quotes(df.index)
    return df


def read_gene_index(path):
    """Read only the gene index from an expression matrix."""
    idx = pd.read_csv(path, sep=r"\s+", engine="python", usecols=[0], index_col=0).index
    return _strip_quotes(idx)


TEST_FILES = {
    "MCF7_SmartSeq": SMARTSEQ / "MCF7_SmartS_Filtered_Normalised_3000_Data_test_anonim.txt",
    "HCC1806_SmartSeq": SMARTSEQ / "HCC1806_SmartS_Filtered_Normalised_3000_Data_test_anonim.txt",
    "MCF7_DropSeq": DROPSEQ / "MCF7_Filtered_Normalised_3000_Data_test_anonim.txt",
    "HCC1806_DropSeq": DROPSEQ / "HCC1806_Filtered_Normalised_3000_Data_test_anonim.txt",
}


def load_data() -> ExpressionData:
    # Load SmartSeq metadata tables (one row per cell).
    meta_hcc = pd.read_csv(SMARTSEQ / "HCC1806_SmartS_MetaData.tsv", sep="\t", engine="python", index_col=0)
    meta_mcf = pd.read_csv(SMARTSEQ / "MCF7_SmartS_MetaData.tsv", sep="\t", engine="python", index_col=0)

    print("HCC1806 metadata:", meta_hcc.shape)
    print("MCF7 metadata:   ", meta_mcf.shape)

    viz.save_table("03_data_loading/metadata_preview", meta_hcc.head(3).reset_index())
    # Filtered, normalised 3000-gene training matrices.
    ss_hcc_train = load_expression(SMARTSEQ / "HCC1806_SmartS_Filtered_Normalised_3000_Data_train.txt")
    ss_mcf_train = load_expression(SMARTSEQ / "MCF7_SmartS_Filtered_Normalised_3000_Data_train.txt")
    ds_hcc_train = load_expression(DROPSEQ / "HCC1806_Filtered_Normalised_3000_Data_train.txt")
    ds_mcf_train = load_expression(DROPSEQ / "MCF7_Filtered_Normalised_3000_Data_train.txt")

    # SmartSeq unfiltered and filtered count matrices.
    ss_hcc_unf = load_expression(SMARTSEQ / "HCC1806_SmartS_Unfiltered_Data.txt")
    ss_mcf_unf = load_expression(SMARTSEQ / "MCF7_SmartS_Unfiltered_Data.txt")
    ss_hcc_flt = load_expression(SMARTSEQ / "HCC1806_SmartS_Filtered_Data.txt")
    ss_mcf_flt = load_expression(SMARTSEQ / "MCF7_SmartS_Filtered_Data.txt")

    # Dataset registry: matrix and descriptive fields per dataset name.
    DATASETS = {
        "MCF7_SmartSeq": {"matrix": ss_mcf_train, "cell_line": "MCF7", "technology": "SmartSeq"},
        "HCC1806_SmartSeq": {"matrix": ss_hcc_train, "cell_line": "HCC1806", "technology": "SmartSeq"},
        "MCF7_DropSeq": {"matrix": ds_mcf_train, "cell_line": "MCF7", "technology": "DropSeq"},
        "HCC1806_DropSeq": {"matrix": ds_hcc_train, "cell_line": "HCC1806", "technology": "DropSeq"},
    }

    # {name: matrix} view of DATASETS.
    downstream_inputs = {name: spec["matrix"] for name, spec in DATASETS.items()}

    for name, df in downstream_inputs.items():
        print(name, df.shape, "(genes x cells)")
    # Map raw condition spellings to the standard labels.
    label_map = {
        "Hypo": "Hypoxia",
        "Norm": "Normoxia",
        "Normo": "Normoxia",
    }

    # Raw condition source per dataset:
    #  - SmartSeq: metadata column, matched by cell filename.
    #  - DropSeq:  suffix after the final underscore in each cell ID.
    raw_labels = {
        "MCF7_SmartSeq": meta_mcf.loc[ss_mcf_train.columns, "Condition"],
        "HCC1806_SmartSeq": meta_hcc.loc[ss_hcc_train.columns, "Condition"],
        "MCF7_DropSeq": pd.Series(
            [c.split("_")[-1] for c in ds_mcf_train.columns], index=ds_mcf_train.columns
        ),
        "HCC1806_DropSeq": pd.Series(
            [c.split("_")[-1] for c in ds_hcc_train.columns], index=ds_hcc_train.columns
        ),
    }

    def _standardise(s):
        # Map known aliases; leave already-canonical values unchanged.
        return s.map(label_map).fillna(s)

    # Long-form label table: one row per cell across all four datasets.
    labels = pd.concat(
        [
            pd.DataFrame(
                {
                    "cell_id": DATASETS[name]["matrix"].columns,
                    "dataset": name,
                    "cell_line": DATASETS[name]["cell_line"],
                    "technology": DATASETS[name]["technology"],
                    "condition": _standardise(raw_labels[name]).values,
                }
            )
            for name in DATASETS
        ],
        ignore_index=True,
    )

    print("Total labeled cells:", len(labels))
    viz.save_table("03_data_loading/labels_preview", labels.head(3))

    # Inventory table: dimensions and class balance per dataset.

    # Hypoxia/Normoxia counts per dataset.
    condition_counts = pd.crosstab(labels["dataset"], labels["condition"])

    base = labels.groupby("dataset").agg(
        cell_line=("cell_line", "first"),
        technology=("technology", "first"),
        cells=("cell_id", "size"),
    )

    class_balance = base.join(
        condition_counts.rename(
            columns={
                "Hypoxia": "hypoxia_cells",
                "Normoxia": "normoxia_cells",
            }
        )
    )

    class_balance["genes"] = [DATASETS[d]["matrix"].shape[0] for d in class_balance.index]
    class_balance["pct_hypoxia"] = 100 * class_balance["hypoxia_cells"] / class_balance["cells"]

    inventory_df = class_balance.reindex(list(DATASETS)).reset_index()[
        [
            "dataset",
            "cell_line",
            "technology",
            "genes",
            "cells",
            "hypoxia_cells",
            "normoxia_cells",
            "pct_hypoxia",
        ]
    ]

    viz.save_table("03_data_loading/dataset_inventory", inventory_df)

    # Check that each matrix column has exactly one label.
    for name, df in downstream_inputs.items():
        n_cells = df.shape[1]
        n_labels = len(labels[labels["dataset"] == name])
        print(name, "matrix cells:", n_cells, "labels:", n_labels)
        assert n_cells == n_labels, f"Mismatch in {name}: {n_cells} cells but {n_labels} labels"

    # Check missing values and numeric types for all loaded expression matrices.

    matrix_integrity_inputs = {
        **downstream_inputs,
        "MCF7_SmartSeq_unfiltered": ss_mcf_unf,
        "MCF7_SmartSeq_filtered": ss_mcf_flt,
        "HCC1806_SmartSeq_unfiltered": ss_hcc_unf,
        "HCC1806_SmartSeq_filtered": ss_hcc_flt,
    }

    integrity_rows = []
    for name, df in matrix_integrity_inputs.items():
        non_numeric_cols = df.columns.difference(df.select_dtypes(include=[np.number]).columns)
        integrity_rows.append(
            {
                "matrix": name,
                "all_columns_numeric": len(non_numeric_cols) == 0,
                "non_numeric_columns": len(non_numeric_cols),
                "missing_values": int(df.isna().sum().sum()),
            }
        )

    integrity_df = pd.DataFrame(integrity_rows)
    viz.save_table("03_data_loading/matrix_integrity", integrity_df)
    # Confirm that each test matrix uses the same gene order as its training matrix.
    for name, path in TEST_FILES.items():
        test_genes = read_gene_index(path)
        train_genes = downstream_inputs[name].index
        if not test_genes.equals(train_genes):
            raise ValueError(f"{name}: train and test genes are not in the same order")
        print(name, "OK")
    return ExpressionData(
        downstream_inputs,
        labels,
        {
            ("HCC1806", "unfiltered"): ss_hcc_unf,
            ("HCC1806", "filtered"): ss_hcc_flt,
            ("MCF7", "unfiltered"): ss_mcf_unf,
            ("MCF7", "filtered"): ss_mcf_flt,
        },
    )
