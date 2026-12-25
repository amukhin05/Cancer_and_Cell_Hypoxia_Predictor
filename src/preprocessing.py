"""Per-cell SmartSeq quality control before and after filtering (Section 4)."""

import numpy as np
import pandas as pd

from . import visualization as viz


def run_quality_control(counts):
    # Compute per-cell QC metrics for each SmartSeq count matrix.
    qc_rows = []
    for (cell_line, status), X in counts.items():
        mt_mask = X.index.astype(str).str.startswith("MT-")
        total = X.sum(axis=0)

        if mt_mask.any():
            mt_frac = X.loc[mt_mask].sum(axis=0) / total.replace(0, np.nan)
        else:
            mt_frac = pd.Series(np.nan, index=X.columns)

        qc_rows.append(
            pd.DataFrame(
                {
                    "cell_id": X.columns,
                    "cell_line": cell_line,
                    "status": status,
                    "n_mt_genes": int(mt_mask.sum()),
                    "library_size": total.values,
                    "genes_detected": (X > 0).sum(axis=0).values,
                    "frac_zeros": (X == 0).mean(axis=0).values,
                    "mito_fraction": mt_frac.values,
                }
            )
        )

    qc_df = pd.concat(qc_rows, ignore_index=True)
    print("QC table shape:", qc_df.shape)
    viz.save_table("04_quality_control/cell_metrics_preview", qc_df.head())
    # Per-group QC summary: cell counts and key metrics before and after filtering.

    def q1(x):
        return x.quantile(0.25)

    def q3(x):
        return x.quantile(0.75)

    cell_counts = qc_df.groupby(["cell_line", "status"]).size().reset_index(name="n_cells")
    viz.save_table("04_quality_control/cell_counts", cell_counts)

    qc_summary = (
        qc_df.groupby(["cell_line", "status"])
        .agg(
            n_cells=("cell_id", "nunique"),
            library_median=("library_size", "median"),
            library_q1=("library_size", q1),
            genes_median=("genes_detected", "median"),
            genes_q1=("genes_detected", q1),
            zero_median=("frac_zeros", "median"),
            zero_q3=("frac_zeros", q3),
            mito_median=("mito_fraction", "median"),
            mito_max=("mito_fraction", "max"),
        )
        .round(3)
    )

    # Cast integer-valued columns from float to int.
    int_cols = ["n_cells", "library_median", "library_q1", "genes_median", "genes_q1"]
    qc_summary[int_cols] = qc_summary[int_cols].round(0).astype(int)

    viz.save_table("04_quality_control/quality_summary", qc_summary.reset_index())

    # Mitochondrial-fraction summary per (cell_line, status) group.

    # Add a combined dataset label and a high-MT flag for the aggregation.
    qc_for_mt = qc_df.copy()
    qc_for_mt["dataset"] = qc_for_mt["cell_line"] + " " + qc_for_mt["status"]
    qc_for_mt["above_10pct_mt"] = (qc_for_mt["mito_fraction"] > 0.10).astype(int)

    mt_summary = (
        qc_for_mt.groupby("dataset")
        .agg(
            n_cells=("cell_id", "nunique"),
            n_mt_genes=("n_mt_genes", "first"),
            median_mt_fraction=("mito_fraction", "median"),
            cells_above_10pct_mt=("above_10pct_mt", "sum"),
        )
        .reset_index()
    )

    viz.save_table("04_quality_control/mitochondrial_summary", mt_summary)
    viz.plot_quality_control(qc_df)
    return qc_df, qc_summary, mt_summary
