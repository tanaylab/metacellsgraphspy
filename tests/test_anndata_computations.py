"""
Test the ``numpy`` computations of the ``AnnData`` data source against the results of the Julia code they port.

An ``AnnData`` session reads no ``Daf``, so it needs no Julia for its computations: the fold pruning
(``DataAxesFormats``' ``Significant``), the marker rank (``Metacells``' ``rank_variables``) and the differential
expression report (``MetacellsGraphs``' ``get_differential_expression_report_of_UMIs``, with ``TanayLabUtilities``'
``chi_squared``). The Julia results on the same inputs are in ``expected/anndata_computations.json``, so this test
needs no Julia.
"""

import json
from pathlib import Path
from typing import Any
from typing import Dict

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import metacellsgraphspy as mg

EXPECTED = json.loads((Path(__file__).parent / "expected" / "anndata_computations.json").read_text())
INPUTS = EXPECTED["inputs"]
GENE_NAMES = [f"G{index}" for index in range(INPUTS["n_genes"])]
METACELL_NAMES = [f"M{index}" for index in range(INPUTS["n_metacells"])]

# The ``Float32`` results may differ from Julia's in their last bit (e.g. a fused multiply-add, or another ``log2``).
RELATIVE_TOLERANCE = 1e-6


def _adata() -> ad.AnnData:
    """
    The ``AnnData`` the results were recorded on.
    """
    return ad.AnnData(
        X=np.array(INPUTS["fraction_per_metacell_per_gene"], dtype="float32").reshape(
            INPUTS["n_metacells"], INPUTS["n_genes"]
        ),
        obs=pd.DataFrame({"total_umis": np.array(INPUTS["total_umis_per_metacell"])}, index=METACELL_NAMES),
        var=pd.DataFrame(
            {"marker_gene": INPUTS["is_marker_per_gene"], "lateral_gene": INPUTS["is_lateral_per_gene"]},
            index=GENE_NAMES,
        ),
    )


def _assert_frame(report: pd.DataFrame, expected: Dict[str, Any]) -> None:
    """
    The ``report`` has the ``expected`` columns, of the same types, with the same values.
    """
    assert list(report.columns) == expected["columns"]
    assert [str(report[column].dtype) for column in report.columns] == expected["dtypes"]
    for column in report.columns:
        values = expected["values"][column]
        if report[column].dtype in (object, bool):
            assert list(report[column]) == values, column
        else:
            np.testing.assert_allclose(report[column].to_numpy(), values, rtol=RELATIVE_TOLERANCE, err_msg=column)


@pytest.mark.parametrize("case", sorted(EXPECTED["folds"]))
def test_genes_fold_matrix(case: str) -> None:
    """
    The folds, pruned or not, are Julia's.
    """
    expected = EXPECTED["folds"][case]
    matrix = mg.ad_get_genes_fold_matrix(
        _adata(), significant_fold=expected["significant_fold"], minimal_fold=expected["minimal_fold"]
    )
    assert str(matrix.dtype) == expected["dtype"]
    assert list(matrix.shape) == expected["shape"]
    expected_matrix = np.array(expected["values"]).reshape(expected["shape"])
    assert np.array_equal(matrix != 0, expected_matrix != 0)
    np.testing.assert_allclose(matrix, expected_matrix, rtol=RELATIVE_TOLERANCE, atol=1e-6)


def test_marker_rank_vector() -> None:
    """
    The marker ranks are Julia's.
    """
    rank = mg.ad_get_marker_rank_vector(_adata())
    assert str(rank.dtype) == EXPECTED["marker_rank"]["dtype"]
    assert list(rank) == EXPECTED["marker_rank"]["values"]


@pytest.mark.parametrize("case", sorted(EXPECTED["reports"]))
def test_differential_expression_report_of_UMIs(case: str) -> None:  # pylint: disable=invalid-name
    """
    The report of UMIs in hand is Julia's, whichever way the genes are given.
    """
    x_UMIs = np.array(INPUTS["x_UMIs_per_gene"])  # pylint: disable=invalid-name
    y_UMIs = np.array(INPUTS["y_UMIs_per_gene"])  # pylint: disable=invalid-name
    keywords_per_case: Dict[str, Dict[str, Any]] = {
        "names": {"genes": ["G5", "G1", "G20", "G3"]},
        "indices": {"genes": np.array([2, 9, 30, 4])},
        "mask": {"genes": np.arange(INPUTS["n_genes"]) % 3 == 0},
        "regularization": {"gene_fraction_regularization": 1e-3, "min_significant_gene_UMIs": 20},
    }
    keywords = keywords_per_case.get(case, {})
    report = mg.get_differential_expression_report_of_UMIs(
        gene_names=np.array(GENE_NAMES),
        x_UMIs_per_gene=x_UMIs,
        y_UMIs_per_gene=y_UMIs,
        x_total_UMIs=float(x_UMIs.sum()) * 3,
        y_total_UMIs=float(y_UMIs.sum()) * 2,
        is_lateral_per_gene=np.array(INPUTS["is_lateral_per_gene"]),
        is_marker_per_gene=np.array(INPUTS["is_marker_per_gene"]),
        **keywords,
    )
    _assert_frame(report, EXPECTED["reports"][case])


def test_ad_differential_expression_report() -> None:
    """
    The report of an ``AnnData`` is Julia's.
    """
    report = mg.ad_get_differential_expression_report(
        _adata(), x_entries=METACELL_NAMES[:5], y_entries=METACELL_NAMES[5:], min_significant_gene_UMIs=1
    )
    _assert_frame(report, EXPECTED["ad_report"])
