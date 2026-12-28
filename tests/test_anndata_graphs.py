"""
Test the ``AnnData`` graphs.
"""

from pathlib import Path
from typing import Any
from typing import List

import numpy as np
import pandas as pd
import pytest
import somegraphspy as sg
from anndata import AnnData  # type: ignore
from somegraphspy import HeatmapGraph
from somegraphspy import PointsGraph

import metacellsgraphspy as mg

from .test_anndata_data_sources import _groups_adata


def _list(values: Any) -> List[Any]:
    """
    A graph field as a list, once it is known to be filled.
    """
    assert values is not None
    return list(values)


def _test_adata() -> AnnData:
    """
    Metacells with fractions of two genes, and a type for all but one of them.
    """
    return AnnData(
        X=np.array([[0.1, 0.3], [0.2, 0.2], [0.3, 0.1]], dtype="float32"),
        obs=pd.DataFrame({"cell_type": pd.Categorical(["T1", None, "T2"])}, index=["M1", "M2", "M3"]),
        var=pd.DataFrame(index=["A", "B"]),
    )


def test_ad_gene_gene_graph() -> None:
    """
    The gene-gene graph is a points graph with a point per metacell, the same as the ``Daf`` graph.
    """
    graph = mg.ad_gene_gene_graph(_test_adata(), x_gene="A", y_gene="B")
    assert isinstance(graph, PointsGraph)
    assert _list(graph.data.x.vector) == [np.float32(0.1), np.float32(0.2), np.float32(0.3)]
    assert _list(graph.data.y.vector) == [np.float32(0.3), np.float32(0.2), np.float32(0.1)]
    assert _list(graph.data.points.entities.names) == ["M1", "M2", "M3"]
    assert graph.configuration.y_axis.title == "B percent"
    assert graph.configuration.y_axis.scale.percent
    assert graph.compile().figure is not None

    graph = mg.ad_gene_gene_graph(_test_adata(), x_gene="A", y_gene="B", percent=False)
    assert graph.configuration.y_axis.title == "B fraction"
    assert not graph.configuration.x_axis.scale.percent


def test_ad_gene_gene_graph_log_base() -> None:
    """
    Both axes use the given log base.
    """
    graph = mg.ad_gene_gene_graph(_test_adata(), x_gene="A", y_gene="B", log_base=sg.LogBase.Log10Base)
    assert graph.configuration.x_axis.scale.log_base == sg.LogBase.Log10Base
    assert graph.configuration.y_axis.scale.log_base == sg.LogBase.Log10Base


def test_ad_gene_gene_graph_linear() -> None:
    """
    A log base of ``None`` makes both axes linear.
    """
    graph = mg.ad_gene_gene_graph(_test_adata(), x_gene="A", y_gene="B", log_base=None)
    assert graph.configuration.x_axis.scale.log_base is None
    assert graph.configuration.y_axis.scale.log_base is None
    assert graph.compile().figure is not None


def test_ad_gene_gene_graph_scale() -> None:
    """
    By default both axes have the same scale, from 0 to the maximum fraction; ``None`` covers the data.
    """
    graph = mg.ad_gene_gene_graph(_test_adata(), x_gene="A", y_gene="B")
    assert graph.configuration.same_scale
    assert graph.configuration.x_axis.scale.minimum == 0
    assert graph.configuration.y_axis.scale.maximum == np.float32(mg.MAXIMUM_GENE_FRACTION_FOR_GRAPHS)
    assert graph.compile().figure is not None

    graph = mg.ad_gene_gene_graph(_test_adata(), x_gene="A", y_gene="B", same_scale=False, maximum_fraction=None)
    assert not graph.configuration.same_scale
    assert graph.configuration.x_axis.scale.minimum is None
    assert graph.configuration.y_axis.scale.maximum is None


def test_ad_gene_gene_graph_of_entries() -> None:
    """
    The entries pick the points.
    """
    graph = mg.ad_gene_gene_graph(_test_adata(), x_gene="A", y_gene="B", entries=["M3", "M1"])
    assert _list(graph.data.x.vector) == [np.float32(0.3), np.float32(0.1)]
    assert _list(graph.data.points.entities.names) == ["M3", "M1"]


def test_ad_gene_gene_graph_by_type(tmp_path: Path) -> None:
    """
    Coloring the points by type gives a graph which is valid and renders.
    """
    type_colors_csv = tmp_path / "type_colors.csv"
    type_colors_csv.write_text("type,color\nT1,#ff0000\nT2,#00ff00\n")
    adata = _test_adata()
    mg.ad_embed_type_colors(adata, str(type_colors_csv), "cell_type")
    graph = mg.ad_gene_gene_graph(adata, x_gene="A", y_gene="B")
    mg.ad_fill_type(graph.points_colors_vector_fields(), adata, type_property="cell_type")
    graph.validate()
    assert graph.compile().figure is not None


def test_ad_gene_gene_defaults(tmp_path: Path) -> None:
    """
    The default colors and sizes of the points are added when the ``AnnData`` has their columns: the colors are the
    default type, if it is a type with colors. Without the numbers of cells, the points get the fixed size of
    metacells.
    """
    type_colors_csv = tmp_path / "type_colors.csv"
    type_colors_csv.write_text("type,color\nT1,#ff0000\nT2,#00ff00\n")
    adata = _test_adata()
    adata.uns["default_type"] = "cell_type"
    graph = mg.ad_gene_gene_graph(adata, x_gene="A", y_gene="B")
    mg.ad_add_gene_gene_default_colors(graph, adata)
    mg.ad_add_gene_gene_default_sizes(graph, adata)
    assert graph.data.points.colors.vector is None
    assert graph.data.points.sizes.vector is None
    assert graph.configuration.points.sizes.fixed == mg.METACELL_POINT_SIZE_FOR_GRAPHS

    adata.obs["grouped"] = [10, 20, 30]
    mg.ad_embed_type_colors(adata, str(type_colors_csv), "cell_type")
    graph = mg.ad_gene_gene_graph(adata, x_gene="A", y_gene="B")
    mg.ad_add_gene_gene_default_colors(graph, adata)
    mg.ad_add_gene_gene_default_sizes(graph, adata)
    assert _list(graph.data.points.colors.vector) == ["T1", "", "T2"]
    assert _list(graph.data.points.sizes.vector) == [10, 20, 30]


def test_ad_genes_heatmap_graph() -> None:
    """
    The genes heatmap is a heatmap with a row per gene (by default, the strongest markers) and a column per metacell,
    laid out as the ``Daf`` graph is.
    """
    adata = _test_adata()
    adata.var["marker_gene"] = [True, True]
    graph = mg.ad_genes_heatmap_graph(adata, significant_fold=None)
    assert isinstance(graph, HeatmapGraph)
    assert _list(graph.data.rows.entities.names) == ["A", "B"]
    assert _list(graph.data.columns.entities.names) == ["M1", "M2", "M3"]
    assert graph.configuration.rows.title == "gene"
    assert graph.configuration.columns.title == "metacell"
    assert not graph.configuration.columns.show_ticks
    assert graph.compile().figure is not None


def test_ad_markers_heatmap_graph() -> None:
    """
    A markers heatmap picks its genes by the marker rank, computed when the ``AnnData`` has none.
    """
    adata = _test_adata()
    adata.var["marker_gene"] = [True, True]
    graph = mg.ad_genes_heatmap_graph(
        adata,
        genes=mg.ad_get_top_marker_gene_indices(adata, markers_count=1),
        rows_axis_title="Markers",
        significant_fold=None,
    )
    assert _list(graph.data.rows.entities.names) == ["B"]
    assert graph.configuration.rows.title == "Markers"
    assert graph.configuration.rows.tree_source is None
    assert graph.configuration.columns.tree_source == sg.TreeSource.ClusteredTree


def test_ad_significant_genes() -> None:
    """
    A gene with no significant fold (``B``) is hidden, unless the ``significant_fold`` is ``None``. When no gene has a
    significant fold, this is an error.
    """
    adata = _test_adata()
    with pytest.raises(ValueError, match="no gene has a fold of at least the significant_fold: 1.5"):
        mg.ad_genes_heatmap_graph(adata, genes=["A", "B"], significant_fold=1.5)

    adata.X = np.array([[0.02, 0.2], [0.1, 0.2], [0.5, 0.2]], dtype="float32")
    graph = mg.ad_genes_heatmap_graph(adata, genes=["A", "B"])
    assert _list(graph.data.rows.entities.mask) == [True, False]

    graph = mg.ad_genes_heatmap_graph(adata, genes=["A", "B"], significant_fold=None)
    assert graph.data.rows.entities.mask is None


def test_ad_default_annotations(tmp_path: Path) -> None:
    """
    The default annotations of each side are added when the ``AnnData`` has their columns.
    """
    type_colors_csv = tmp_path / "type_colors.csv"
    type_colors_csv.write_text("type,color\nT1,#ff0000\nT2,#00ff00\n")
    adata = _test_adata()
    graph = mg.ad_genes_heatmap_graph(adata, genes=["A", "B"], significant_fold=None)
    mg.ad_add_genes_heatmap_default_rows_annotations(graph, adata)
    mg.ad_add_genes_heatmap_default_columns_annotations(graph, adata)
    assert not graph.data.rows.annotations
    assert not graph.data.columns.annotations

    adata.var["lateral_gene"] = [False, True]
    mg.ad_embed_type_colors(adata, str(type_colors_csv), "cell_type")
    adata.uns["default_type"] = "cell_type"
    mg.ad_add_genes_heatmap_default_rows_annotations(graph, adata)
    mg.ad_add_genes_heatmap_default_columns_annotations(graph, adata)
    assert _list(graph.data.rows.annotations[0].values.vector) == ["false", "true"]
    assert _list(graph.data.columns.annotations[0].values.vector) == ["T1", "", "T2"]


def test_ad_differential_expression_graph() -> None:
    """
    The differential expression graph is a points graph with a point per gene, the same as the ``Daf`` graph. A graph
    with no gene to show is an error.
    """
    adata = _groups_adata()
    graph = mg.ad_differential_expression_graph(adata, x_entries=["M1", "M2"], y_entries=["M3", "M4"], y_title="Down")
    assert isinstance(graph, PointsGraph)
    assert _list(graph.data.points.entities.names) == ["D", "U", "S", "L"]
    assert graph.configuration.x_axis.title == "X percent"
    assert graph.configuration.y_axis.title == "Down percent"
    assert graph.compile().figure is not None

    with pytest.raises(ValueError, match="none of the genes has 40 UMIs in the X and Y entries of the metacell"):
        mg.ad_differential_expression_graph(adata, x_entries=["M1", "M2"], y_entries=["M3", "M4"], genes=["F"])


def test_ad_differential_expression_pooled_umis() -> None:
    """
    The genes of the differential expression graph may be sized by their estimated UMIs, pooled over both groups.
    """
    adata = _groups_adata()
    graph = mg.ad_differential_expression_graph(adata, x_entries=["M1", "M2"], y_entries=["M3", "M4"])
    mg.ad_fill_pooled_UMIs(graph.points_sizes_vector_fields(), adata, pooled_entries=["M1", "M2", "M3", "M4"])
    assert np.allclose(_list(graph.data.points.sizes.vector), [880, 880, 200, 450], rtol=1e-5)
    assert graph.configuration.points.sizes.title == "pooled UMIs"


def test_ad_figure_title() -> None:
    """
    Each graph has no title by default, and takes the given ``figure_title``.
    """
    assert mg.ad_gene_gene_graph(_test_adata(), x_gene="A", y_gene="B").data.figure_title is None
    graph = mg.ad_gene_gene_graph(_test_adata(), x_gene="A", y_gene="B", figure_title="all metacells")
    assert graph.data.figure_title == "all metacells"
    heatmap = mg.ad_genes_heatmap_graph(_test_adata(), genes=["A", "B"], significant_fold=None, figure_title="A, B")
    assert heatmap.data.figure_title == "A, B"
    graph = mg.ad_differential_expression_graph(
        _groups_adata(), x_entries=["M1", "M2"], y_entries=["M3", "M4"], figure_title="markers"
    )
    assert graph.data.figure_title == "markers"
