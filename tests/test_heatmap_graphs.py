"""
Test the heatmap graphs.

The Julia side tests what the graphs contain; what is worth testing here is that the wrapper reaches it and hands back
something the notebook can display - which is a ``somegraphspy`` graph rather than a raw Julia object.
"""

from typing import Any
from typing import List

import dafpy as dp
import numpy as np
import somegraphspy as sg
from somegraphspy import HeatmapGraph

import metacellsgraphspy as mg


def _list(values: Any) -> List[Any]:
    """
    A graph field as a list, once it is known to be filled.
    """
    assert values is not None
    return list(values)


def _test_daf() -> dp.DafWriter:
    """
    A repository with the least a heatmap graph needs, and no types.
    """
    daf = dp.memory_daf(name="test!")
    daf.add_axis("gene", ["A", "B", "C"])
    daf.add_axis("metacell", ["M1", "M2"])
    daf.add_axis("block", ["B1", "B2"])
    daf.set_vector("metacell", "block", np.array(["B1", "B2"], dtype=str))
    daf.set_vector("gene", "marker_rank", np.array([1, 2, np.iinfo(np.uint32).max], dtype="uint32"))
    daf.set_vector("gene", "is_skeleton", np.array([True, False, False]))
    # Column-major, which is what ``Daf`` stores: the layout is not a detail it papers over. The folds of ``A`` and
    # ``B`` are significant (-2 and 2), and those of ``C`` are not (0).
    daf.set_matrix(
        "gene",
        "metacell",
        "log_linear_fraction",
        np.array([[0.0, 4.0], [4.0, 0.0], [0.0, 0.0]], dtype="float32", order="F"),
    )
    daf.set_matrix(
        "gene",
        "block",
        "log_linear_fraction",
        np.array([[0.0, 4.0], [4.0, 0.0], [0.0, 0.0]], dtype="float32", order="F"),
    )
    return daf


def test_genes_heatmap_graph() -> None:
    """
    The genes heatmap is a heatmap with a row per gene (by default, the strongest markers, which leaves out ``C``) and a
    column per metacell, showing the fold from the median as the ratio it stands for.
    """
    graph = mg.genes_heatmap_graph(_test_daf())
    assert isinstance(graph, HeatmapGraph)
    assert _list(graph.data.rows.entities.names) == ["A", "B"]
    assert _list(graph.data.columns.entities.names) == ["M1", "M2"]
    matrix = graph.data.entries.matrix
    assert matrix is not None
    assert list(matrix[0, :]) == [0.25, 4.0]
    assert graph.compile().figure is not None


def test_genes_selection() -> None:
    """
    The gene selection sources pick which genes are shown.
    """
    daf = _test_daf()
    graph = mg.genes_heatmap_graph(daf, genes=mg.daf_get_top_marker_gene_indices(daf, markers_count=1))
    assert _list(graph.data.rows.entities.names) == ["A"]

    graph = mg.genes_heatmap_graph(daf, genes=mg.daf_get_skeleton_gene_indices(daf), figure_title="skeleton genes")
    assert _list(graph.data.rows.entities.names) == ["A"]
    assert graph.data.figure_title == "skeleton genes"
    assert graph.configuration.rows.title == "gene"

    graph = mg.genes_heatmap_graph(daf, genes=["B", "C"])
    assert _list(graph.data.rows.entities.names) == ["B", "C"]


def test_significant_genes() -> None:
    """
    A gene with no significant fold (``C``) is hidden, unless the ``significant_fold`` is ``None``.
    """
    daf = _test_daf()
    graph = mg.genes_heatmap_graph(daf, genes=["B", "C"])
    assert _list(graph.data.rows.entities.mask) == [True, False]

    graph = mg.genes_heatmap_graph(daf, genes=["B", "C"], significant_fold=None)
    assert graph.data.rows.entities.mask is None


def test_genes_heatmap_graph_of_blocks() -> None:
    """
    The axis picks which entries the columns are.
    """
    graph = mg.genes_heatmap_graph(_test_daf(), axis="block", columns_axis_title="Blocks!")
    assert isinstance(graph, HeatmapGraph)
    assert _list(graph.data.columns.entities.names) == ["B1", "B2"]
    assert graph.configuration.columns.title == "Blocks!"


def test_put_genes_heatmap_configuration() -> None:
    """
    The layout of a genes heatmap is given the sizes, so it serves a heatmap filled from any source.
    """
    graph = sg.heatmap_graph()
    mg.put_genes_heatmap_configuration(graph.configuration, n_genes=1, n_entries=2, rows_axis_title="Markers")
    assert graph.configuration.rows.title == "Markers"
    assert graph.configuration.rows.tree_source is None
    assert graph.configuration.columns.tree_source == sg.TreeSource.ClusteredTree
    assert not graph.configuration.columns.show_ticks


def test_default_annotations() -> None:
    """
    The default annotations of each side are added when the data has them.
    """
    daf = _test_daf()
    graph = mg.genes_heatmap_graph(daf)
    mg.add_genes_heatmap_default_rows_annotations(graph, daf)
    mg.add_genes_heatmap_default_columns_annotations(graph, daf)
    assert not graph.data.rows.annotations
    assert not graph.data.columns.annotations

    daf.set_vector("gene", "is_lateral", np.array([True, False, False]))
    daf.add_axis("type", ["T1"])
    daf.set_vector("metacell", "type", np.array(["T1", ""], dtype=str))
    mg.add_genes_heatmap_default_rows_annotations(graph, daf)
    mg.add_genes_heatmap_default_columns_annotations(graph, daf, axis="metacell")
    assert _list(graph.data.rows.annotations[0].values.vector) == ["true", "false"]
    assert _list(graph.data.columns.annotations[0].values.vector) == ["T1", ""]
