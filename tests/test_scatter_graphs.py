"""
Test the scatter graphs.

The Julia side tests what the graphs contain; what is worth testing here is that the wrapper reaches it and hands back
something the notebook can display - which is a ``somegraphspy`` graph rather than a raw Julia object.
"""

# The base repository is built the same way as in ``test_bar_graphs.py``, since both graphs are read against the same
# shape of base. The same disable is in that file, since the check needs both sides to report it.
# pylint: disable=duplicate-code

from typing import Any
from typing import List

import dafpy as dp
import numpy as np
import somegraphspy as sg
from somegraphspy import PointsGraph

import metacellsgraphspy as mg


def _list(values: Any) -> List[Any]:
    """
    A graph field as a list, once it is known to be filled.
    """
    assert values is not None
    return list(values)


def _test_daf() -> dp.DafWriter:
    """
    A repository with the least a gene-gene graph needs, and no types.
    """
    daf = dp.memory_daf(name="test!")
    daf.add_axis("gene", ["A", "B"])
    daf.add_axis("metacell", ["M1", "M2", "M3"])
    daf.add_axis("block", ["B1", "B2"])
    # Column-major, which is what ``Daf`` stores: the layout is not a detail it papers over.
    daf.set_matrix(
        "gene", "metacell", "linear_fraction", np.array([[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]], dtype="float32", order="F")
    )
    daf.set_matrix(
        "gene", "block", "linear_fraction", np.array([[0.15, 0.35], [0.35, 0.15]], dtype="float32", order="F")
    )
    daf.set_vector("metacell", "umap_x", np.array([0.0, 1.0, 2.0], dtype="float32"))
    daf.set_vector("metacell", "umap_y", np.array([2.0, 1.0, 0.0], dtype="float32"))
    daf.set_vector("block", "umap_x", np.array([0.5, 1.5], dtype="float32"))
    daf.set_vector("block", "umap_y", np.array([1.5, 0.5], dtype="float32"))
    return daf


def test_gene_gene_graph() -> None:
    """
    The gene-gene graph is a points graph with a point per metacell by default.
    """
    graph = mg.gene_gene_graph(_test_daf(), x_gene="A", y_gene="B")
    assert isinstance(graph, PointsGraph)
    assert _list(graph.data.x.vector) == [np.float32(0.1), np.float32(0.2), np.float32(0.3)]
    assert _list(graph.data.points.entities.names) == ["M1", "M2", "M3"]
    assert graph.compile().figure is not None


def test_gene_gene_graph_log_base() -> None:
    """
    Both axes use the given log base.
    """
    graph = mg.gene_gene_graph(_test_daf(), x_gene="A", y_gene="B", log_base=sg.LogBase.Log10Base)
    assert graph.configuration.x_axis.scale.log_base == sg.LogBase.Log10Base
    assert graph.configuration.y_axis.scale.log_base == sg.LogBase.Log10Base


def test_gene_gene_graph_linear() -> None:
    """
    A log base of ``None`` makes both axes linear.
    """
    graph = mg.gene_gene_graph(_test_daf(), x_gene="A", y_gene="B", log_base=None)
    assert graph.configuration.x_axis.scale.log_base is None
    assert graph.configuration.y_axis.scale.log_base is None
    assert graph.compile().figure is not None


def test_gene_gene_graph_scale() -> None:
    """
    By default both axes have the same scale, from 0 to the maximum fraction; ``None`` covers the data.
    """
    assert mg.MAXIMUM_GENE_FRACTION_FOR_GRAPHS == 0.01
    graph = mg.gene_gene_graph(_test_daf(), x_gene="A", y_gene="B")
    assert graph.configuration.same_scale
    assert graph.configuration.x_axis.scale.minimum == 0
    assert graph.configuration.y_axis.scale.maximum == np.float32(mg.MAXIMUM_GENE_FRACTION_FOR_GRAPHS)

    assert graph.configuration.x_axis.scale.percent

    graph = mg.gene_gene_graph(
        _test_daf(), x_gene="A", y_gene="B", percent=False, same_scale=False, maximum_fraction=None
    )
    assert not graph.configuration.x_axis.scale.percent
    assert not graph.configuration.same_scale
    assert graph.configuration.x_axis.scale.minimum is None
    assert graph.configuration.y_axis.scale.maximum is None


def test_gene_gene_graph_of_blocks() -> None:
    """
    The axis picks which entries the points are, and the entries pick which of them are shown.
    """
    graph = mg.gene_gene_graph(_test_daf(), axis="block", x_gene="A", y_gene="B")
    assert isinstance(graph, PointsGraph)
    assert _list(graph.data.x.vector) == [np.float32(0.15), np.float32(0.35)]

    graph = mg.gene_gene_graph(_test_daf(), axis="block", x_gene="A", y_gene="B", entries=["B2"])
    assert _list(graph.data.x.vector) == [np.float32(0.35)]
    assert _list(graph.data.points.entities.names) == ["B2"]


def test_gene_gene_defaults() -> None:
    """
    The default colors and sizes of the points are added when the repository has their data, on the given axis.
    Without the numbers of cells, the points get the fixed size of their axis.
    """
    daf = _test_daf()
    graph = mg.gene_gene_graph(daf, x_gene="A", y_gene="B")
    mg.add_gene_gene_default_colors(graph, daf)
    mg.add_gene_gene_default_sizes(graph, daf)
    assert graph.data.points.colors.vector is None
    assert graph.data.points.sizes.vector is None
    assert graph.configuration.points.sizes.fixed == mg.METACELL_POINT_SIZE_FOR_GRAPHS

    daf.add_axis("type", ["X", "Y"])
    daf.set_vector("metacell", "type", np.array(["X", "Y", "X"]))
    mg.add_gene_gene_default_colors(graph, daf)
    assert _list(graph.data.points.colors.vector) == ["X", "Y", "X"]

    daf.set_vector("block", "n_cells", np.array([30, 70], dtype="uint32"))
    graph = mg.gene_gene_graph(daf, axis="block", x_gene="A", y_gene="B")
    mg.add_gene_gene_default_sizes(graph, daf, axis="block")
    assert _list(graph.data.points.sizes.vector) == [30, 70]


def test_umap_graph() -> None:
    """
    The UMAP graph is a points graph with a point per metacell by default, and per block on request.
    """
    graph = mg.umap_graph(_test_daf())
    assert isinstance(graph, PointsGraph)
    assert _list(graph.data.x.vector) == [0.0, 1.0, 2.0]
    assert _list(graph.data.y.vector) == [2.0, 1.0, 0.0]
    assert graph.compile().figure is not None

    graph = mg.umap_graph(_test_daf(), axis="block", entries=[2])
    assert _list(graph.data.x.vector) == [1.5]

    daf = _test_daf()
    graph = mg.umap_graph(daf, axis="block")
    mg.add_umap_default_sizes(graph, daf, axis="block")
    assert graph.configuration.points.sizes.fixed == mg.BLOCK_POINT_SIZE_FOR_GRAPHS


def test_gene_base_delta_correlations_graph() -> None:
    """
    The gene change graph is a points graph with a point per correlated base block.
    """
    correlation = "correlation_between_base_neighborhood_cells_and_punctuated_metacells"

    base_daf = dp.memory_daf(name="base!")
    base_daf.add_axis("gene", ["A", "B"])
    base_daf.add_axis("block", ["B1", "B2"])
    base_daf.add_axis("base_block", ["B1", "B2"])
    # Column-major, which is what ``Daf`` stores: the layout is not a detail it papers over.
    base_daf.set_matrix(
        "gene", "block", "linear_fraction", np.array([[0.1, 0.2], [0.3, 0.4]], dtype="float32", order="F")
    )
    base_daf.set_matrix(
        "gene", "base_block", correlation, np.array([[0.3, 0.7], [0.0, 0.0]], dtype="float32", order="F")
    )

    daf = dp.memory_daf(name="test!")
    daf.add_axis("gene", ["A", "B"])
    daf.add_axis("base_block", ["B1", "B2"])
    daf.set_matrix("gene", "base_block", correlation, np.array([[0.4, 0.6], [0.0, 0.0]], dtype="float32", order="F"))

    graph = mg.gene_base_delta_correlations_graph(daf=daf, base_daf=base_daf, gene="A", figure_title="gene A")
    assert isinstance(graph, PointsGraph)
    assert graph.data.figure_title == "gene A"
    assert [round(float(x), 3) for x in _list(graph.data.x.vector)] == [0.1, -0.1]
    assert [round(float(y), 3) for y in _list(graph.data.y.vector)] == [0.1, 0.2]
    assert graph.compile().figure is not None
    assert list(mg.daf_get_gene_is_correlated_vector(base_daf, gene="A")) == [True, True]
    changes = mg.sharpened_get_gene_correlation_change_vector(daf=daf, base_daf=base_daf, gene="A")
    assert [round(float(change), 3) for change in changes] == [0.1, -0.1]


def test_put_hidden_entries_configuration() -> None:
    """
    The hidden entries can be excluded from the ranges of any points graph.
    """
    graph = sg.points_graph()
    mg.put_hidden_entries_configuration(graph.configuration)
    assert not graph.configuration.x_axis.scale.include_hidden
    assert not graph.configuration.y_axis.scale.include_hidden


def test_gene_fraction_regularization() -> None:
    """
    The regularization reaches the axes it is applied on.
    """
    graph = mg.gene_gene_graph(_test_daf(), x_gene="A", y_gene="B", gene_fraction_regularization=1e-3)
    assert graph.configuration.x_axis.scale.log_regularization == np.float32(1e-3)
    assert graph.configuration.y_axis.scale.log_regularization == np.float32(1e-3)


def _groups_daf() -> dp.DafWriter:
    """
    Two groups of metacells, where gene ``D`` falls from the X group to the Y one, ``U`` and the lateral ``L`` rise, and
    ``S`` stays the same.
    """
    daf = dp.memory_daf(name="groups!")
    daf.add_axis("gene", ["D", "U", "S", "L"])
    daf.add_axis("metacell", ["M1", "M2", "M3", "M4"])
    daf.set_vector("gene", "is_marker", np.array([True, True, True, True]))
    daf.set_vector("gene", "is_lateral", np.array([False, False, False, True]))
    daf.set_vector("metacell", "total_UMIs", np.array([10000, 10000, 10000, 10000], dtype="uint32"))
    daf.set_matrix(
        "gene",
        "metacell",
        "UMIs",
        np.array(
            [[400, 400, 40, 40], [40, 40, 400, 400], [50, 50, 50, 50], [25, 25, 200, 200]], dtype="uint32", order="F"
        ),
    )
    return daf


def test_differential_expression_graph() -> None:
    """
    The differential expression graph is a points graph with a point per gene, whose axes are titled by the groups.
    """
    graph = mg.differential_expression_graph(
        _groups_daf(), x_entries=["M1", "M2"], y_entries=["M3", "M4"], x_title="Up", y_title="Down"
    )
    assert isinstance(graph, PointsGraph)
    assert _list(graph.data.points.entities.names) == ["D", "U", "S", "L"]
    assert graph.configuration.points_title == "gene"
    assert graph.configuration.x_axis.title == "Up percent"
    assert graph.configuration.y_axis.title == "Down percent"
    assert graph.compile().figure is not None


def test_put_differential_expression() -> None:
    """
    A report got in Python can be put into a graph of its own, whose coordinates are filled, and configured, as the
    graph function does.
    """
    daf = _groups_daf()
    report = mg.daf_get_differential_expression_report(daf, x_entries=["M1", "M2"], y_entries=["M3", "M4"])
    graph = sg.points_graph()
    for sinks, entries in ((graph.x_axis_vector_fields(), ["M1", "M2"]), (graph.y_axis_vector_fields(), ["M3", "M4"])):
        mg.daf_fill_pooled_fraction(sinks, daf, pooled_entries=entries, entries=list(report["gene"]))
    mg.put_differential_expression_values(graph, report, labels_count=1, band_fold=None)
    mg.put_differential_expression_configuration(graph.configuration, band_fold=None)
    assert _list(graph.data.points.entities.names) == ["D", "U", "S", "L"]
    assert graph.configuration.x_axis.title == "X percent"
    assert graph.configuration.points.colors.title == "q < 0.05"
    assert graph.configuration.diagonal_bands.middle.offset is None
    assert graph.compile().figure is not None


def test_differential_expression_sizes() -> None:
    """
    The default sizes of a differential expression graph are the fixed size of genes. The genes may be sized by their
    UMIs, pooled over both groups, instead.
    """
    daf = _groups_daf()
    graph = mg.differential_expression_graph(daf, x_entries=["M1", "M2"], y_entries=["M3", "M4"])
    mg.add_differential_expression_default_sizes(graph)
    assert graph.data.points.sizes.vector is None
    assert graph.configuration.points.sizes.fixed == mg.GENE_POINT_SIZE_FOR_GRAPHS
    assert graph.compile().figure is not None

    graph = mg.differential_expression_graph(daf, x_entries=["M1", "M2"], y_entries=["M3", "M4"])
    mg.daf_fill_pooled_UMIs(graph.points_sizes_vector_fields(), daf, pooled_entries=["M1", "M2", "M3", "M4"])
    assert _list(graph.data.points.sizes.vector) == [880, 880, 200, 450]
    assert graph.configuration.points.sizes.title == "pooled UMIs"
    assert graph.compile().figure is not None


def test_figure_title() -> None:
    """
    Each graph has no title by default, and takes the given ``figure_title``.
    """
    assert mg.gene_gene_graph(_test_daf(), x_gene="A", y_gene="B").data.figure_title is None
    graph = mg.gene_gene_graph(_test_daf(), x_gene="A", y_gene="B", figure_title="all metacells")
    assert graph.data.figure_title == "all metacells"
    assert mg.umap_graph(_test_daf(), figure_title="all metacells").data.figure_title == "all metacells"
    graph = mg.differential_expression_graph(
        _groups_daf(), x_entries=["M1", "M2"], y_entries=["M3", "M4"], figure_title="markers"
    )
    assert graph.data.figure_title == "markers"
