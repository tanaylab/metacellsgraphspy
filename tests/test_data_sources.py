"""
Test the data sources.

The Julia side tests what each source computes; what is worth testing here is that each kind of wrapper reaches it:
the sinks, the repository, the frame and the arrays all cross to Julia, and the results come back as Python values.
"""

from typing import Any
from typing import Dict
from typing import List

import dafpy as dp
import numpy as np
import pandas as pd
import pytest
import somegraphspy as sg

import metacellsgraphspy as mg
from metacellsgraphspy import data_sources
from metacellsgraphspy import metacellsgraphs_schema
from metacellsgraphspy.julia_bridge import _julia_call
from metacellsgraphspy.julia_import import _from_julia
from metacellsgraphspy.julia_import import jl


def _list(values: Any) -> List[Any]:
    """
    A graph field as a list, once it is known to be filled.
    """
    assert values is not None
    return list(values)


def _hover_texts(entities: Any) -> Any:
    """
    The hover text of each of the ``entities``, joined from their hover lines.
    """
    return _from_julia(_julia_call(_JULIA_HOVER_TEXTS, entities))


#: The hover text of each of the entities of a ``VectorEntitiesData`` of the schema, which the bridge sends as the
#: SomeGraphs.jl struct of the schema. Once SomeGraphs.jl has no ``SchemaConverter`` (framework-S-JL-6),
#: ``hover_lines_texts`` takes its hover lines as they are; until then, they are converted to the struct it takes.
_JULIA_HOVER_TEXTS = jl.seval("""
    entities -> SomeGraphs.Common.hover_lines_texts(
        isdefined(SomeGraphs, :SchemaConverter) ?
        SomeGraphs.SchemaConverter.some_graphs_value(entities).hover_lines :
        entities.hover_lines
    )
    """)


def _palette(palette: Any) -> Dict[str, str]:
    """
    The color of each category of a categorical ``palette``.
    """
    assert isinstance(palette, sg.CategoricalPalette)
    return {str(category): str(color) for category, color in zip(palette.categories, palette.colors)}


def _test_daf() -> dp.DafWriter:
    """
    A repository with types, blocks and counts.
    """
    daf = dp.memory_daf(name="test!")
    daf.add_axis("gene", ["A", "B", "C"])
    daf.add_axis("metacell", ["M1", "M2", "M3"])
    daf.add_axis("block", ["B1", "B2"])
    daf.add_axis("type", ["T1", "T2"])
    daf.set_vector("metacell", "block", np.array(["B1", "B1", "B2"], dtype=str))
    daf.set_vector("metacell", "type", np.array(["T1", "T2", ""], dtype=str))
    daf.set_vector("metacell", "n_cells", np.array([10, 20, 30], dtype="uint32"))
    daf.set_vector("metacell", "total_UMIs", np.array([1000, 2000, 3000], dtype="uint64"))
    daf.set_vector("block", "total_UMIs", np.array([3000, 6000], dtype="uint64"))
    daf.set_vector("type", "color", np.array(["red", "blue"], dtype=str))
    daf.set_vector("gene", "marker_rank", np.array([2, 1, np.iinfo(np.uint32).max], dtype="uint32"))
    daf.set_vector("gene", "is_skeleton", np.array([False, True, False]))
    # Column-major, which is what ``Daf`` stores: the layout is not a detail it papers over.
    daf.set_matrix(
        "gene",
        "metacell",
        "linear_fraction",
        np.array([[0.1, 0.2, 0.3], [0.3, 0.2, 0.1], [0.5, 0.5, 0.5]], dtype="float32", order="F"),
    )
    return daf


def test_constants() -> None:
    """
    The constants come from metacellsgraphsts' generated module, and the package exports each of them.
    """
    assert mg.GENE_FRACTION_REGULARIZATION_FOR_GRAPHS == 1e-5
    assert mg.MAX_FOLD_FROM_MEDIAN_FOR_GRAPHS == 3.0
    assert isinstance(mg.MAX_FOLD_FROM_MEDIAN_FOR_GRAPHS, float)
    assert mg.SIGNIFICANT_FOLD_FROM_MEDIAN_FOR_GRAPHS == 1.0
    assert mg.MINIMAL_FOLD_FROM_MEDIAN_FOR_GRAPHS == 0.1
    assert mg.SIGNIFICANT_FOLD_BETWEEN_GROUPS_FOR_GRAPHS == 3.0
    assert isinstance(mg.SIGNIFICANT_FOLD_BETWEEN_GROUPS_FOR_GRAPHS, float)
    assert mg.CORRELATION_HOVER_FORMAT_FOR_GRAPHS == sg.NumberFormat(digits=3)
    constants = [name for name in metacellsgraphs_schema.__all__ if name.isupper()]
    assert len(constants) == 17
    for name in constants:
        assert name in data_sources.__all__
        assert getattr(mg, name) == getattr(metacellsgraphs_schema, name), name


def test_function_default() -> None:
    """
    The defaults of the data sources are read from their Julia functions, with enums as their Python enums. A default
    which depends on other parameters is an error.
    """
    assert mg.function_default(mg.daf_fill_n_cells, "show_legend") is True
    assert mg.function_default(mg.daf_fill_n_cells, "log_base") == sg.LogBase.Log10Base
    assert mg.function_default(mg.daf_fill_is_lateral, "show_legend") is False
    assert mg.function_default(mg.daf_fill_gene_expression, "log_base") == sg.LogBase.Log10Base
    assert mg.function_default(mg.daf_fill_gene_expression, "percent") is True
    with pytest.raises(Exception, match="no parameter"):
        mg.function_default(mg.daf_fill_gene_expression, "title")


def test_fill_a_points_graph() -> None:
    """
    Filling the views of a graph from a repository, the way the Julia graph functions do.
    """
    daf = _test_daf()
    graph = sg.points_graph()
    mg.daf_fill_gene_expression(graph.x_axis_vector_fields(), daf, gene="A")
    mg.daf_fill_gene_expression(graph.y_axis_vector_fields(), daf, gene="B")
    mg.daf_fill_type(graph.points_colors_vector_fields(), daf)
    graph.validate()

    assert _list(graph.data.x.vector) == [np.float32(0.1), np.float32(0.2), np.float32(0.3)]
    assert graph.configuration.x_axis.title == "A percent"
    assert graph.configuration.x_axis.scale.log_base == sg.LogBase.Log10Base
    assert graph.configuration.x_axis.scale.percent
    assert _list(graph.data.points.entities.names) == ["M1", "M2", "M3"]
    assert _list(graph.data.points.colors.vector) == ["T1", "T2", ""]
    assert _palette(graph.configuration.points.colors.palette) == {"T1": "red", "T2": "blue", "": "grey"}


def test_fill_several_sinks() -> None:
    """
    One source feeds several places in the graph at once, and a mask hides entities.
    """
    daf = _test_daf()
    graph = sg.points_graph()
    mg.daf_fill_n_cells([graph.x_axis_vector_fields(), graph.points_colors_vector_fields()], daf)
    sg.put_vector_mask_data(graph.points_entities(), [True, False, True])
    sg.put_vector_order_data(graph.points_entities(), [3, 1, 2])
    assert _list(graph.data.x.vector) == [10, 20, 30]
    assert _list(graph.data.points.colors.vector) == [10, 20, 30]
    assert graph.configuration.x_axis.scale.log_base == sg.LogBase.Log10Base
    assert graph.configuration.points.colors.scale.log_base == sg.LogBase.Log10Base
    assert _list(graph.data.points.entities.mask) == [True, False, True]
    assert _list(graph.data.points.entities.order) == [3, 1, 2]


def test_get_vectors() -> None:
    """
    The vector getters return ``numpy`` arrays, whatever the data type.
    """
    daf = _test_daf()
    assert list(mg.daf_get_axis_entries_vector(daf, axis="metacell", entries=[3, 1])) == ["M3", "M1"]
    assert list(mg.daf_get_axis_vector(daf, axis="metacell", query_suffix=": block")) == ["B1", "B1", "B2"]
    assert list(mg.daf_get_block_vector(daf)) == ["B1", "B1", "B2"]
    assert mg.daf_get_block_colors(daf) == sg.ComputedCategoricalPalette(
        categories=["B1", "B2", ""], palette=sg.NamedPalette(name="HSV"), empty_color="grey"
    )
    assert list(mg.daf_get_type_vector(daf, entries=["M1", "M3"])) == ["T1", ""]
    assert _palette(mg.daf_get_type_colors(daf)) == {"T1": "red", "T2": "blue", "": "grey"}
    assert _palette(mg.daf_get_type_colors(daf, empty_color=None)) == {"T1": "red", "T2": "blue"}
    assert list(mg.daf_get_n_cells_vector(daf)) == [10, 20, 30]
    assert list(mg.daf_get_total_UMIs_vector(daf, via=["block"])) == [3000, 3000, 6000]
    assert list(mg.daf_get_top_marker_gene_indices(daf, markers_count=1)) == [2]
    assert list(mg.daf_get_top_marker_gene_names(daf, markers_count=1)) == ["B"]
    assert list(mg.daf_get_skeleton_gene_indices(daf)) == [2]
    assert list(mg.daf_get_skeleton_gene_names(daf)) == ["B"]
    assert list(mg.daf_get_boolean_vector(daf, axis="gene", property="is_skeleton")) == [False, True, False]
    assert list(mg.daf_get_is_skeleton_vector(daf)) == [False, True, False]
    assert list(mg.daf_get_axis_entries_vector(daf, axis="gene", entries=mg.daf_get_is_skeleton_vector(daf))) == ["B"]
    assert list(mg.daf_get_size_vector(daf, axis="metacell", property="n_cells")) == [10, 20, 30]
    assert list(mg.daf_get_category_vector(daf, axis="metacell", property="type")) == ["T1", "T2", ""]
    assert mg.daf_get_category_colors(daf, axis="type") == mg.daf_get_type_colors(daf)
    assert list(mg.daf_get_vector_query(daf, query="@ metacell : n_cells", entries=["M2"])) == [20]
    assert list(mg.daf_get_vector_query(daf, query="@ metacell : n_cells", entries=[False, True, False])) == [20]
    assert list(mg.daf_get_vector_query(daf, query="@ metacell : n_cells")) == [10, 20, 30]


def test_type_axes() -> None:
    """
    The type axes of an axis, the axes grouping a type axis, and the types focused on one group (each other entry shows
    its group).
    """
    daf = _test_daf()
    daf.add_axis("system", ["S1", "S2"])
    daf.set_vector("system", "color", np.array(["green", "purple"], dtype=str))
    daf.set_vector("type", "system", np.array(["S1", "S2"], dtype=str))
    daf.set_scalar("system_is_type_group", True)
    assert mg.daf_get_type_axes(daf, axis="metacell") == ["type"]
    assert mg.daf_get_type_group_axes(daf, type_axis="type") == ["system"]
    assert list(
        mg.daf_get_focused_type_vector(daf, axis="metacell", type_axis="type", group_axis="system", group="S1")
    ) == ["T1", "S2", ""]
    assert mg.daf_get_focused_type_colors(
        daf, type_axis="type", group_axis="system", group="S1", color_other_groups=True
    ) == sg.CombinedCategoricalPalette(
        palettes=[{"S1": "green", "S2": "purple"}, {"T1": "red", "T2": "blue"}, {"": "grey"}]
    )
    graph = sg.points_graph()
    mg.daf_fill_focused_type(
        graph.points_colors_vector_fields(), daf, axis="metacell", type_axis="type", group_axis="system", group="S1"
    )
    assert _list(graph.data.points.colors.vector) == ["T1", "S2", ""]
    assert graph.configuration.points.colors.palette == sg.CombinedCategoricalPalette(
        palettes=[{"S2": "grey"}, {"T1": "red", "T2": "blue"}, {"": "grey"}]
    )
    assert graph.configuration.points.colors.title == "type"


def test_default_type() -> None:
    """
    The type data sources use the ``default_type`` scalar's property, unless given a ``type_property``.
    """
    daf = _test_daf()
    assert mg.daf_get_default_type(daf) == "type"
    daf.add_axis("subtype", ["X", "Y"])
    daf.set_vector("subtype", "color", np.array(["cyan", "pink"], dtype=str))
    daf.set_vector("metacell", "subtype", np.array(["X", "", "Y"], dtype=str))
    daf.set_scalar("default_type", "subtype")
    assert mg.daf_get_default_type(daf) == "subtype"
    assert mg.daf_get_type_axes(daf, axis="metacell") == ["subtype"]
    assert list(mg.daf_get_type_vector(daf)) == ["X", "", "Y"]
    assert list(mg.daf_get_type_vector(daf, type_property="type")) == ["T1", "T2", ""]
    assert _palette(mg.daf_get_type_colors(daf)) == {"X": "cyan", "Y": "pink", "": "grey"}
    assert _palette(mg.daf_get_type_colors(daf, type_property="type")) == {"T1": "red", "T2": "blue", "": "grey"}
    graph = sg.points_graph()
    mg.daf_fill_type(graph.points_colors_vector_fields(), daf)
    assert _list(graph.data.points.colors.vector) == ["X", "", "Y"]
    assert graph.configuration.points.colors.title == "subtype"
    graph = sg.points_graph()
    mg.daf_fill_type(graph.points_colors_vector_fields(), daf, type_property="type")
    assert _list(graph.data.points.colors.vector) == ["T1", "T2", ""]
    assert _palette(graph.configuration.points.colors.palette) == {"T1": "red", "T2": "blue", "": "grey"}
    assert graph.configuration.points.colors.title == "type"


def test_get_correlated_genes() -> None:
    """
    The genes most correlated (or anti-correlated) with a marker gene, and its correlations.
    """
    daf = _test_daf()
    daf.set_matrix(
        "gene",
        "gene",
        "correlation_between_markers",
        np.array([[1.0, 0.5, -0.3], [0.5, 1.0, 0.2], [-0.3, 0.2, 1.0]], dtype="float32", order="F"),
    )
    assert list(mg.daf_get_gene_markers_correlation_vector(daf, gene="A")) == [
        np.float32(1.0),
        np.float32(0.5),
        np.float32(-0.3),
    ]
    assert list(mg.daf_get_most_correlated_gene_indices(daf, gene="B", genes_count=1)) == [1]
    assert list(mg.daf_get_most_correlated_gene_indices(daf, gene="A", genes_count=2, is_anti_correlated=True)) == [3]
    assert list(mg.daf_get_most_correlated_gene_names(daf, gene="B", genes_count=1)) == ["A"]
    assert list(mg.daf_get_most_correlated_gene_names(daf, gene="A", genes_count=2, is_anti_correlated=True)) == ["C"]
    assert mg.MOST_CORRELATED_GENES_COUNT_FOR_GRAPHS == 200


def test_put_fixed_size_configuration() -> None:
    """
    A fixed size shows every point with the same size.
    """
    graph = sg.points_graph()
    mg.put_fixed_size_configuration(graph.points_sizes_vector_fields(), size=8)
    assert graph.configuration.points.sizes.fixed == 8


def test_get_matrices() -> None:
    """
    The matrix getters return ``numpy`` matrices, with the rows and columns as Julia has them.
    """
    daf = _test_daf()
    matrix = mg.daf_get_genes_expression_matrix(daf, genes=["A", "C"], entries=["M1"])
    assert matrix.shape == (2, 1)
    assert list(matrix[:, 0]) == [np.float32(0.1), np.float32(0.5)]

    matrix = mg.daf_get_axes_matrix(daf, rows_axis="gene", columns_axis="metacell", query_suffix=":: linear_fraction")
    assert matrix.shape == (3, 3)

    matrix = mg.daf_get_matrix_query(daf, query="@ gene @ metacell :: linear_fraction", row_entries=["C"])
    assert matrix.shape == (1, 3)
    matrix = mg.daf_get_matrix_query(
        daf, query="@ gene @ metacell :: linear_fraction", column_entries=[True, False, True]
    )
    assert matrix.shape == (3, 2)


def test_is_significant_gene_vector() -> None:
    """
    The genes with a significant fold in some entry, as a mask of the rows of the fold matrix. ``A`` and ``B`` reach
    a fold of 1 (half the median, or twice it), and ``C`` is flat.
    """
    daf = _test_daf()
    daf.set_matrix(
        "gene",
        "metacell",
        "log_linear_fraction",
        np.log2(np.array([[0.1, 0.2, 0.3], [0.3, 0.2, 0.1], [0.5, 0.5, 0.5]], dtype="float32", order="F")),
    )
    assert list(mg.daf_get_is_significant_gene_vector(daf, significant_fold=0.9, minimal_fold=0.5)) == [
        True,
        True,
        False,
    ]
    assert list(
        mg.daf_get_is_significant_gene_vector(daf, genes=["C", "A"], significant_fold=0.9, minimal_fold=0.5)
    ) == [False, True]
    with pytest.raises(Exception, match="no gene"):
        mg.daf_get_is_significant_gene_vector(daf, significant_fold=1.5, minimal_fold=0.5)


def test_fill_a_heatmap_graph() -> None:
    """
    A matrix source names both axes, and an annotation of one axis shares its entities.
    """
    daf = _test_daf()
    graph = sg.heatmap_graph()
    mg.daf_fill_genes_expression_matrix(graph.entries_matrix_fields(), daf, genes=[1, 2])
    mg.daf_fill_type(graph.columns_annotations_colors_vector_fields(index=graph.add_columns_annotation()), daf)
    mg.daf_fill_block(graph.columns_annotations_colors_vector_fields(index=graph.add_columns_annotation()), daf)
    graph.validate()
    assert _list(graph.data.rows.entities.names) == ["A", "B"]
    assert _list(graph.data.columns.entities.names) == ["M1", "M2", "M3"]
    matrix = graph.data.entries.matrix
    assert matrix is not None
    assert matrix.shape == (2, 3)
    assert _list(graph.data.columns.annotations[0].values.vector) == ["T1", "T2", ""]
    assert _list(graph.data.columns.annotations[1].values.vector) == ["B1", "B1", "B2"]


def test_fill_named_entries() -> None:
    """
    A fill which isn't given its entries fills the entries its sinks are already named after.
    """
    daf = _test_daf()
    graph = sg.heatmap_graph()
    mg.daf_fill_genes_expression_matrix(graph.entries_matrix_fields(), daf, genes=["A"], entries=["M3", "M1"])
    mg.daf_fill_block(graph.columns_annotations_colors_vector_fields(index=graph.add_columns_annotation()), daf)
    graph.validate()
    assert _list(graph.data.columns.annotations[0].values.vector) == ["B2", "B1"]
    assert _list(graph.data.columns.entities.names) == ["M3", "M1"]


def test_bucket_fills() -> None:
    """
    The generic fill and put of each display bucket, and a per-property fill, reach Julia.
    """
    daf = _test_daf()
    graph = sg.points_graph()
    mg.daf_fill_size(
        graph.x_axis_vector_fields(), daf, axis="metacell", property="n_cells", log_base=sg.LogBase.Log2Base
    )
    mg.daf_fill_category(graph.points_colors_vector_fields(), daf, axis="metacell", property="type")
    assert _list(graph.data.x.vector) == [10, 20, 30]
    assert graph.configuration.x_axis.scale.log_base == sg.LogBase.Log2Base
    assert _list(graph.data.points.colors.vector) == ["T1", "T2", ""]

    graph = sg.points_graph()
    names = ["M1", "M2", "M3"]
    mg.put_size_values(graph.x_axis_vector_fields(), np.array([1.0, 2.0, 3.0]), names)
    mg.put_category_values(
        graph.points_colors_vector_fields(), np.array(["B1", "B1", "B2"]), names, mg.daf_get_block_colors(daf)
    )
    assert _list(graph.data.x.vector) == [1.0, 2.0, 3.0]
    assert graph.configuration.points.colors.palette == mg.daf_get_block_colors(daf)

    heatmap = sg.heatmap_graph()
    mg.daf_fill_genes_expression_matrix(heatmap.entries_matrix_fields(), daf, genes=["A", "B"])
    mg.daf_fill_is_skeleton(heatmap.rows_annotations_colors_vector_fields(index=heatmap.add_rows_annotation()), daf)
    mg.daf_fill_boolean(
        heatmap.rows_annotations_colors_vector_fields(index=heatmap.add_rows_annotation()),
        daf,
        axis="gene",
        property="is_skeleton",
    )
    mg.put_boolean_values(
        heatmap.rows_annotations_colors_vector_fields(index=heatmap.add_rows_annotation()),
        np.array([True, False]),
        ["A", "B"],
    )
    heatmap.validate()
    assert _list(heatmap.data.rows.annotations[0].values.vector) == ["false", "true"]
    assert _list(heatmap.data.rows.annotations[1].values.vector) == ["false", "true"]
    assert _list(heatmap.data.rows.annotations[2].values.vector) == ["true", "false"]

    daf.set_vector(
        "gene", "correlation_between_cells_and_punctuated_metacells", np.array([0.5, -0.1, 0.2], dtype="float32")
    )
    graph = sg.points_graph()
    mg.daf_fill_correlation_between_cells_and_punctuated_metacells(graph.points_colors_vector_fields(), daf)
    assert graph.configuration.points.colors.scale.minimum == np.float32(-0.1)
    mg.daf_fill_correlation(
        graph.points_colors_vector_fields(),
        daf,
        axis="gene",
        property="correlation_between_cells_and_punctuated_metacells",
    )
    mg.put_correlation_values(graph.points_colors_vector_fields(), np.array([0.1, 0.2, 0.3]), ["A", "B", "C"])
    assert graph.configuration.points.colors.scale.minimum == 0
    assert list(mg.daf_get_correlation_between_cells_and_punctuated_metacells_vector(daf)) == list(
        mg.daf_get_correlation_vector(daf, axis="gene", property="correlation_between_cells_and_punctuated_metacells")
    )


def test_frame_sources() -> None:
    """
    A ``pandas`` frame is a source too, the way a gene report computed by ``metacellspy`` is.
    """
    frame = pd.DataFrame({"gene": ["A", "B"], "score": [0.5, 1.5], "is_marker": [True, False]})
    graph = sg.bars_graph()
    mg.gene_report_fill_column_vector_data(graph.values_axis_vector_fields(), frame, column="score", title="Score")
    mg.gene_report_fill_column_names_data(graph.bars_entities(), frame, column="gene")
    mg.gene_report_fill_column_boolean_annotation(
        graph.annotations_colors_vector_fields(index=graph.add_annotation()), frame, column="is_marker"
    )
    graph.validate()
    assert _list(graph.data.values.vector) == [0.5, 1.5]
    assert _list(_hover_texts(graph.data.bars)) == [
        "Score: 0.500<br>is_marker: true",
        "Score: 1.50<br>is_marker: false",
    ]
    assert _list(graph.data.bars.names) == ["A", "B"]
    assert _list(graph.data.annotations[0].values.vector) == ["true", "false"]
    assert list(mg.gene_report_get_column_vector(frame, column="score")) == [0.5, 1.5]


def test_hover_format() -> None:
    """
    A generic fill passes its ``hover_format`` to the hover line, leaving the values as they are.
    """
    frame = pd.DataFrame({"share": [0.25, 1.0]})
    graph = sg.bars_graph()
    mg.gene_report_fill_column_vector_data(
        graph.values_axis_vector_fields(),
        frame,
        column="share",
        title="Share",
        hover_format=sg.percent_format(digits=1),
    )
    assert _list(graph.data.values.vector) == [0.25, 1.0]
    assert _list(_hover_texts(graph.data.bars)) == ["Share: 25.0%", "Share: 100.0%"]

    daf = _test_daf()
    points = sg.points_graph()
    mg.daf_fill_axis_vector_data(
        points.x_axis_vector_fields(),
        daf,
        axis="metacell",
        query_suffix=": n_cells",
        title="Cells",
        hover_format=sg.scientific_format(digits=1),
    )
    assert _list(_hover_texts(points.data.points.entities)) == ["Cells: 1.0e+01", "Cells: 2.0e+01", "Cells: 3.0e+01"]

    heatmap = sg.heatmap_graph()
    mg.daf_fill_axes_matrix_data(
        heatmap.entries_matrix_fields(),
        daf,
        rows_axis="gene",
        columns_axis="metacell",
        query_suffix=":: linear_fraction",
        hover_format=sg.number_format(digits=2),
    )
    cells_hovers = _hover_texts(heatmap.data.cells)
    assert cells_hovers is not None
    assert cells_hovers[0, 0] == "0.10"


def test_bucket_hover_formats() -> None:
    """
    The data sources of a bucket show the hovers by the bucket's hover format, unless given another one. A log-scaled
    bucket adds each value's exponent.
    """
    daf = _test_daf()
    points = sg.points_graph()
    mg.daf_fill_n_cells(points.x_axis_vector_fields(), daf)
    assert _list(_hover_texts(points.data.points.entities)) == [
        "n_cells: 10 (<sub>10</sub>1.00)",
        "n_cells: 20 (<sub>10</sub>1.30)",
        "n_cells: 30 (<sub>10</sub>1.48)",
    ]

    points = sg.points_graph()
    mg.put_correlation_values(points.x_axis_vector_fields(), np.array([0.1234, -0.5]), ["A", "B"], title="Correlation")
    assert _list(_hover_texts(points.data.points.entities)) == ["Correlation: 0.123", "Correlation: -0.500"]

    points = sg.points_graph()
    mg.put_size_values(
        points.x_axis_vector_fields(),
        np.array([12.34, 5.0]),
        ["A", "B"],
        title="Mean",
        hover_format=mg.MEAN_SIZE_HOVER_FORMAT_FOR_GRAPHS,
    )
    assert _list(_hover_texts(points.data.points.entities)) == [
        "Mean: 12.3 (<sub>10</sub>1.09)",
        "Mean: 5.0 (<sub>10</sub>0.70)",
    ]


def test_put_data_and_configuration() -> None:
    """
    Data and configuration already in hand are written by the ``put_`` functions.
    """
    graph = sg.points_graph()
    sg.put_vector_data(graph.x_axis_vector_fields(), np.array([1.0, 2.0]), title="X")
    sg.put_vector_names_data(graph.points_entities(), ["a", "b"])
    mg.put_umap_data(graph.y_axis_vector_fields(), np.array([3.0, 4.0]))
    mg.put_coordinates_configuration(graph.y_axis_vector_fields())
    mg.put_size_configuration(graph.x_axis_vector_fields())
    mg.put_category_configuration(graph.points_colors_vector_fields(), {"a": "red"}, title="kind", show_legend=False)
    assert _list(graph.data.x.vector) == [1.0, 2.0]
    assert _list(graph.data.points.entities.names) == ["a", "b"]
    assert _list(graph.data.y.vector) == [3.0, 4.0]
    assert not graph.configuration.y_axis.show_ticks
    assert graph.configuration.x_axis.scale.log_base == sg.LogBase.Log10Base
    assert graph.configuration.x_axis.scale.log_regularization == 1
    assert _palette(graph.configuration.points.colors.palette) == {"a": "red"}
    assert graph.configuration.points.colors.title == "kind"
    combined_graph = sg.points_graph()
    combined = sg.CombinedCategoricalPalette(palettes=[{"a": "red"}, {"": "grey"}])
    mg.put_category_configuration(combined_graph.points_colors_vector_fields(), combined)
    assert combined_graph.configuration.points.colors.palette == combined
    with pytest.raises(TypeError, match="expected a Palette or a mapping of categories to colors, got list"):
        mg.put_category_configuration(combined_graph.points_colors_vector_fields(), ["red"])  # type: ignore[arg-type]
    assert not graph.configuration.points.colors.legend.show

    graph = sg.points_graph()
    mg.put_correlation_configuration(graph.points_colors_vector_fields(), np.array([0.2, 0.6]))
    assert graph.configuration.points.colors.scale.minimum == 0
    assert graph.configuration.points.colors.scale.maximum == np.float32(0.6)


def test_entry_masks() -> None:
    """
    The entry masks cover the whole axis, and combine to pick the entries of another data source.
    """
    daf = _test_daf()
    daf.set_matrix("block", "block", "is_in_neighborhood", np.array([[True, True], [False, True]], order="F"))
    daf.set_matrix(
        "metacell", "block", "is_in_environment", np.array([[True, False], [True, True], [False, True]], order="F")
    )
    is_t2 = mg.daf_get_is_in_categories_vector(daf, axis="metacell", property="type", categories=["T2"])
    assert list(is_t2) == [False, True, False]
    assert list(mg.daf_get_is_in_neighborhood_vector(daf, block="B1")) == [True, True, False]
    assert list(mg.daf_get_is_in_neighborhood_vector(daf, axis="block", block="B2")) == [True, True]
    is_in_environment = mg.daf_get_is_in_environment_vector(daf, block="B2")
    assert list(is_in_environment) == [False, True, True]
    assert list(mg.daf_get_axis_entries_vector(daf, axis="metacell", entries=is_t2 & is_in_environment)) == ["M2"]


def test_pooled_UMIs() -> None:  # pylint: disable=invalid-name
    """
    The UMIs of each gene, pooled over some of the metacells (all of them by default).
    """
    daf = _test_daf()
    daf.set_matrix(
        "gene", "metacell", "UMIs", np.array([[100, 200, 900], [300, 400, 100], [5, 5, 5]], dtype="uint32", order="F")
    )
    assert list(mg.daf_get_pooled_UMIs_vector(daf)) == [1200, 800, 15]
    assert list(mg.daf_get_pooled_UMIs_vector(daf, pooled_entries=["M1", "M3"], entries=["C", "A"])) == [10, 1000]


def test_differential_expression_report() -> None:
    """
    The report comes back as a ``pandas`` frame, with a row per gene which has enough UMIs. The same report is computed
    from the UMIs in hand.
    """
    daf = _test_daf()
    daf.set_matrix(
        "gene", "metacell", "UMIs", np.array([[100, 200, 900], [300, 400, 100], [5, 5, 5]], dtype="uint32", order="F")
    )
    daf.set_vector("gene", "is_marker", np.array([True, True, True]))
    daf.set_vector("gene", "is_lateral", np.array([False, True, False]))
    assert list(mg.daf_get_is_pertinent_marker_vector(daf)) == [True, False, True]
    assert list(mg.daf_get_pertinent_marker_gene_indices(daf)) == [1, 3]
    assert list(mg.daf_get_pertinent_marker_gene_names(daf)) == ["A", "C"]

    report = mg.daf_get_differential_expression_report(daf, x_entries=["M1", "M2"], y_entries=["M3"])
    assert isinstance(report, pd.DataFrame)
    assert list(report.columns) == [
        "gene",
        "x_UMIs",
        "y_UMIs",
        "x_fraction",
        "y_fraction",
        "fold",
        "q_value",
        "is_lateral",
    ]
    assert list(report["gene"]) == ["A", "B"]
    assert list(report["x_UMIs"]) == [300, 700]
    assert list(report["y_UMIs"]) == [900, 100]
    assert list(report["is_lateral"]) == [False, True]
    pooled_fractions = mg.daf_get_pooled_fraction_vector(daf, pooled_entries=["M1", "M2"], entries=["A", "B"])
    assert list(pooled_fractions) == list(report["x_fraction"])

    in_hand_report = mg.get_differential_expression_report_of_UMIs(
        gene_names=np.array(["A", "B", "C"], dtype=str),
        x_UMIs_per_gene=np.array([300, 700, 10], dtype="uint64"),
        y_UMIs_per_gene=np.array([900, 100, 5], dtype="uint64"),
        x_total_UMIs=3000,
        y_total_UMIs=3000,
        is_lateral_per_gene=np.array([False, True, False]),
        is_marker_per_gene=np.array([True, True, True]),
    )
    pd.testing.assert_frame_equal(in_hand_report, report)
