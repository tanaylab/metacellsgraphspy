"""
Test the bridge through which a Julia call fills the sinks of generated Python graphs.
"""

# pylint: disable=missing-function-docstring,protected-access

from typing import Any
from typing import List

import numpy as np
import pytest
from somegraphspy import somegraphs_schema as schema

from metacellsgraphspy.julia_bridge import _julia_call
from metacellsgraphspy.julia_bridge import _julia_graph
from metacellsgraphspy.julia_import import jl

jl.seval("""
    function _test_bridge_put_names_by_keyword(; sinks::Any)::Nothing
        SomeGraphs.put_vector_names_data!(sinks, ["A", "B", "C"])
        return nothing
    end

    function _test_bridge_set_figure_title(graph::Any)::Nothing
        graph.data.figure_title = "Title"
        return nothing
    end
    """)


def _entries(array: np.ndarray | None) -> List[Any]:
    assert array is not None
    return list(array)


def test_fills_the_leaves_of_a_view() -> None:
    graph = schema.PointsGraph()
    colors = graph.points_colors_vector_fields()
    values = colors.data.values
    assert _julia_call(jl.SomeGraphs.put_vector_data_b, colors, ["a", "b", "a"], title="Type") is None
    assert colors.data.values is values
    assert _entries(values.vector) == ["a", "b", "a"]
    hover_lines = colors.data.entities.hover_lines
    assert len(hover_lines) == 1
    assert isinstance(hover_lines[0], schema.VectorHoverValues)
    assert hover_lines[0].title == "Type"
    assert _entries(graph.points_colors_vector_fields().data.values.vector) == ["a", "b", "a"]


def test_fills_the_leaves_other_views_share() -> None:
    graph = schema.PointsGraph()
    colors = graph.points_colors_vector_fields()
    _julia_call(jl.SomeGraphs.put_vector_names_data_b, colors, ["A", "B", "C"])
    assert _entries(colors.data.entities.names) == ["A", "B", "C"]
    assert _entries(graph.points_sizes_vector_fields().data.entities.names) == ["A", "B", "C"]


def test_fills_a_leaf() -> None:
    entities = schema.VectorEntitiesData()
    _julia_call(jl.SomeGraphs.put_vector_names_data_b, entities, ["A", "B"])
    assert _entries(entities.names) == ["A", "B"]


@pytest.mark.parametrize("make_sinks", [tuple, list])
def test_fills_several_sinks(make_sinks: type) -> None:
    graphs = [schema.PointsGraph(), schema.PointsGraph()]
    sinks = make_sinks(graph.points_sizes_vector_fields() for graph in graphs)
    _julia_call(jl.SomeGraphs.put_vector_data_b, sinks, [1.0, 2.0, 3.0])
    for graph in graphs:
        assert _entries(graph.points_sizes_vector_fields().data.values.vector) == [1.0, 2.0, 3.0]


def test_fills_a_sink_given_by_keyword() -> None:
    graph = schema.PointsGraph()
    _julia_call(jl._test_bridge_put_names_by_keyword, sinks=graph.points_colors_vector_fields())
    assert _entries(graph.points_colors_vector_fields().data.entities.names) == ["A", "B", "C"]


def test_returns_a_graph() -> None:
    graph = _julia_call(jl.SomeGraphs.points_graph, figure_title="Title")
    assert isinstance(graph, schema.PointsGraph)
    assert graph.data.figure_title == "Title"


def test_returns_other_results_as_is() -> None:
    assert _julia_call(jl.length, [1.0, 2.0, 3.0]) == 3


def test_changes_a_graph() -> None:
    graph = schema.PointsGraph()
    data = graph.data
    assert _julia_call(jl._test_bridge_set_figure_title, graph) is None
    assert graph.data is data
    assert data.figure_title == "Title"


def test_refuses_a_graph_among_sinks() -> None:
    with pytest.raises(TypeError, match="a PointsGraph goes to Julia only by its sinks"):
        _julia_call(jl.SomeGraphs.put_vector_data_b, [schema.PointsGraph()], [1.0, 2.0])


def test_refuses_a_view_holding_its_graph() -> None:
    with pytest.raises(TypeError, match="a HeatmapSide doesn't go to Julia by its leaves"):
        _julia_call(jl.SomeGraphs.put_vector_data_b, schema.HeatmapGraph().rows_side(), [1.0, 2.0])


def test_sends_a_heatmap_matrix_not_transposed() -> None:
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    graph = schema.heatmap_graph(
        entries=schema.MatrixTitledData(matrix=values),
        rows=schema.HeatmapSideData(entities=schema.VectorEntitiesData(names=["r1", "r2"])),
        columns=schema.HeatmapSideData(entities=schema.VectorEntitiesData(names=["c1", "c2", "c3"])),
    )
    julia_matrix = _julia_graph(graph).data.entries.matrix
    assert tuple(julia_matrix.shape) == values.shape
    assert julia_matrix[0, 2] == values[0, 2]
