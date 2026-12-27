"""
Bar graphs of a metacells repository. See the Julia
:jl:`documentation <bar_graphs.html>` for details.
"""

from dafpy import DafReader
from somegraphspy import SeriesBarsGraph
from somegraphspy import SeriesBarsGraphConfiguration
from somegraphspy.julia_bridge import _julia_call
from somegraphspy.julia_bridge import _python_graph

from .julia_import import DEFAULT
from .julia_import import DefaultValue
from .julia_import import _given
from .julia_import import jl

__all__ = [
    "add_changed_genes_default_annotations",
    "degraded_genes_graph",
    "improved_genes_graph",
    "put_changed_genes_configuration",
]


def improved_genes_graph(
    *,
    daf: DafReader,
    base_daf: DafReader,
    genes_count: int | DefaultValue = DEFAULT,
    regulators_count: int | DefaultValue = DEFAULT,
    figure_title: str | None | DefaultValue = DEFAULT,
) -> SeriesBarsGraph:
    """
    The genes whose correlation with their cells the metacells improved in the most of the base neighborhoods. The
    ``figure_title`` (if any) is the title of the whole graph. See the Julia
    :jl:`documentation <bar_graphs.html#MetacellsGraphs.BarGraphs.improved_genes_graph>`
    for details.
    """
    return _python_graph(
        jl.MetacellsGraphs.improved_genes_graph(
            daf=daf,
            base_daf=base_daf,
            **_given(genes_count=genes_count, regulators_count=regulators_count, figure_title=figure_title),
        ),
        SeriesBarsGraph,
    )


def degraded_genes_graph(
    *,
    daf: DafReader,
    base_daf: DafReader,
    genes_count: int | DefaultValue = DEFAULT,
    regulators_count: int | DefaultValue = DEFAULT,
    figure_title: str | None | DefaultValue = DEFAULT,
) -> SeriesBarsGraph:
    """
    The genes whose correlation with their cells the metacells degraded in the most of the base neighborhoods. The
    ``figure_title`` (if any) is the title of the whole graph. See the Julia
    :jl:`documentation <bar_graphs.html#MetacellsGraphs.BarGraphs.degraded_genes_graph>`
    for details.
    """
    return _python_graph(
        jl.MetacellsGraphs.degraded_genes_graph(
            daf=daf,
            base_daf=base_daf,
            **_given(genes_count=genes_count, regulators_count=regulators_count, figure_title=figure_title),
        ),
        SeriesBarsGraph,
    )


def put_changed_genes_configuration(configuration: SeriesBarsGraphConfiguration) -> None:
    """
    Lay out a butterfly of genes, as :py:func:`improved_genes_graph` and :py:func:`degraded_genes_graph` show it. See
    the Julia
    :jl:`documentation <bar_graphs.html#MetacellsGraphs.BarGraphs.put_changed_genes_configuration!>`
    for details.
    """
    _julia_call(jl.MetacellsGraphs.put_changed_genes_configuration_b, configuration)


def add_changed_genes_default_annotations(graph: SeriesBarsGraph, *, daf: DafReader, base_daf: DafReader) -> None:
    """
    Add the default annotations of the bars (the genes) of an :py:func:`improved_genes_graph` or a
    :py:func:`degraded_genes_graph`, read from the ``base_daf``, leaving out those whose data it doesn't have. See the
    Julia
    :jl:`documentation <bar_graphs.html#MetacellsGraphs.BarGraphs.add_changed_genes_default_annotations!>`
    for details.
    """
    _julia_call(jl.MetacellsGraphs.add_changed_genes_default_annotations_b, graph, daf=daf, base_daf=base_daf)
