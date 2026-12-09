"""
Heatmap graphs of a metacells repository. See the Julia
`documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/heatmap_graphs.html>`__ for details.
"""

from dafpy import DafReader
from somegraphspy import HeatmapGraph
from somegraphspy import HeatmapGraphConfiguration
from somegraphspy.julia_import import _to_julia

from .data_sources import Entries
from .julia_import import DEFAULT
from .julia_import import DefaultValue
from .julia_import import _given
from .julia_import import _to_julia_array
from .julia_import import jl

__all__ = [
    "add_genes_heatmap_default_columns_annotations",
    "add_genes_heatmap_default_rows_annotations",
    "genes_heatmap_graph",
    "put_genes_heatmap_configuration",
]


def genes_heatmap_graph(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    genes: Entries | None | DefaultValue = DEFAULT,
    entries: Entries | None | DefaultValue = DEFAULT,
    rows_axis_title: str | None | DefaultValue = DEFAULT,
    columns_axis_title: str | None | DefaultValue = DEFAULT,
    max_fold: float | DefaultValue = DEFAULT,
    significant_fold: float | None | DefaultValue = DEFAULT,
    minimal_fold: float | DefaultValue = DEFAULT,
    figure_title: str | None | DefaultValue = DEFAULT,
) -> HeatmapGraph:
    """
    The expression of the ``genes`` (by default, the
    :py:obj:`~metacellsgraphspy.data_sources.TOP_MARKERS_COUNT_FOR_GRAPHS` strongest markers) in each of the
    ``entries`` of the ``axis`` (by default, the metacells), as the fold factor of the gene from its median across the
    entries. Unless the ``significant_fold`` is ``None``, the folds are pruned (see
    :py:func:`~metacellsgraphspy.data_sources.get_genes_fold_matrix`), and the genes with no significant fold are
    hidden. The ``figure_title`` (if any) is the title of the whole graph. See the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/heatmap_graphs.html#MetacellsGraphs.HeatmapGraphs.genes_heatmap_graph>`__
    for details.
    """
    return HeatmapGraph.wrap_jl_object(
        jl.MetacellsGraphs.genes_heatmap_graph(
            daf,
            **_given(
                axis=axis,
                genes=_to_julia_array(genes),
                entries=_to_julia_array(entries),
                rows_axis_title=rows_axis_title,
                columns_axis_title=columns_axis_title,
                max_fold=max_fold,
                significant_fold=significant_fold,
                minimal_fold=minimal_fold,
                figure_title=figure_title,
            ),
        )
    )


def put_genes_heatmap_configuration(
    configuration: HeatmapGraphConfiguration,
    *,
    n_genes: int,
    n_entries: int,
    rows_axis_title: str | None | DefaultValue = DEFAULT,
    columns_axis_title: str | None | DefaultValue = DEFAULT,
) -> None:
    """
    Lay out a heatmap of ``n_genes`` genes (the rows) by ``n_entries`` entries (the columns), as
    :py:func:`genes_heatmap_graph` shows it. See the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/heatmap_graphs.html#MetacellsGraphs.HeatmapGraphs.put_genes_heatmap_configuration!>`__
    for details.
    """
    jl.MetacellsGraphs.put_genes_heatmap_configuration_b(
        _to_julia(configuration),
        n_genes=n_genes,
        n_entries=n_entries,
        **_given(rows_axis_title=rows_axis_title, columns_axis_title=columns_axis_title),
    )


def add_genes_heatmap_default_rows_annotations(graph: HeatmapGraph, daf: DafReader) -> None:
    """
    Add the default annotations of the rows (the genes) of a :py:func:`genes_heatmap_graph` of the ``daf``, leaving out
    those whose data the ``daf`` doesn't have. See the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/heatmap_graphs.html#MetacellsGraphs.HeatmapGraphs.add_genes_heatmap_default_rows_annotations!>`__
    for details.
    """
    jl.MetacellsGraphs.add_genes_heatmap_default_rows_annotations_b(_to_julia(graph), daf)


def add_genes_heatmap_default_columns_annotations(
    graph: HeatmapGraph, daf: DafReader, *, axis: str | DefaultValue = DEFAULT
) -> None:
    """
    Add the default annotations of the columns (the entries of the ``axis``, by default the metacells) of a
    :py:func:`genes_heatmap_graph` of the ``daf``, leaving out those whose data the ``daf`` doesn't have. See the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/heatmap_graphs.html#MetacellsGraphs.HeatmapGraphs.add_genes_heatmap_default_columns_annotations!>`__
    for details.
    """
    jl.MetacellsGraphs.add_genes_heatmap_default_columns_annotations_b(_to_julia(graph), daf, **_given(axis=axis))
