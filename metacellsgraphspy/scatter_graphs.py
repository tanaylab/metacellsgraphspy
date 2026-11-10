"""
Scatter graphs of a metacells repository. See the Julia
`documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html>`__ for details.
"""

from dafpy import DafReader
from somegraphspy import LogBase
from somegraphspy import PointsGraph
from somegraphspy import PointsGraphConfiguration
from somegraphspy.julia_import import _to_julia

from .data_sources import Entries
from .julia_import import DEFAULT
from .julia_import import DefaultValue
from .julia_import import _given
from .julia_import import _to_julia_array
from .julia_import import jl

__all__ = [
    "add_gene_gene_default_colors",
    "add_gene_gene_default_sizes",
    "gene_base_delta_correlations_graph",
    "gene_gene_graph",
    "put_hidden_entries_configuration",
    "umap_graph",
]


def gene_gene_graph(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    x_gene: str,
    y_gene: str,
    entries: Entries | None | DefaultValue = DEFAULT,
    gene_fraction_regularization: float | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    percent: bool | DefaultValue = DEFAULT,
    same_scale: bool | DefaultValue = DEFAULT,
    maximum_fraction: float | None | DefaultValue = DEFAULT,
) -> PointsGraph:
    """
    The expression of ``x_gene`` against ``y_gene``, a point per each of the ``entries`` of the ``axis`` (by default,
    the metacells), on log scale. Both axes use the same ``log_base`` (10 by default, or linear for ``None``), and show
    the fractions as percents if ``percent`` (by default). By default, both axes have the ``same_scale``, from a
    fraction of 0 to the ``maximum_fraction`` (by default,
    :py:obj:`~metacellsgraphspy.data_sources.MAXIMUM_GENE_FRACTION_FOR_GRAPHS`, or the data's range for ``None``). See
    the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html#MetacellsGraphs.ScatterGraphs.gene_gene_graph>`__
    for details.
    """
    return PointsGraph.wrap_jl_object(
        jl.MetacellsGraphs.gene_gene_graph(
            daf,
            x_gene=x_gene,
            y_gene=y_gene,
            **_given(
                axis=axis,
                entries=_to_julia_array(entries),
                gene_fraction_regularization=gene_fraction_regularization,
                log_base=_to_julia(log_base),
                percent=percent,
                same_scale=same_scale,
                maximum_fraction=maximum_fraction,
            ),
        )
    )


def add_gene_gene_default_colors(graph: PointsGraph, daf: DafReader, *, axis: str | DefaultValue = DEFAULT) -> None:
    """
    Add the default colors of the points (the entries of the ``axis``, by default the metacells) of a
    :py:func:`gene_gene_graph` of the ``daf``, if the ``daf`` has their data. See the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html#MetacellsGraphs.ScatterGraphs.add_gene_gene_default_colors!>`__
    for details.
    """
    jl.MetacellsGraphs.add_gene_gene_default_colors_b(_to_julia(graph), daf, **_given(axis=axis))


def add_gene_gene_default_sizes(graph: PointsGraph, daf: DafReader, *, axis: str | DefaultValue = DEFAULT) -> None:
    """
    Add the default sizes of the points (the entries of the ``axis``, by default the metacells) of a
    :py:func:`gene_gene_graph` of the ``daf``, if the ``daf`` has their data. See the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html#MetacellsGraphs.ScatterGraphs.add_gene_gene_default_sizes!>`__
    for details.
    """
    jl.MetacellsGraphs.add_gene_gene_default_sizes_b(_to_julia(graph), daf, **_given(axis=axis))


def umap_graph(
    daf: DafReader, *, axis: str | DefaultValue = DEFAULT, entries: Entries | None | DefaultValue = DEFAULT
) -> PointsGraph:
    """
    The 2D UMAP embedding, a point per each of the ``entries`` of the ``axis`` (by default, the metacells). See the
    Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html#MetacellsGraphs.ScatterGraphs.umap_graph>`__
    for details.
    """
    return PointsGraph.wrap_jl_object(
        jl.MetacellsGraphs.umap_graph(daf, **_given(axis=axis, entries=_to_julia_array(entries)))
    )


def gene_base_delta_correlations_graph(
    *,
    daf: DafReader,
    base_daf: DafReader,
    gene: str,
    axis: str | DefaultValue = DEFAULT,
    base_axis: str | DefaultValue = DEFAULT,
    entries: Entries | None | DefaultValue = DEFAULT,
    gene_fraction_regularization: float | DefaultValue = DEFAULT,
) -> PointsGraph:
    """
    What the metacells did to one gene, a point per each of the ``entries`` of the ``axis`` (by default, the base
    blocks): how much its correlation with the cells changed, against how much of the gene there is in the entry. See
    the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html#MetacellsGraphs.ScatterGraphs.gene_base_delta_correlations_graph>`__
    for details.
    """
    return PointsGraph.wrap_jl_object(
        jl.MetacellsGraphs.gene_base_delta_correlations_graph(
            daf=daf,
            base_daf=base_daf,
            gene=gene,
            **_given(
                axis=axis,
                base_axis=base_axis,
                entries=_to_julia_array(entries),
                gene_fraction_regularization=gene_fraction_regularization,
            ),
        )
    )


def put_hidden_entries_configuration(configuration: PointsGraphConfiguration) -> None:
    """
    Exclude the hidden (masked) entries from the ranges of the axes, as :py:func:`gene_base_delta_correlations_graph`
    does. See the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html#MetacellsGraphs.ScatterGraphs.put_hidden_entries_configuration!>`__
    for details.
    """
    jl.MetacellsGraphs.put_hidden_entries_configuration_b(_to_julia(configuration))
