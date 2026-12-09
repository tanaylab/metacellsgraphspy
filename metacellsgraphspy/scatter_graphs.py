"""
Scatter graphs of a metacells repository. See the Julia
`documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html>`__ for details.
"""

import pandas as pd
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
from .julia_import import _to_julia_frame
from .julia_import import jl

__all__ = [
    "add_differential_expression_default_sizes",
    "add_gene_gene_default_colors",
    "add_gene_gene_default_sizes",
    "add_umap_default_sizes",
    "differential_expression_graph",
    "gene_base_delta_correlations_graph",
    "gene_gene_graph",
    "put_differential_expression_configuration",
    "put_differential_expression_values",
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
    figure_title: str | None | DefaultValue = DEFAULT,
) -> PointsGraph:
    """
    The expression of ``x_gene`` against ``y_gene``, a point per each of the ``entries`` of the ``axis`` (by default,
    the metacells), on log scale. Both axes use the same ``log_base`` (10 by default, or linear for ``None``), and show
    the fractions as percents if ``percent`` (by default). By default, both axes have the ``same_scale``, from a
    fraction of 0 to the ``maximum_fraction`` (by default,
    :py:obj:`~metacellsgraphspy.data_sources.MAXIMUM_GENE_FRACTION_FOR_GRAPHS`, or the data's range for ``None``). The
    ``figure_title`` (if any) is the title of the whole graph. See the Julia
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
                figure_title=figure_title,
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
    :py:func:`gene_gene_graph` of the ``daf``: their numbers of cells, or, without them, the fixed size of the entries
    of the ``axis``. See the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html#MetacellsGraphs.ScatterGraphs.add_gene_gene_default_sizes!>`__
    for details.
    """
    jl.MetacellsGraphs.add_gene_gene_default_sizes_b(_to_julia(graph), daf, **_given(axis=axis))


def add_umap_default_sizes(graph: PointsGraph, daf: DafReader, *, axis: str | DefaultValue = DEFAULT) -> None:
    """
    Add the default sizes of the points (the entries of the ``axis``, by default the metacells) of a
    :py:func:`umap_graph` of the ``daf``: their numbers of cells, or, without them, the fixed size of the entries of
    the ``axis``. See the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html#MetacellsGraphs.ScatterGraphs.add_umap_default_sizes!>`__
    for details.
    """
    jl.MetacellsGraphs.add_umap_default_sizes_b(_to_julia(graph), daf, **_given(axis=axis))


def add_differential_expression_default_sizes(graph: PointsGraph) -> None:
    """
    Add the default sizes of the points (the genes) of a :py:func:`differential_expression_graph`: the fixed size of
    genes (:py:obj:`~metacellsgraphspy.data_sources.GENE_POINT_SIZE_FOR_GRAPHS`). See the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html#MetacellsGraphs.ScatterGraphs.add_differential_expression_default_sizes!>`__
    for details.
    """
    jl.MetacellsGraphs.add_differential_expression_default_sizes_b(_to_julia(graph))


def differential_expression_graph(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    x_entries: Entries,
    y_entries: Entries,
    x_title: str | DefaultValue = DEFAULT,
    y_title: str | DefaultValue = DEFAULT,
    genes: Entries | DefaultValue = DEFAULT,
    gene_fraction_regularization: float | DefaultValue = DEFAULT,
    log_base: LogBase | DefaultValue = DEFAULT,
    percent: bool | DefaultValue = DEFAULT,
    same_scale: bool | DefaultValue = DEFAULT,
    maximum_fraction: float | None | DefaultValue = DEFAULT,
    band_fold: float | None | DefaultValue = DEFAULT,
    min_significant_gene_UMIs: int | DefaultValue = DEFAULT,  # pylint: disable=invalid-name
    max_q_value: float | DefaultValue = DEFAULT,
    labels_count: int | DefaultValue = DEFAULT,
    figure_title: str | None | DefaultValue = DEFAULT,
) -> PointsGraph:
    """
    The expression of the ``genes`` (by default, the markers) in two groups of entries of the ``axis`` (by default, the
    metacells), a point per gene: its fraction in the ``x_entries`` against its fraction in the ``y_entries``, on log
    scale. The ``x_title`` and the ``y_title`` name the two groups. The color of a gene says whether it differs
    significantly between the groups, and whether it is lateral. The ``figure_title`` (if any) is the title of the whole
    graph. See the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html#MetacellsGraphs.ScatterGraphs.differential_expression_graph>`__
    for details.
    """
    return PointsGraph.wrap_jl_object(
        jl.MetacellsGraphs.differential_expression_graph(
            daf,
            x_entries=_to_julia_array(x_entries),
            y_entries=_to_julia_array(y_entries),
            **_given(
                axis=axis,
                x_title=x_title,
                y_title=y_title,
                genes=_to_julia_array(genes),
                gene_fraction_regularization=gene_fraction_regularization,
                log_base=_to_julia(log_base),
                percent=percent,
                same_scale=same_scale,
                maximum_fraction=maximum_fraction,
                band_fold=band_fold,
                min_significant_gene_UMIs=min_significant_gene_UMIs,
                max_q_value=max_q_value,
                labels_count=labels_count,
                figure_title=figure_title,
            ),
        )
    )


def put_differential_expression_values(
    graph: PointsGraph,
    report: pd.DataFrame,
    *,
    max_q_value: float | DefaultValue = DEFAULT,
    band_fold: float | None | DefaultValue = DEFAULT,
    labels_count: int | DefaultValue = DEFAULT,
) -> None:
    """
    Put the comparison of the two groups of a differential expression ``report`` (see
    :py:func:`~metacellsgraphspy.data_sources.get_differential_expression_report`) into the ``graph``, a point per
    gene: its color by its significance (its q value, and its fold against the ``band_fold``), labels on the
    significant genes with the highest and the lowest folds, and the fold and q value of each gene in its hover. The
    coordinates (see :py:func:`~metacellsgraphspy.data_sources.fill_pooled_fraction`) and the rest of the hovers come
    from other data sources. See the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html#MetacellsGraphs.ScatterGraphs.put_differential_expression_values!>`__
    for details.
    """
    jl.MetacellsGraphs.put_differential_expression_values_b(
        _to_julia(graph),
        _to_julia_frame(report),
        **_given(max_q_value=max_q_value, band_fold=band_fold, labels_count=labels_count),
    )


def put_differential_expression_configuration(
    configuration: PointsGraphConfiguration,
    *,
    x_title: str | DefaultValue = DEFAULT,
    y_title: str | DefaultValue = DEFAULT,
    gene_fraction_regularization: float | DefaultValue = DEFAULT,
    log_base: LogBase | DefaultValue = DEFAULT,
    percent: bool | DefaultValue = DEFAULT,
    same_scale: bool | DefaultValue = DEFAULT,
    maximum_fraction: float | None | DefaultValue = DEFAULT,
    band_fold: float | None | DefaultValue = DEFAULT,
) -> None:
    """
    Show the genes put by :py:func:`put_differential_expression_values`: their fractions in the X group against their
    fractions in the Y group, on log scales, with diagonal bands at ``2^band_fold`` and ``2^-band_fold`` around the
    line where they are equal. See the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html#MetacellsGraphs.ScatterGraphs.put_differential_expression_configuration!>`__
    for details.
    """
    jl.MetacellsGraphs.put_differential_expression_configuration_b(
        _to_julia(configuration),
        **_given(
            x_title=x_title,
            y_title=y_title,
            gene_fraction_regularization=gene_fraction_regularization,
            log_base=_to_julia(log_base),
            percent=percent,
            same_scale=same_scale,
            maximum_fraction=maximum_fraction,
            band_fold=band_fold,
        ),
    )


def umap_graph(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | None | DefaultValue = DEFAULT,
    figure_title: str | None | DefaultValue = DEFAULT,
) -> PointsGraph:
    """
    The 2D UMAP embedding, a point per each of the ``entries`` of the ``axis`` (by default, the metacells). The
    ``figure_title`` (if any) is the title of the whole graph. See the Julia
    `documentation <https://tanaylab.github.io/MetacellsGraphs.jl/v0.1.0/scatter_graphs.html#MetacellsGraphs.ScatterGraphs.umap_graph>`__
    for details.
    """
    return PointsGraph.wrap_jl_object(
        jl.MetacellsGraphs.umap_graph(
            daf, **_given(axis=axis, entries=_to_julia_array(entries), figure_title=figure_title)
        )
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
    figure_title: str | None | DefaultValue = DEFAULT,
) -> PointsGraph:
    """
    What the metacells did to one gene, a point per each of the ``entries`` of the ``axis`` (by default, the base
    blocks): how much its correlation with the cells changed, against how much of the gene there is in the entry. The
    ``figure_title`` (if any) is the title of the whole graph. See the Julia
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
                figure_title=figure_title,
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
