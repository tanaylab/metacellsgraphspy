"""
Graphs of a metacells ``AnnData`` (e.g., read from an ``h5ad`` file).

These are the ``AnnData`` counterparts of some of the ``Daf`` graphs. They are implemented in Python only, using the
:py:mod:`~metacellsgraphspy.anndata_data_sources`. Each ``obs`` entry is a metacell, each ``var`` entry is a gene, and
``X`` holds the expression level of each gene in each metacell (typically a geometric mean, used as it is stored).
"""

import numpy as np
from anndata import AnnData  # type: ignore
from somegraphspy import HeatmapGraph
from somegraphspy import LogBase
from somegraphspy import PointsGraph
from somegraphspy import heatmap_graph
from somegraphspy import points_graph
from somegraphspy import put_vector_mask_data

from .anndata_data_sources import _memoized
from .anndata_data_sources import ad_fill_gene_expression
from .anndata_data_sources import ad_fill_genes_fold_matrix
from .anndata_data_sources import ad_fill_is_lateral
from .anndata_data_sources import ad_fill_n_cells
from .anndata_data_sources import ad_fill_pooled_fraction
from .anndata_data_sources import ad_fill_pooled_UMIs
from .anndata_data_sources import ad_fill_type
from .anndata_data_sources import ad_get_default_type
from .anndata_data_sources import ad_get_differential_expression_report
from .anndata_data_sources import ad_get_genes_fold_matrix
from .anndata_data_sources import ad_get_top_marker_gene_indices
from .anndata_data_sources import ad_get_type_axes
from .data_sources import MAXIMUM_GENE_FRACTION_FOR_GRAPHS
from .data_sources import METACELL_POINT_SIZE_FOR_GRAPHS
from .data_sources import SIGNIFICANT_FOLD_FROM_MEDIAN_FOR_GRAPHS
from .data_sources import TOP_MARKERS_COUNT_FOR_GRAPHS
from .data_sources import Entries
from .data_sources import daf_get_differential_expression_report
from .data_sources import function_default
from .data_sources import put_fixed_size_configuration
from .heatmap_graphs import put_genes_heatmap_configuration
from .julia_import import DEFAULT
from .julia_import import DefaultValue
from .scatter_graphs import differential_expression_graph
from .scatter_graphs import put_differential_expression_configuration
from .scatter_graphs import put_differential_expression_values

__all__ = [
    "ad_add_gene_gene_default_colors",
    "ad_add_gene_gene_default_sizes",
    "ad_add_genes_heatmap_default_columns_annotations",
    "ad_add_genes_heatmap_default_rows_annotations",
    "ad_differential_expression_graph",
    "ad_gene_gene_graph",
    "ad_genes_heatmap_graph",
]


def ad_gene_gene_graph(
    adata: AnnData,
    *,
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
    The expression of ``x_gene`` against ``y_gene``, a point per each of the ``entries`` of the ``adata``, on log scale.
    Both axes use the same ``log_base`` (10 by default, or linear for ``None``), and show the fractions as percents if
    ``percent`` (by default). By default, both axes have the ``same_scale``, from a fraction of 0 to the
    ``maximum_fraction`` (by default, :py:obj:`~metacellsgraphspy.data_sources.MAXIMUM_GENE_FRACTION_FOR_GRAPHS`, or the
    data's range for ``None``). The ``figure_title`` (if any) is the title of the whole graph. This is the ``AnnData``
    counterpart of :py:func:`~metacellsgraphspy.scatter_graphs.gene_gene_graph`.
    """
    if entries is None:
        entries = DEFAULT
    graph = points_graph(figure_title=figure_title)
    graph.configuration.points_title = "metacell"
    graph.configuration.same_scale = True if isinstance(same_scale, DefaultValue) else same_scale
    if isinstance(maximum_fraction, DefaultValue):
        maximum_fraction = MAXIMUM_GENE_FRACTION_FOR_GRAPHS
    if maximum_fraction is not None:
        for scale in (graph.configuration.x_axis.scale, graph.configuration.y_axis.scale):
            scale.minimum = 0
            scale.maximum = maximum_fraction
    ad_fill_gene_expression(
        graph.x_axis_vector_fields(),
        adata,
        gene=x_gene,
        entries=entries,
        gene_fraction_regularization=gene_fraction_regularization,
        log_base=log_base,
        percent=percent,
    )
    ad_fill_gene_expression(
        graph.y_axis_vector_fields(),
        adata,
        gene=y_gene,
        entries=entries,
        gene_fraction_regularization=gene_fraction_regularization,
        log_base=log_base,
        percent=percent,
    )
    return graph


def ad_add_gene_gene_default_colors(graph: PointsGraph, adata: AnnData) -> None:
    """
    Add the default colors of the points (the metacells) of an :py:func:`ad_gene_gene_graph` of the ``adata``: the
    default type of each metacell (see
    :py:func:`~metacellsgraphspy.anndata_data_sources.ad_get_default_type`), if it is a type with colors. This is the
    ``AnnData`` counterpart of :py:func:`~metacellsgraphspy.scatter_graphs.add_gene_gene_default_colors`.
    """
    if _has_default_type_colors(adata):
        ad_fill_type(graph.points_colors_vector_fields(), adata)


# Whether the default type of the ``adata`` is a type with colors, so it can color the default graphs.
def _has_default_type_colors(adata: AnnData) -> bool:
    default_type = ad_get_default_type(adata)
    return default_type in ad_get_type_axes(adata) and f"{default_type}_colors" in adata.uns


def ad_add_gene_gene_default_sizes(graph: PointsGraph, adata: AnnData) -> None:
    """
    Add the default sizes of the points (the metacells) of an :py:func:`ad_gene_gene_graph` of the ``adata``: the number
    of cells of each metacell, if the ``obs`` has a ``grouped`` column, and otherwise the fixed size of metacells
    (:py:obj:`~metacellsgraphspy.data_sources.METACELL_POINT_SIZE_FOR_GRAPHS`). This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.scatter_graphs.add_gene_gene_default_sizes`.
    """
    if "grouped" in adata.obs:
        ad_fill_n_cells(graph.points_sizes_vector_fields(), adata)
    else:
        put_fixed_size_configuration(graph.points_sizes_vector_fields(), size=METACELL_POINT_SIZE_FOR_GRAPHS)


def ad_differential_expression_graph(
    adata: AnnData,
    *,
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
    The expression of the ``genes`` (by default, the markers) in two groups of the metacells of the ``adata``, a point
    per gene: its fraction in the ``x_entries`` against its fraction in the ``y_entries``, on log scale. The UMIs and
    the q values are estimated (see
    :py:func:`~metacellsgraphspy.anndata_data_sources.ad_get_differential_expression_report`). If none of the ``genes``
    has enough UMIs to be shown, this is an error rather than an empty graph. The ``figure_title`` (if any) is the title
    of the whole graph. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.scatter_graphs.differential_expression_graph`.
    """
    report = ad_get_differential_expression_report(
        adata,
        x_entries=x_entries,
        y_entries=y_entries,
        genes=genes,
        gene_fraction_regularization=gene_fraction_regularization,
        min_significant_gene_UMIs=min_significant_gene_UMIs,
    )
    if len(report) == 0:
        if isinstance(min_significant_gene_UMIs, DefaultValue):
            min_significant_gene_UMIs = function_default(
                daf_get_differential_expression_report, "min_significant_gene_UMIs"
            )
        raise ValueError(
            f"none of the genes has {min_significant_gene_UMIs} UMIs in the X and Y entries of the metacell"
        )

    graph = points_graph(figure_title=figure_title)
    gene_names = list(report["gene"])
    shown_titles = [
        function_default(differential_expression_graph, name) if isinstance(title, DefaultValue) else title
        for name, title in (("x_title", x_title), ("y_title", y_title))
    ]
    is_percent: bool = (
        function_default(differential_expression_graph, "percent") if isinstance(percent, DefaultValue) else percent
    )
    for title, entries in zip(shown_titles, (x_entries, y_entries)):
        ad_fill_pooled_UMIs(
            graph.points_entities(), adata, pooled_entries=entries, entries=gene_names, title=f"{title} UMIs"
        )
    for sinks, title, entries in zip(
        (graph.x_axis_vector_fields(), graph.y_axis_vector_fields()), shown_titles, (x_entries, y_entries)
    ):
        ad_fill_pooled_fraction(
            sinks,
            adata,
            pooled_entries=entries,
            entries=gene_names,
            gene_fraction_regularization=gene_fraction_regularization,
            percent=is_percent,
            log_base=log_base,
            title=f"{title} percent" if is_percent else f"{title} fraction",
        )
    put_differential_expression_values(
        graph, report, max_q_value=max_q_value, band_fold=band_fold, labels_count=labels_count
    )
    ad_fill_is_lateral(graph.points_entities(), adata)
    put_differential_expression_configuration(
        graph.configuration,
        x_title=x_title,
        y_title=y_title,
        gene_fraction_regularization=gene_fraction_regularization,
        log_base=log_base,
        percent=percent,
        same_scale=same_scale,
        maximum_fraction=maximum_fraction,
        band_fold=band_fold,
    )
    return graph


def ad_genes_heatmap_graph(
    adata: AnnData,
    *,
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
    :py:obj:`~metacellsgraphspy.data_sources.TOP_MARKERS_COUNT_FOR_GRAPHS` strongest markers, see
    :py:func:`~metacellsgraphspy.anndata_data_sources.ad_get_top_marker_gene_indices`) in each of the ``entries`` of the
    ``adata`` (by default, all the metacells), as the fold factor of the gene from its median across the entries.
    Unless the ``significant_fold`` is ``None``, the folds are pruned (see
    :py:func:`~metacellsgraphspy.anndata_data_sources.ad_get_genes_fold_matrix`), and the genes with no significant
    fold are hidden. The ``figure_title`` (if any) is the title of the whole graph. This is the ``AnnData`` counterpart
    of :py:func:`~metacellsgraphspy.heatmap_graphs.genes_heatmap_graph`.
    """
    if genes is None or isinstance(genes, DefaultValue):
        genes = ad_get_top_marker_gene_indices(adata, markers_count=TOP_MARKERS_COUNT_FOR_GRAPHS)
    if entries is None:
        entries = DEFAULT
    if isinstance(significant_fold, DefaultValue):
        significant_fold = SIGNIFICANT_FOLD_FROM_MEDIAN_FOR_GRAPHS
    graph = heatmap_graph(figure_title=figure_title)
    ad_fill_genes_fold_matrix(
        graph.entries_matrix_fields(),
        adata,
        genes=genes,
        entries=entries,
        max_fold=max_fold,
        significant_fold=significant_fold,
        minimal_fold=minimal_fold,
    )
    matrix = graph.data.entries.matrix
    assert matrix is not None
    if significant_fold is not None:
        # The pruning sets every fold of a gene with no significant fold to 0. This is the fold matrix of the fill.
        fold_matrix = ad_get_genes_fold_matrix(
            adata, genes=genes, entries=entries, significant_fold=significant_fold, minimal_fold=minimal_fold
        )
        is_significant_per_gene = _memoized(
            ad_genes_heatmap_graph, (fold_matrix,), (), lambda: np.any(fold_matrix != 0, axis=1)
        )
        if not is_significant_per_gene.any():
            raise ValueError(f"no gene has a fold of at least the significant_fold: {significant_fold}")
        put_vector_mask_data(graph.rows_entities(), is_significant_per_gene)
    n_genes, n_entries = matrix.shape
    put_genes_heatmap_configuration(
        graph.configuration,
        n_genes=n_genes,
        n_entries=n_entries,
        rows_axis_title=rows_axis_title,
        columns_axis_title=columns_axis_title,
    )
    return graph


def ad_add_genes_heatmap_default_rows_annotations(graph: HeatmapGraph, adata: AnnData) -> None:
    """
    Add the default annotations of the rows (the genes) of an :py:func:`ad_genes_heatmap_graph` of the ``adata``:
    whether each gene is lateral, if the ``var`` has a ``lateral_gene`` column. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.heatmap_graphs.add_genes_heatmap_default_rows_annotations`.
    """
    if "lateral_gene" in adata.var:
        ad_fill_is_lateral(graph.rows_annotations_colors_vector_fields(index=graph.add_rows_annotation()), adata)


def ad_add_genes_heatmap_default_columns_annotations(graph: HeatmapGraph, adata: AnnData) -> None:
    """
    Add the default annotations of the columns (the metacells) of an :py:func:`ad_genes_heatmap_graph` of the
    ``adata``: the default type of each metacell (see
    :py:func:`~metacellsgraphspy.anndata_data_sources.ad_get_default_type`), if it is a type with colors. This is the
    ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.heatmap_graphs.add_genes_heatmap_default_columns_annotations`.
    """
    if _has_default_type_colors(adata):
        ad_fill_type(graph.columns_annotations_colors_vector_fields(index=graph.add_columns_annotation()), adata)
