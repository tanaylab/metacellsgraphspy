"""
Data sources of a metacells ``AnnData`` (e.g., read from an ``h5ad`` file).

These are the ``AnnData`` counterparts of some of the ``Daf`` data sources. They are implemented in Python only. Each
``obs`` entry is a metacell, each ``var`` entry is a gene, and ``X`` holds the expression level of each gene in each
metacell. In a metacells ``AnnData`` this is typically a geometric mean of the fractions of the cells, rather than a
linear fraction. It is used as it is stored. The data they write into the ``somegraphspy`` graph is the same as their
``Daf`` counterparts write.

Each data source reads a fixed column of the Python metacells layout: ``x`` and ``y`` (the UMAP), ``total_umis`` and
``grouped`` (the number of cells) of the ``obs``, and ``lateral_gene``, ``excluded_gene`` and ``marker_gene`` of the
``var``. The ``AnnData`` alone is the data source: the type columns, their colors (``uns["X_colors"]``, as in
``scanpy``), their groups and the default type (``uns["default_type"]``) are in it (see :py:func:`ad_get_type_axes`). A
type colors file is read into it by :py:func:`ad_embed_type_colors`.

The ``entries`` are the names, the (1-based) indices, or a Boolean mask of the used metacells (or, for a property of
the genes, of the used genes), as in the ``Daf`` data sources. As there, a fill which isn't given its ``entries`` fills
the entries its ``sinks`` are already named after, or else all of them.

A get returns the same object for the same data and arguments, so a graph built again from unchanged data shares the
arrays of the previous one. The data is compared by identity: ``adata.X`` and each column of the ``obs`` and ``var``.
Assigning a new ``X`` or a new column is seen, but changing one in place isn't. The ``numpy`` arrays a get returns are
read-only, since every caller shares them.
"""

# A function per data source, as in the ``Daf`` data sources, and a memoized body for each get.
# pylint: disable=too-many-lines

import weakref
from collections import OrderedDict
from collections.abc import Hashable
from typing import Any
from typing import Callable
from typing import Mapping
from typing import Sequence
from typing import Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp  # type: ignore
from anndata import AnnData  # type: ignore
from somegraphspy import DEFAULT_HOVER_FORMAT
from somegraphspy import EMPTY_CATEGORY_COLOR
from somegraphspy import HoverFormat
from somegraphspy import LogBase
from somegraphspy import MatrixDataSinks
from somegraphspy import VectorDataSinks
from somegraphspy import get_matrix_names_data
from somegraphspy import get_vector_names_data
from somegraphspy import log_hover_format
from somegraphspy import put_matrix_data
from somegraphspy import put_matrix_names_data
from somegraphspy import put_vector_data
from somegraphspy import put_vector_names_data

from .data_sources import EXPRESSION_LEVEL_HOVER_FORMAT_FOR_GRAPHS
from .data_sources import EXPRESSION_LEVEL_PERCENT_HOVER_FORMAT_FOR_GRAPHS
from .data_sources import FOLD_HOVER_FORMAT_FOR_GRAPHS
from .data_sources import MINIMAL_FOLD_FROM_MEDIAN_FOR_GRAPHS
from .data_sources import SIGNIFICANT_FOLD_FROM_MEDIAN_FOR_GRAPHS
from .data_sources import Entries
from .data_sources import daf_fill_gene_expression
from .data_sources import daf_fill_genes_expression_matrix
from .data_sources import daf_fill_pooled_fraction
from .data_sources import function_default
from .data_sources import get_differential_expression_report_of_UMIs
from .data_sources import put_boolean_values
from .data_sources import put_category_configuration
from .data_sources import put_coordinates_configuration
from .data_sources import put_expression_level_configuration
from .data_sources import put_fold_configuration
from .data_sources import put_size_values
from .data_sources import put_umap_data
from .julia_import import DEFAULT
from .julia_import import DefaultValue

__all__ = [
    "ad_embed_type_colors",
    "ad_fill_gene_expression",
    "ad_fill_genes_expression_matrix",
    "ad_fill_genes_fold_matrix",
    "ad_fill_is_excluded",
    "ad_fill_is_lateral",
    "ad_fill_is_marker",
    "ad_fill_n_cells",
    "ad_fill_pooled_UMIs",
    "ad_fill_pooled_fraction",
    "ad_fill_total_UMIs",
    "ad_fill_type",
    "ad_fill_umap",
    "ad_get_default_type",
    "ad_get_differential_expression_report",
    "ad_get_gene_expression_vector",
    "ad_get_genes_expression_matrix",
    "ad_get_genes_fold_matrix",
    "ad_get_is_excluded_vector",
    "ad_get_is_in_categories_vector",
    "ad_get_is_lateral_vector",
    "ad_get_is_marker_vector",
    "ad_get_is_pertinent_marker_vector",
    "ad_get_marker_rank_vector",
    "ad_get_n_cells_vector",
    "ad_get_pooled_UMIs_vector",
    "ad_get_pooled_fraction_vector",
    "ad_get_top_marker_gene_indices",
    "ad_get_top_marker_gene_names",
    "ad_get_total_UMIs_vector",
    "ad_get_type_axes",
    "ad_get_type_colors",
    "ad_get_type_group_axes",
    "ad_get_type_vector",
    "ad_get_umap_vector",
]


def ad_fill_gene_expression(
    sinks: VectorDataSinks,
    adata: AnnData,
    *,
    gene: str,
    entries: Entries | DefaultValue = DEFAULT,
    gene_fraction_regularization: float | DefaultValue = DEFAULT,
    percent: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the ``gene`` expression level (see :py:func:`ad_get_gene_expression_vector`) per each of the
    ``entries`` of the ``adata``, shown on a log scale of the ``log_base`` (10 by default, or linear for ``None``), as
    percents if ``percent`` (by default), and name the entities after the ``entries``. The default ``title`` is
    ``<gene> percent`` (or ``<gene> fraction``). The default ``hover_format`` is
    :py:obj:`~metacellsgraphspy.data_sources.EXPRESSION_LEVEL_PERCENT_HOVER_FORMAT_FOR_GRAPHS` (or
    :py:obj:`~metacellsgraphspy.data_sources.EXPRESSION_LEVEL_HOVER_FORMAT_FOR_GRAPHS`). This is the ``AnnData``
    counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_fill_gene_expression`. If left out, the ``entries`` are
    the names the sinks hold, or else the whole axis.
    """
    is_percent: bool = (
        function_default(daf_fill_gene_expression, "percent") if isinstance(percent, DefaultValue) else percent
    )
    shown_log_base: LogBase | None = (
        function_default(daf_fill_gene_expression, "log_base") if isinstance(log_base, DefaultValue) else log_base
    )
    if isinstance(title, DefaultValue):
        title = f"{gene} percent" if is_percent else f"{gene} fraction"
    if isinstance(hover_format, DefaultValue):
        hover_format = (
            EXPRESSION_LEVEL_PERCENT_HOVER_FORMAT_FOR_GRAPHS if is_percent else EXPRESSION_LEVEL_HOVER_FORMAT_FOR_GRAPHS
        )
    entries = _sinks_entries(sinks, entries)
    put_vector_data(
        sinks,
        ad_get_gene_expression_vector(adata, gene=gene, entries=entries),
        title=title,
        hover_format=_log_hover_format(hover_format, log_base=shown_log_base, percent=is_percent),
    )
    put_expression_level_configuration(
        sinks,
        gene_fraction_regularization=gene_fraction_regularization,
        percent=is_percent,
        title=title,
        show_legend=show_legend,
        log_base=shown_log_base,
    )
    put_vector_names_data(sinks, _entry_names(adata.obs_names, entries))


def ad_get_gene_expression_vector(
    adata: AnnData, *, gene: str, entries: Entries | DefaultValue = DEFAULT
) -> np.ndarray:
    """
    Get the vector of the ``gene`` expression level per each of the ``entries`` of the ``adata``, from ``X`` as it is
    stored. In a metacells ``AnnData`` this is typically a geometric mean of the fractions of the cells, rather than a
    linear fraction. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.data_sources.daf_get_gene_expression_vector`. If left out, the ``entries`` are the
    whole axis.
    """

    def compute() -> np.ndarray:
        column = _adata_x(adata)[:, adata.var_names.get_loc(gene)]
        if sp.issparse(column):
            column = column.toarray()
        return np.asarray(column).ravel()[_entry_indices(adata.obs_names, entries)]

    return _memoized(
        ad_get_gene_expression_vector,
        (adata.X, adata.var_names, adata.obs_names),
        (gene, _entries_key(entries)),
        compute,
    )


def ad_fill_genes_expression_matrix(
    sinks: MatrixDataSinks,
    adata: AnnData,
    *,
    genes: Entries | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    gene_fraction_regularization: float | DefaultValue = DEFAULT,
    percent: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the expression level of each of the ``genes`` (the rows) in each of the ``entries`` (the
    columns) of the ``adata``, shown as an expression level (as percents if ``percent``, by default), and name the rows
    and the columns. The default ``title`` is ``percent`` (or ``fraction``). The default ``hover_format`` is
    :py:obj:`~metacellsgraphspy.data_sources.EXPRESSION_LEVEL_PERCENT_HOVER_FORMAT_FOR_GRAPHS` (or
    :py:obj:`~metacellsgraphspy.data_sources.EXPRESSION_LEVEL_HOVER_FORMAT_FOR_GRAPHS`). This is the ``AnnData``
    counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_fill_genes_expression_matrix`. If left out, the
    ``genes`` are the row names the sinks hold, or else all the genes, and the ``entries`` are the names the sinks hold,
    or else the whole axis.
    """
    is_percent: bool = (
        function_default(daf_fill_genes_expression_matrix, "percent") if isinstance(percent, DefaultValue) else percent
    )
    shown_log_base: LogBase | None = (
        function_default(daf_fill_genes_expression_matrix, "log_base")
        if isinstance(log_base, DefaultValue)
        else log_base
    )
    if isinstance(title, DefaultValue):
        title = "percent" if is_percent else "fraction"
    if isinstance(hover_format, DefaultValue):
        hover_format = (
            EXPRESSION_LEVEL_PERCENT_HOVER_FORMAT_FOR_GRAPHS if is_percent else EXPRESSION_LEVEL_HOVER_FORMAT_FOR_GRAPHS
        )
    genes, entries = _sinks_matrix_entries(sinks, genes, entries)
    put_matrix_data(
        sinks,
        ad_get_genes_expression_matrix(adata, genes=genes, entries=entries),
        title=title,
        hover_format=_log_hover_format(hover_format, log_base=shown_log_base, percent=is_percent),
    )
    put_expression_level_configuration(
        sinks,
        gene_fraction_regularization=gene_fraction_regularization,
        percent=is_percent,
        title=title,
        show_legend=show_legend,
        log_base=shown_log_base,
    )
    put_matrix_names_data(
        sinks,
        name_per_row=_entry_names(adata.var_names, genes),
        name_per_column=_entry_names(adata.obs_names, entries),
    )


def ad_get_genes_expression_matrix(
    adata: AnnData,
    *,
    genes: Entries | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the expression level of each of the ``genes`` (the rows) in each of the ``entries`` (the columns) of the
    ``adata``, from ``X`` as it is stored. In a metacells ``AnnData`` this is typically a geometric mean of the
    fractions of the cells, rather than a linear fraction. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.data_sources.daf_get_genes_expression_matrix`. If left out, the ``genes`` are all the
    genes, and the ``entries`` are the whole axis.
    """

    def compute() -> np.ndarray:
        matrix = _adata_x(adata)[_entry_indices(adata.obs_names, entries), :][:, _entry_indices(adata.var_names, genes)]
        if sp.issparse(matrix):
            matrix = matrix.toarray()
        return np.asarray(matrix, dtype="float32").T

    return _memoized(
        ad_get_genes_expression_matrix,
        (adata.X, adata.obs_names, adata.var_names),
        (_entries_key(genes), _entries_key(entries)),
        compute,
    )


def ad_fill_genes_fold_matrix(
    sinks: MatrixDataSinks,
    adata: AnnData,
    *,
    genes: Entries | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    max_fold: float | DefaultValue = DEFAULT,
    significant_fold: float | None | DefaultValue = DEFAULT,
    minimal_fold: float | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the fold of the expression of each of the ``genes`` (the rows) from its median, in each of
    the ``entries`` (the columns) of the ``adata``, pruned by the ``significant_fold`` and the ``minimal_fold`` (see
    :py:func:`ad_get_genes_fold_matrix`), shown as a fold, and name the rows and the columns. As there, the values are
    the ratios the folds stand for (2 to the power of the fold), and the hovers add each fold. The default ``title`` is
    ``fold from median``. The default ``hover_format`` is
    :py:obj:`~metacellsgraphspy.data_sources.FOLD_HOVER_FORMAT_FOR_GRAPHS`. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.data_sources.daf_fill_genes_fold_matrix`. If left out, the ``genes`` are the row names
    the sinks hold, or else all the genes, and the ``entries`` are the names the sinks hold, or else the whole axis.
    """
    if isinstance(title, DefaultValue):
        title = "fold from median"
    if isinstance(hover_format, DefaultValue):
        hover_format = FOLD_HOVER_FORMAT_FOR_GRAPHS
    genes, entries = _sinks_matrix_entries(sinks, genes, entries)
    fold_matrix = ad_get_genes_fold_matrix(
        adata, genes=genes, entries=entries, significant_fold=significant_fold, minimal_fold=minimal_fold
    )
    put_matrix_data(
        sinks,
        _memoized(np.exp2, (fold_matrix,), (), lambda: np.exp2(fold_matrix)),
        title=title,
        hover_format=_log_hover_format(hover_format, log_base=LogBase.Log2Base, percent=False),
    )
    put_fold_configuration(sinks, max_fold=max_fold, title=title, show_legend=show_legend)
    put_matrix_names_data(
        sinks,
        name_per_row=_entry_names(adata.var_names, genes),
        name_per_column=_entry_names(adata.obs_names, entries),
    )


def ad_get_genes_fold_matrix(
    adata: AnnData,
    *,
    genes: Entries | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    significant_fold: float | None | DefaultValue = DEFAULT,
    minimal_fold: float | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the fold of the expression of each of the ``genes`` (the rows) from its median across the ``entries`` (the
    columns) of the ``adata``. This is the log base 2 of the expression level (see
    :py:func:`ad_get_genes_expression_matrix`), regularized as ``Metacells`` does
    (``GENE_FRACTION_REGULARIZATION_FOR_METACELLS``), minus its median. Unless the ``significant_fold`` is ``None``, the
    folds are pruned gene by gene, as there. A ``minimal_fold`` above the ``significant_fold`` is an error. This is the
    ``AnnData`` counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_get_genes_fold_matrix`. If left out, the
    ``genes`` are all the genes, and the ``entries`` are the whole axis.
    """
    if isinstance(significant_fold, DefaultValue):
        significant_fold = SIGNIFICANT_FOLD_FROM_MEDIAN_FOR_GRAPHS
    if isinstance(minimal_fold, DefaultValue):
        minimal_fold = MINIMAL_FOLD_FROM_MEDIAN_FOR_GRAPHS
    if significant_fold is not None:
        if minimal_fold <= 0:
            raise ValueError(f"minimal_fold: {minimal_fold} is not positive")
        if minimal_fold > significant_fold:
            raise ValueError(f"minimal_fold: {minimal_fold} is above the significant_fold: {significant_fold}")
    expression_matrix = ad_get_genes_expression_matrix(adata, genes=genes, entries=entries)

    def compute() -> np.ndarray:
        log_matrix = np.log2(expression_matrix + _GENE_FRACTION_REGULARIZATION_FOR_METACELLS)
        fold_matrix = log_matrix - np.median(log_matrix, axis=1, keepdims=True)
        if significant_fold is None:
            return fold_matrix
        return _significant_per_row(fold_matrix, high=significant_fold, low=minimal_fold)

    return _memoized(ad_get_genes_fold_matrix, (expression_matrix,), (significant_fold, minimal_fold), compute)


# The regularization of the gene fractions before their log, as ``Metacells`` has it
# (``GENE_FRACTION_REGULARIZATION_FOR_METACELLS``, a ``Float32``, in ``Metacells.jl``'s ``defaults.jl``).
_GENE_FRACTION_REGULARIZATION_FOR_METACELLS = np.float32(1e-5)


# Prune each row of the ``fold_matrix`` as ``DataAxesFormats``' ``Significant`` prunes each column. A row with no
# absolute fold of at least the ``high`` is all 0. In any other row, the folds whose absolute value is below the ``low``
# are 0. The folds are compared as ``Float64``, as there.
def _significant_per_row(fold_matrix: np.ndarray, *, high: float, low: float) -> np.ndarray:
    abs_fold_matrix = np.abs(np.asarray(fold_matrix, dtype="float64"))
    is_significant_per_row = np.any(abs_fold_matrix >= high, axis=1)
    is_kept_matrix = is_significant_per_row[:, np.newaxis] & (abs_fold_matrix >= low)
    return np.where(is_kept_matrix, fold_matrix, 0).astype("float32")


def ad_get_differential_expression_report(
    adata: AnnData,
    *,
    x_entries: Entries,
    y_entries: Entries,
    genes: Entries | DefaultValue = DEFAULT,
    gene_fraction_regularization: float | DefaultValue = DEFAULT,
    min_significant_gene_UMIs: int | DefaultValue = DEFAULT,  # pylint: disable=invalid-name
) -> pd.DataFrame:
    """
    Compare the expression of the ``genes`` (by default, the markers, the ``marker_gene`` of the ``var``) between two
    groups of the metacells of the ``adata``: the ``x_entries`` and the ``y_entries``. Neither group may be empty, and
    they may not share a metacell.

    An ``AnnData`` has no UMIs per gene, so they are estimated. The UMIs of a gene in a metacell are its ``X`` times the
    metacell's ``total_umis`` (of the ``obs``). The UMIs of a gene in a group are the sum of these estimates over the
    group's metacells, and the total UMIs of a group are the sum of their ``total_umis``. In a metacells ``AnnData``,
    ``X`` is typically a geometric mean, which is never above the linear fraction of the gene. So the estimated UMIs
    are approximate, and so are the q values computed from them.

    Otherwise, the report is computed by
    :py:func:`~metacellsgraphspy.data_sources.get_differential_expression_report_of_UMIs`, the same way as for a
    ``Daf``. The lateral genes are the ``lateral_gene`` of the ``var``. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.data_sources.daf_get_differential_expression_report`. If left out, the ``genes`` are
    the marker genes.
    """
    if isinstance(genes, DefaultValue):
        genes = ad_get_is_marker_vector(adata)

    def compute() -> pd.DataFrame:
        x_indices = _entry_indices(adata.obs_names, x_entries)
        y_indices = _entry_indices(adata.obs_names, y_entries)
        for group, indices in (("X", x_indices), ("Y", y_indices)):
            if len(indices) == 0:
                raise ValueError(f"the {group} entries of the metacell are empty")
        shared_indices = np.intersect1d(x_indices, y_indices)
        if len(shared_indices) > 0:
            raise ValueError(f"the X and Y entries share the metacell: {', '.join(adata.obs_names[shared_indices])}")

        total_umis = np.asarray(adata.obs["total_umis"], dtype="float64")
        return get_differential_expression_report_of_UMIs(
            gene_names=np.asarray(adata.var_names, dtype=str),
            x_UMIs_per_gene=_group_UMIs_per_gene(adata, total_umis, x_indices),
            y_UMIs_per_gene=_group_UMIs_per_gene(adata, total_umis, y_indices),
            x_total_UMIs=float(total_umis[x_indices].sum()),
            y_total_UMIs=float(total_umis[y_indices].sum()),
            is_lateral_per_gene=_var_flag_vector(adata, column="lateral_gene", entries=None),
            is_marker_per_gene=_var_flag_vector(adata, column="marker_gene", entries=None),
            genes=genes,
            gene_fraction_regularization=gene_fraction_regularization,
            min_significant_gene_UMIs=min_significant_gene_UMIs,
        )

    return _memoized(
        ad_get_differential_expression_report,
        (
            adata.X,
            adata.obs_names,
            adata.var_names,
            adata.obs["total_umis"].values,
            adata.var["lateral_gene"].values,
            adata.var["marker_gene"].values,
        ),
        (
            _entries_key(x_entries),
            _entries_key(y_entries),
            _entries_key(genes),
            gene_fraction_regularization,
            min_significant_gene_UMIs,
        ),
        compute,
    )


def ad_get_marker_rank_vector(adata: AnnData, *, entries: Entries | DefaultValue = DEFAULT) -> np.ndarray:
    """
    Get the rank of each of the gene ``entries`` of the ``adata`` as a marker (the ``marker_rank`` of the ``var``),
    where 1 is the strongest marker. A gene which is not a marker has the maximal ``uint32`` rank.

    Most metacells ``AnnData`` don't have this column. If it is missing, this computes it the way ``Metacells`` does:
    the markers (the ``marker_gene`` of the ``var``) are ranked by the absolute fold of their expression from its median
    (see :py:func:`ad_get_genes_fold_matrix`), not pruned, using ``Metacells``' ``rank_variables``. Like any get, this
    writes nothing into the ``adata``; the computed ranks are shared by the calls on the same data. If left out, the
    ``entries`` are the whole axis.
    """
    if "marker_rank" in adata.var:
        marker_rank_per_gene = adata.var["marker_rank"].values
    else:

        def compute_all() -> np.ndarray:
            is_marker_per_gene = _var_flag_vector(adata, column="marker_gene", entries=None)
            abs_fold_per_marker_per_metacell = np.asfortranarray(
                np.abs(ad_get_genes_fold_matrix(adata, genes=is_marker_per_gene, significant_fold=None)),
                dtype="float32",
            )
            computed_rank_per_gene = np.full(adata.n_vars, np.iinfo(np.uint32).max, dtype="uint32")
            computed_rank_per_gene[is_marker_per_gene] = _rank_variables(abs_fold_per_marker_per_metacell)
            return computed_rank_per_gene

        marker_rank_per_gene = _memoized(
            ad_get_marker_rank_vector,
            (_adata_x(adata), adata.var["marker_gene"].values),
            ("computed",),
            compute_all,
        )
    return _memoized(
        ad_get_marker_rank_vector,
        (marker_rank_per_gene, adata.var_names),
        (_entries_key(entries),),
        lambda: np.asarray(marker_rank_per_gene, dtype="uint32")[_entry_indices(adata.var_names, entries)],
    )


# The rank of each variable (row) of the ``score_per_variable_per_observation``, most significant first, as
# ``Metacells``' ``rank_variables`` gives it. Each observation (column) ranks the variables by their score, highest
# first (ties keep their order). Each variable's priority is its minimal rank, then its mean score where it has that
# rank (higher first). The scores at the minimal rank are summed as ``Float64``, in the order of the observations, as
# there.
def _rank_variables(score_per_variable_per_observation: np.ndarray) -> np.ndarray:
    n_variables, n_observations = score_per_variable_per_observation.shape
    rank_per_variable_per_observation = np.empty((n_variables, n_observations), dtype="int64")
    ranks = np.arange(1, n_variables + 1)
    for observation_index in range(n_observations):
        order = np.argsort(-score_per_variable_per_observation[:, observation_index], kind="stable")
        rank_per_variable_per_observation[order, observation_index] = ranks

    min_rank_per_variable = rank_per_variable_per_observation.min(axis=1)
    sum_scores_at_min_rank_per_variable = np.zeros(n_variables, dtype="float64")
    n_observations_at_min_rank_per_variable = np.zeros(n_variables, dtype="int64")
    for observation_index in range(n_observations):
        is_at_min_rank_per_variable = rank_per_variable_per_observation[:, observation_index] == min_rank_per_variable
        sum_scores_at_min_rank_per_variable += np.where(
            is_at_min_rank_per_variable,
            score_per_variable_per_observation[:, observation_index].astype("float64"),
            0.0,
        )
        n_observations_at_min_rank_per_variable += is_at_min_rank_per_variable

    mean_score_at_min_rank_per_variable = sum_scores_at_min_rank_per_variable / n_observations_at_min_rank_per_variable
    order = np.lexsort((-mean_score_at_min_rank_per_variable, min_rank_per_variable))
    rank_per_variable = np.empty(n_variables, dtype="int64")
    rank_per_variable[order] = ranks
    return rank_per_variable


def ad_get_top_marker_gene_indices(adata: AnnData, *, markers_count: int) -> np.ndarray:
    """
    Get the (1-based) indices of the ``markers_count`` strongest marker genes of the ``adata`` (see
    :py:func:`ad_get_marker_rank_vector`), to pass as the ``genes`` of another data source. This is the ``AnnData``
    counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_get_top_marker_gene_indices`.
    """
    assert markers_count > 0
    marker_rank_per_gene = ad_get_marker_rank_vector(adata)
    return _memoized(
        ad_get_top_marker_gene_indices,
        (marker_rank_per_gene,),
        (markers_count,),
        lambda: np.flatnonzero(marker_rank_per_gene <= markers_count) + 1,
    )


def ad_get_top_marker_gene_names(adata: AnnData, *, markers_count: int) -> np.ndarray:
    """
    Get the names of the ``markers_count`` strongest marker genes of the ``adata``, to pass as the ``genes`` of another
    data source, the genes of :py:func:`ad_get_top_marker_gene_indices` in the same order. This is the ``AnnData``
    counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_get_top_marker_gene_names`.
    """
    gene_indices = ad_get_top_marker_gene_indices(adata, markers_count=markers_count)
    return _memoized(
        ad_get_top_marker_gene_names,
        (gene_indices, adata.var_names),
        (),
        lambda: np.asarray(adata.var_names[gene_indices - 1], dtype=str),
    )


def ad_fill_type(
    sinks: VectorDataSinks,
    adata: AnnData,
    *,
    type_property: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    empty_color: str | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the ``type_property`` (by default, :py:func:`ad_get_default_type`) of each of the
    ``entries`` of the ``adata``, colored by its colors in the ``uns`` (see :py:func:`ad_get_type_colors`), and name the
    entities after the ``entries``. The default ``title`` is the ``type_property``. This is the ``AnnData`` counterpart
    of :py:func:`~metacellsgraphspy.data_sources.daf_fill_type`. If left out, the ``entries`` are the names the sinks
    hold, or else the whole axis.
    """
    if isinstance(type_property, DefaultValue):
        type_property = ad_get_default_type(adata)
    if isinstance(title, DefaultValue):
        title = type_property
    entries = _sinks_entries(sinks, entries)
    put_vector_data(sinks, ad_get_type_vector(adata, type_property=type_property, entries=entries), title=title)
    put_category_configuration(
        sinks,
        ad_get_type_colors(adata, type_property=type_property, empty_color=empty_color),
        title=title,
        show_legend=show_legend,
    )
    put_vector_names_data(sinks, _entry_names(adata.obs_names, entries))


def ad_get_type_vector(
    adata: AnnData, *, type_property: str | DefaultValue = DEFAULT, entries: Entries | DefaultValue = DEFAULT
) -> np.ndarray:
    """
    Get the ``type_property`` (by default, :py:func:`ad_get_default_type`) of the ``obs`` of each of the ``entries`` of
    the ``adata``. A missing type is returned as the empty string. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.data_sources.daf_get_type_vector`. If left out, the ``entries`` are the whole axis.
    """
    if isinstance(type_property, DefaultValue):
        type_property = ad_get_default_type(adata)
    column = type_property

    def compute() -> np.ndarray:
        types = adata.obs[column].iloc[_entry_indices(adata.obs_names, entries)]
        return np.array(["" if pd.isna(type_name) else str(type_name) for type_name in types], dtype=str)

    return _memoized(
        ad_get_type_vector,
        (adata.obs[column].values, adata.obs_names),
        (column, _entries_key(entries)),
        compute,
    )


def ad_get_type_colors(
    adata: AnnData,
    *,
    type_property: str | DefaultValue = DEFAULT,
    empty_color: str | None | DefaultValue = DEFAULT,
) -> Mapping[str, str]:
    """
    Get the palette mapping each type of the ``type_property`` (by default, :py:func:`ad_get_default_type`) of the
    ``obs`` of the ``adata`` to its color, with an additional ``empty_color`` (by default,
    :py:obj:`~somegraphspy.EMPTY_CATEGORY_COLOR`) for entries with no type (the empty string), unless it is ``None``.
    The colors of a column ``X`` are the ``uns["X_colors"]``, aligned with the categories of the column, as in
    ``scanpy``. A column which isn't categorical, has no colors, or has a different number of colors than categories is
    an error (see :py:func:`ad_embed_type_colors`). This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.data_sources.daf_get_type_colors`.
    """
    if isinstance(type_property, DefaultValue):
        type_property = ad_get_default_type(adata)
    categories = _categories(adata, type_property)
    colors_key = f"{type_property}_colors"
    if colors_key not in adata.uns:
        raise ValueError(f"the uns has no colors: {colors_key} for the obs column: {type_property}")
    colors = [str(color) for color in adata.uns[colors_key]]
    if len(colors) != len(categories):
        raise ValueError(
            f"the uns: {colors_key} has: {len(colors)} colors "
            f"for the: {len(categories)} categories of the obs column: {type_property}"
        )
    color_per_type = dict(zip(categories, colors))
    if isinstance(empty_color, DefaultValue):
        empty_color = EMPTY_CATEGORY_COLOR
    if empty_color is not None:
        color_per_type[""] = empty_color
    return color_per_type


def ad_get_default_type(adata: AnnData) -> str:
    """
    Get the default type of the ``adata``: the ``obs`` column named by its ``uns["default_type"]``, or else ``"type"``.
    It is the default ``type_property`` of the type data sources. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.data_sources.daf_get_default_type`.
    """
    default_type = adata.uns.get("default_type", "type")
    if not isinstance(default_type, str):
        raise ValueError(f"the uns: default_type is not a string: {default_type!r}")
    return str(default_type)


def ad_get_type_axes(adata: AnnData) -> list[str]:
    """
    Get the names of the type columns of the ``obs`` of the ``adata``, sorted by name. The default type (see
    :py:func:`ad_get_default_type`) is a type. Any other column ``X`` is a type if the ``uns`` has its colors
    ``X_colors``, unless its ``X_is_type_group`` is true. A ``Bool`` ``X_is_type`` in the ``uns`` overrides both. This
    is the ``AnnData`` counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_get_type_axes`.

    The keys ``X_colors``, ``X_is_type``, ``X_is_type_group``, the group maps ``X_Y`` (see
    :py:func:`ad_get_type_group_axes`) and ``default_type`` share the ``uns``. If two of them produce the same key for
    the present columns, this is an error naming both. For example, the colors ``cell_type_colors`` of a column
    ``cell_type`` are also the group map of a group ``type_colors`` of a column ``cell``.
    """
    _check_type_keys(adata)
    default_type = ad_get_default_type(adata)
    return sorted(
        column
        for column in map(str, adata.obs.columns)
        if _uns_flag(
            adata,
            f"{column}_is_type",
            column == default_type
            or (f"{column}_colors" in adata.uns and not _uns_flag(adata, f"{column}_is_type_group", False)),
        )
    )


def ad_get_type_group_axes(adata: AnnData, *, type_axis: str) -> list[str]:
    """
    Get the names of the columns of the ``obs`` of the ``adata`` which group the types of the ``type_axis`` column,
    sorted by name. A column ``Y`` groups the types of ``X`` if the ``uns`` has a true ``Y_is_type_group``, and the
    group of each type of ``X``, ``uns["X_Y"]``, aligned with the categories of ``X``. The colors of the groups are
    ``uns["Y_colors"]``. Each metacell's ``Y`` must be the group of its type, and a group map of a different length than
    the categories of ``X`` is an error. The keys of the ``uns`` are checked as in :py:func:`ad_get_type_axes`. This is
    the ``AnnData`` counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_get_type_group_axes`.
    """
    _check_type_keys(adata)
    group_axes = sorted(
        column
        for column in map(str, adata.obs.columns)
        if column != type_axis
        and _uns_flag(adata, f"{column}_is_type_group", False)
        and f"{type_axis}_{column}" in adata.uns
    )
    if len(group_axes) > 0:
        categories = _categories(adata, type_axis)
        type_per_metacell = adata.obs[type_axis]
        for group_axis in group_axes:
            group_per_type = [str(group) for group in adata.uns[f"{type_axis}_{group_axis}"]]
            if len(group_per_type) != len(categories):
                raise ValueError(
                    f"the uns: {type_axis}_{group_axis} has: {len(group_per_type)} groups "
                    f"for the: {len(categories)} categories of the obs column: {type_axis}"
                )
            group_of_type = dict(zip(categories, group_per_type))
            for metacell, type_name, group in zip(adata.obs_names, type_per_metacell, adata.obs[group_axis]):
                if not pd.isna(type_name) and (pd.isna(group) or str(group) != group_of_type[str(type_name)]):
                    raise ValueError(
                        f"the {group_axis}: {group} of the metacell: {metacell} "
                        f"is not the {group_axis}: {group_of_type[str(type_name)]} of its {type_axis}: {type_name}"
                    )
    return group_axes


def ad_embed_type_colors(adata: AnnData, csv_path: str, type_property: str = "type") -> None:
    """
    Read the colors of the types of the ``type_property`` column of the ``obs`` of the ``adata`` from a CSV file into
    ``uns["<type_property>_colors"]`` (see :py:func:`ad_get_type_colors`). The file has a header line. Its first column
    is the type and its second column is the color. The names of the columns don't matter. This makes the column
    categorical, with the types in the order of the file. A type of the column which the file lacks, or a type the file
    repeats, is an error. This changes only the ``adata`` in memory, so the files on disk stay as they are.
    """
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    types = [str(type_name) for type_name in frame.iloc[:, 0]]
    repeated_types = sorted({type_name for type_name in types if types.count(type_name) > 1})
    if len(repeated_types) > 0:
        raise ValueError(f"the type colors file: {csv_path} repeats the types: {', '.join(repeated_types)}")
    type_per_metacell = [
        None if pd.isna(type_name) or str(type_name) == "" else str(type_name) for type_name in adata.obs[type_property]
    ]
    known_types = set(types)
    missing_types = sorted({type_name for type_name in type_per_metacell if type_name is not None} - known_types)
    if len(missing_types) > 0:
        raise ValueError(
            f"the type colors file: {csv_path} lacks the {type_property}: {', '.join(missing_types)} of the AnnData"
        )
    adata.obs[type_property] = pd.Categorical(type_per_metacell, categories=types)
    adata.uns[f"{type_property}_colors"] = [str(color) for color in frame.iloc[:, 1]]


def ad_get_is_in_categories_vector(
    adata: AnnData,
    *,
    property: str,  # pylint: disable=redefined-builtin
    categories: Sequence[str],
) -> np.ndarray:
    """
    Get whether the category ``property`` of the ``obs`` of each metacell of the ``adata`` (e.g., its type) is one of
    the ``categories``, as a mask to pass as the ``entries`` of another data source. A missing value is the empty
    string. Each of the ``categories`` must occur in the column. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.data_sources.daf_get_is_in_categories_vector`.
    """

    def compute() -> np.ndarray:
        category_per_metacell = np.array(
            ["" if pd.isna(value) else str(value) for value in adata.obs[property]], dtype=str
        )
        known_categories = set(category_per_metacell)
        for category in categories:
            if category not in known_categories:
                raise KeyError(f"unknown {property}: {category}")
        return np.isin(category_per_metacell, list(categories))

    return _memoized(
        ad_get_is_in_categories_vector, (adata.obs[property].values,), (property, tuple(categories)), compute
    )


def ad_fill_umap(
    sinks: VectorDataSinks,
    adata: AnnData,
    *,
    coordinate: str,
    entries: Entries | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the UMAP ``coordinate`` (``x`` or ``y``) of each of the ``entries`` of the ``adata``, and
    name the entities after the ``entries``. The default ``title`` is ``umap_x`` (or ``umap_y``). This is the
    ``AnnData`` counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_fill_umap`. If left out, the ``entries``
    are the names the sinks hold, or else the whole axis.
    """
    if isinstance(title, DefaultValue):
        title = f"umap_{coordinate}"
    entries = _sinks_entries(sinks, entries)
    put_umap_data(sinks, ad_get_umap_vector(adata, coordinate=coordinate, entries=entries), title=title)
    put_coordinates_configuration(sinks, title=title)
    put_vector_names_data(sinks, _entry_names(adata.obs_names, entries))


def ad_get_umap_vector(adata: AnnData, *, coordinate: str, entries: Entries | DefaultValue = DEFAULT) -> np.ndarray:
    """
    Get the UMAP ``coordinate`` (the ``x`` or ``y`` of the ``obs``) of each of the ``entries`` of the ``adata``. This is
    the ``AnnData`` counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_get_umap_vector`. If left out, the
    ``entries`` are the whole axis.
    """
    return _memoized(
        ad_get_umap_vector,
        (adata.obs[coordinate].values, adata.obs_names),
        (coordinate, _entries_key(entries)),
        lambda: np.asarray(adata.obs[coordinate], dtype="float32")[_entry_indices(adata.obs_names, entries)],
    )


def ad_fill_total_UMIs(  # pylint: disable=invalid-name
    sinks: VectorDataSinks,
    adata: AnnData,
    *,
    entries: Entries | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the total UMIs of each of the ``entries`` of the ``adata``, shown as a size, and name the
    entities after the ``entries``. The default ``title`` is ``total_UMIs``. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.data_sources.daf_fill_total_UMIs`. If left out, the ``entries`` are the names the sinks
    hold, or else the whole axis.
    """
    if isinstance(title, DefaultValue):
        title = "total_UMIs"
    entries = _sinks_entries(sinks, entries)
    put_size_values(
        sinks,
        ad_get_total_UMIs_vector(adata, entries=entries),
        _entry_names(adata.obs_names, entries),
        title=title,
        show_legend=show_legend,
        log_base=log_base,
        hover_format=hover_format,
    )


def ad_get_total_UMIs_vector(  # pylint: disable=invalid-name
    adata: AnnData, *, entries: Entries | DefaultValue = DEFAULT
) -> np.ndarray:
    """
    Get the total UMIs (the ``total_umis`` of the ``obs``) of each of the ``entries`` of the ``adata``. This is the
    ``AnnData`` counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_get_total_UMIs_vector`. If left out, the
    ``entries`` are the whole axis.
    """
    return _memoized(
        ad_get_total_UMIs_vector,
        (adata.obs["total_umis"].values, adata.obs_names),
        (_entries_key(entries),),
        lambda: np.asarray(adata.obs["total_umis"])[_entry_indices(adata.obs_names, entries)],
    )


def ad_fill_n_cells(
    sinks: VectorDataSinks,
    adata: AnnData,
    *,
    entries: Entries | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the number of cells of each of the ``entries`` of the ``adata``, shown as a size, and name
    the entities after the ``entries``. The default ``title`` is ``n_cells``. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.data_sources.daf_fill_n_cells`. If left out, the ``entries`` are the names the sinks
    hold, or else the whole axis.
    """
    if isinstance(title, DefaultValue):
        title = "n_cells"
    entries = _sinks_entries(sinks, entries)
    put_size_values(
        sinks,
        ad_get_n_cells_vector(adata, entries=entries),
        _entry_names(adata.obs_names, entries),
        title=title,
        show_legend=show_legend,
        log_base=log_base,
        hover_format=hover_format,
    )


def ad_get_n_cells_vector(adata: AnnData, *, entries: Entries | DefaultValue = DEFAULT) -> np.ndarray:
    """
    Get the number of cells (the ``grouped`` of the ``obs``) of each of the ``entries`` of the ``adata``. This is the
    ``AnnData`` counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_get_n_cells_vector`. If left out, the
    ``entries`` are the whole axis.
    """
    return _memoized(
        ad_get_n_cells_vector,
        (adata.obs["grouped"].values, adata.obs_names),
        (_entries_key(entries),),
        lambda: np.asarray(adata.obs["grouped"])[_entry_indices(adata.obs_names, entries)],
    )


def ad_fill_pooled_UMIs(  # pylint: disable=invalid-name
    sinks: VectorDataSinks,
    adata: AnnData,
    *,
    pooled_entries: Entries | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the estimated UMIs of each of the gene ``entries`` of the ``adata``, pooled over the
    ``pooled_entries`` of its metacells (by default, all of them), shown as a size, and name the entities after the
    ``entries``. The default ``title`` is ``pooled UMIs``. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.data_sources.daf_fill_pooled_UMIs`. If left out, the ``entries`` are the names the
    sinks hold, or else the whole axis, and the ``pooled_entries`` are the whole pooled axis.
    """
    if isinstance(title, DefaultValue):
        title = "pooled UMIs"
    entries = _sinks_entries(sinks, entries)
    put_size_values(
        sinks,
        ad_get_pooled_UMIs_vector(adata, pooled_entries=pooled_entries, entries=entries),
        _entry_names(adata.var_names, entries),
        title=title,
        show_legend=show_legend,
        log_base=log_base,
        hover_format=hover_format,
    )


def ad_get_pooled_UMIs_vector(  # pylint: disable=invalid-name
    adata: AnnData,
    *,
    pooled_entries: Entries | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the estimated UMIs of each of the gene ``entries`` of the ``adata``, pooled over the ``pooled_entries`` of its
    metacells (by default, all of them). The UMIs of a gene in a metacell are estimated as its ``X`` times the
    metacell's ``total_umis`` (of the ``obs``), as in :py:func:`ad_get_differential_expression_report`. This is the
    ``AnnData`` counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_get_pooled_UMIs_vector`. If left out, the
    ``entries`` are the whole axis, and the ``pooled_entries`` are the whole pooled axis.
    """

    def compute() -> np.ndarray:
        total_umis = np.asarray(adata.obs["total_umis"], dtype="float64")
        pooled_indices = _entry_indices(adata.obs_names, pooled_entries)
        return _group_UMIs_per_gene(adata, total_umis, pooled_indices)[_entry_indices(adata.var_names, entries)]

    return _memoized(
        ad_get_pooled_UMIs_vector,
        (adata.X, adata.obs["total_umis"].values, adata.obs_names, adata.var_names),
        (_entries_key(pooled_entries), _entries_key(entries)),
        compute,
    )


def ad_fill_pooled_fraction(
    sinks: VectorDataSinks,
    adata: AnnData,
    *,
    pooled_entries: Entries | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    gene_fraction_regularization: float | DefaultValue = DEFAULT,
    percent: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the estimated expression level of each of the gene ``entries`` of the ``adata``, pooled over
    the ``pooled_entries`` of its metacells (see :py:func:`ad_get_pooled_fraction_vector`), shown on a log scale of the
    ``log_base`` (10 by default, or linear for ``None``), as percents if ``percent`` (by default), and name the entities
    after the ``entries``. The default ``title`` is ``pooled percent`` (or ``pooled fraction``). This is the ``AnnData``
    counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_fill_pooled_fraction`. If left out, the ``entries`` are
    the names the sinks hold, or else the whole axis, and the ``pooled_entries`` are the whole pooled axis.
    """
    is_percent: bool = (
        function_default(daf_fill_pooled_fraction, "percent") if isinstance(percent, DefaultValue) else percent
    )
    shown_log_base: LogBase | None = (
        function_default(daf_fill_pooled_fraction, "log_base") if isinstance(log_base, DefaultValue) else log_base
    )
    if isinstance(title, DefaultValue):
        title = "pooled percent" if is_percent else "pooled fraction"
    if isinstance(hover_format, DefaultValue):
        hover_format = (
            EXPRESSION_LEVEL_PERCENT_HOVER_FORMAT_FOR_GRAPHS if is_percent else EXPRESSION_LEVEL_HOVER_FORMAT_FOR_GRAPHS
        )
    entries = _sinks_entries(sinks, entries)
    put_vector_data(
        sinks,
        ad_get_pooled_fraction_vector(adata, pooled_entries=pooled_entries, entries=entries),
        title=title,
        hover_format=_log_hover_format(hover_format, log_base=shown_log_base, percent=is_percent),
    )
    put_expression_level_configuration(
        sinks,
        gene_fraction_regularization=gene_fraction_regularization,
        percent=is_percent,
        title=title,
        show_legend=show_legend,
        log_base=shown_log_base,
    )
    put_vector_names_data(sinks, _entry_names(adata.var_names, entries))


def ad_get_pooled_fraction_vector(
    adata: AnnData,
    *,
    pooled_entries: Entries | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the estimated expression level of each of the gene ``entries`` of the ``adata``, pooled over the
    ``pooled_entries`` of its metacells (by default, all of them): its estimated pooled UMIs (see
    :py:func:`ad_get_pooled_UMIs_vector`) divided by the sum of the ``total_umis`` (of the ``obs``) of these metacells.
    This is the ``AnnData`` counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_get_pooled_fraction_vector`. If
    left out, the ``entries`` are the whole axis, and the ``pooled_entries`` are the whole pooled axis.
    """

    def compute() -> np.ndarray:
        total_umis = np.asarray(adata.obs["total_umis"], dtype="float64")
        pooled_indices = _entry_indices(adata.obs_names, pooled_entries)
        pooled_fractions = _group_UMIs_per_gene(adata, total_umis, pooled_indices) / total_umis[pooled_indices].sum()
        return pooled_fractions.astype("float32")[_entry_indices(adata.var_names, entries)]

    return _memoized(
        ad_get_pooled_fraction_vector,
        (adata.X, adata.obs["total_umis"].values, adata.obs_names, adata.var_names),
        (_entries_key(pooled_entries), _entries_key(entries)),
        compute,
    )


def ad_fill_is_lateral(
    sinks: VectorDataSinks,
    adata: AnnData,
    *,
    entries: Entries | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with whether each of the gene ``entries`` of the ``adata`` is lateral, and name the entities
    after the ``entries``. The default ``title`` is ``is_lateral``. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.data_sources.daf_fill_is_lateral`. If left out, the ``entries`` are the names the sinks
    hold, or else the whole axis.
    """
    if isinstance(title, DefaultValue):
        title = "is_lateral"
    _fill_var_flag(sinks, adata, column="lateral_gene", entries=entries, title=title, show_legend=show_legend)


def ad_get_is_lateral_vector(adata: AnnData, *, entries: Entries | DefaultValue = DEFAULT) -> np.ndarray:
    """
    Get whether each of the gene ``entries`` of the ``adata`` is lateral (the ``lateral_gene`` of the ``var``). This is
    the ``AnnData`` counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_get_is_lateral_vector`. If left out,
    the ``entries`` are the whole axis.
    """
    return _var_flag_vector(adata, column="lateral_gene", entries=entries)


def ad_fill_is_excluded(
    sinks: VectorDataSinks,
    adata: AnnData,
    *,
    entries: Entries | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with whether each of the gene ``entries`` of the ``adata`` is excluded, and name the entities
    after the ``entries``. The default ``title`` is ``is_excluded``. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.data_sources.daf_fill_is_excluded`. If left out, the ``entries`` are the names the
    sinks hold, or else the whole axis.
    """
    if isinstance(title, DefaultValue):
        title = "is_excluded"
    _fill_var_flag(sinks, adata, column="excluded_gene", entries=entries, title=title, show_legend=show_legend)


def ad_get_is_excluded_vector(adata: AnnData, *, entries: Entries | DefaultValue = DEFAULT) -> np.ndarray:
    """
    Get whether each of the gene ``entries`` of the ``adata`` is excluded (the ``excluded_gene`` of the ``var``). This
    is the ``AnnData`` counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_get_is_excluded_vector`. If left
    out, the ``entries`` are the whole axis.
    """
    return _var_flag_vector(adata, column="excluded_gene", entries=entries)


def ad_fill_is_marker(
    sinks: VectorDataSinks,
    adata: AnnData,
    *,
    entries: Entries | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with whether each of the gene ``entries`` of the ``adata`` is a marker gene, and name the
    entities after the ``entries``. The default ``title`` is ``is_marker``. This is the ``AnnData`` counterpart of
    :py:func:`~metacellsgraphspy.data_sources.daf_fill_is_marker`. If left out, the ``entries`` are the names the sinks
    hold, or else the whole axis.
    """
    if isinstance(title, DefaultValue):
        title = "is_marker"
    _fill_var_flag(sinks, adata, column="marker_gene", entries=entries, title=title, show_legend=show_legend)


def ad_get_is_marker_vector(adata: AnnData, *, entries: Entries | DefaultValue = DEFAULT) -> np.ndarray:
    """
    Get whether each of the gene ``entries`` of the ``adata`` is a marker gene (the ``marker_gene`` of the ``var``).
    This is the ``AnnData`` counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_get_is_marker_vector`. If left
    out, the ``entries`` are the whole axis.
    """
    return _var_flag_vector(adata, column="marker_gene", entries=entries)


def ad_get_is_pertinent_marker_vector(adata: AnnData, *, entries: Entries | DefaultValue = DEFAULT) -> np.ndarray:
    """
    Get whether each of the gene ``entries`` of the ``adata`` is a pertinent marker gene: a marker gene (the
    ``marker_gene`` of the ``var``) which isn't lateral (the ``lateral_gene`` of the ``var``). This is the ``AnnData``
    counterpart of :py:func:`~metacellsgraphspy.data_sources.daf_get_is_pertinent_marker_vector`. If left out, the
    ``entries`` are the whole axis.
    """
    is_marker_per_gene = _var_flag_vector(adata, column="marker_gene", entries=entries)
    is_lateral_per_gene = _var_flag_vector(adata, column="lateral_gene", entries=entries)
    return _memoized(
        ad_get_is_pertinent_marker_vector,
        (is_marker_per_gene, is_lateral_per_gene),
        (),
        lambda: is_marker_per_gene & ~is_lateral_per_gene,
    )


# The estimated UMIs of each gene in a group of metacells: the sum, over the metacells of the ``indices``, of the
# gene's ``X`` times the metacell's ``total_umis``. This works the same for a dense and a sparse ``X``.
def _group_UMIs_per_gene(  # pylint: disable=invalid-name
    adata: AnnData, total_umis: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    return np.asarray(_adata_x(adata)[indices, :].T @ total_umis[indices], dtype="float64").ravel()


# The ``X`` of the ``adata``.
def _adata_x(adata: AnnData) -> Any:
    if adata.X is None:
        raise ValueError("the AnnData has no X")
    return adata.X


# The categories of a categorical ``column`` of the ``obs``, as strings.
def _categories(adata: AnnData, column: str) -> list[str]:
    values = adata.obs[column]
    if not isinstance(values.dtype, pd.CategoricalDtype):
        raise ValueError(f"the obs column: {column} is not categorical, so no uns list can align with its categories")
    return [str(category) for category in values.cat.categories]


# A Boolean ``key`` of the ``uns``, or the ``default`` if it has none.
def _uns_flag(adata: AnnData, key: str, default: bool) -> bool:
    value = adata.uns.get(key, default)
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"the uns: {key} is not a Bool: {value!r}")
    return bool(value)


# Fail if two meanings of the type keys of the ``uns`` produce the same key for the present columns of the ``obs``.
def _check_type_keys(adata: AnnData) -> None:
    meaning_per_key = {"default_type": "the default type"}

    def add(key: str, meaning: str) -> None:
        other_meaning = meaning_per_key.setdefault(key, meaning)
        if other_meaning != meaning:
            raise ValueError(f"the uns key: {key} is both {other_meaning} and {meaning}")

    columns = [str(column) for column in adata.obs.columns]
    for column in columns:
        add(f"{column}_colors", f"the colors of the obs column: {column}")
        add(f"{column}_is_type", f"whether the obs column: {column} is a type")
        add(f"{column}_is_type_group", f"whether the obs column: {column} is a type group")
    for group_column in columns:
        if _uns_flag(adata, f"{group_column}_is_type_group", False):
            for column in columns:
                if column != group_column:
                    add(f"{column}_{group_column}", f"the {group_column} of each type of the obs column: {column}")


# Fill the sinks with a Boolean ``column`` of the ``var``, named after the gene ``entries``.
def _fill_var_flag(
    sinks: VectorDataSinks,
    adata: AnnData,
    *,
    column: str,
    entries: Entries | DefaultValue,
    title: str | None,
    show_legend: bool | DefaultValue,
) -> None:
    entries = _sinks_entries(sinks, entries)
    put_boolean_values(
        sinks,
        _var_flag_vector(adata, column=column, entries=entries),
        _entry_names(adata.var_names, entries),
        title=title,
        show_legend=show_legend,
    )


# A Boolean ``column`` of the ``var`` for each of the gene ``entries``.
def _var_flag_vector(adata: AnnData, *, column: str, entries: Entries | None | DefaultValue) -> np.ndarray:
    return _memoized(
        _var_flag_vector,
        (adata.var[column].values, adata.var_names),
        (column, _entries_key(entries)),
        lambda: np.asarray(adata.var[column], dtype=bool)[_entry_indices(adata.var_names, entries)],
    )


# The ``hover_format`` (or ``DEFAULT_HOVER_FORMAT``, if it is ``None``), followed by each value's exponent in the
# ``log_base`` (if any), as the ``Daf`` data sources show the hovers of log-scaled values.
def _log_hover_format(hover_format: HoverFormat | None, *, log_base: LogBase | None, percent: bool) -> HoverFormat:
    format_of_values = DEFAULT_HOVER_FORMAT if hover_format is None else hover_format
    return log_hover_format(format_of_values, log_base=log_base, percent=percent)


# The entries a fill uses: the given ones, or else the names its sinks already hold. Both ``None`` and ``DEFAULT``
# mean they weren't given; ``None`` is then all of them.
def _sinks_entries(sinks: VectorDataSinks, entries: Entries | DefaultValue) -> Entries | DefaultValue:
    if isinstance(entries, DefaultValue):
        name_per_entry = get_vector_names_data(sinks)
        if name_per_entry is not None:
            return name_per_entry
    return entries


# The genes (rows) and entries (columns) a matrix fill uses, each chosen the way ``_sinks_entries`` chooses them.
def _sinks_matrix_entries(
    sinks: MatrixDataSinks, genes: Entries | DefaultValue, entries: Entries | DefaultValue
) -> Tuple[Entries | DefaultValue, Entries | DefaultValue]:
    if isinstance(genes, DefaultValue) or isinstance(entries, DefaultValue):
        name_per_row, name_per_column = get_matrix_names_data(sinks)
        if isinstance(genes, DefaultValue) and name_per_row is not None:
            genes = name_per_row
        if isinstance(entries, DefaultValue) and name_per_column is not None:
            entries = name_per_column
    return (genes, entries)


# The 0-based indices of the (1-based, named or masked) entries among the ``names`` of an axis, or of all of them.
def _entry_indices(names: pd.Index, entries: Entries | None | DefaultValue) -> np.ndarray:
    if not names.is_unique:
        repeated_names = sorted({str(name) for name in names[names.duplicated()]})
        raise ValueError(f"the AnnData repeats the names: {', '.join(repeated_names)}")
    if entries is None or isinstance(entries, DefaultValue):
        return np.arange(len(names))
    entries_array = np.asarray(entries)
    if entries_array.dtype.kind == "b":
        if len(entries_array) != len(names):
            raise ValueError(f"mask length: {len(entries_array)} is different from the number of entries: {len(names)}")
        return np.flatnonzero(entries_array)
    if entries_array.dtype.kind in "iu":
        return entries_array - 1
    indices = names.get_indexer(pd.Index(entries_array))
    if np.any(indices < 0):
        raise KeyError(f"unknown entries: {list(entries_array[indices < 0])}")
    return indices


# The names of the entries among the ``names`` of an axis.
def _entry_names(names: pd.Index, entries: Entries | None | DefaultValue) -> np.ndarray:
    return _memoized(
        _entry_names,
        (names,),
        (_entries_key(entries),),
        lambda: np.asarray(names[_entry_indices(names, entries)], dtype=str),
    )


# The most results ``_memoized`` holds.
_MEMOIZED_COUNT = 128

# The results of ``_memoized``, by their key, from the least to the most recently used. Each also holds a weak reference
# to each of its inputs, which drops it when the input is collected.
_RESULT_OF_KEY: "OrderedDict[Hashable, Tuple[Tuple[weakref.ref, ...], Any]]" = OrderedDict()


# The result of the ``compute`` of the ``get``. It is the same object for the same ``inputs`` and ``arguments``. The
# ``inputs`` are the objects it reads (e.g. ``adata.X``), compared by identity. The ``arguments`` are compared by value.
# The result is dropped when one of its inputs is collected, or when more than ``_MEMOIZED_COUNT`` results are held and
# it is the least recently used. A ``numpy`` result is made read-only, since every caller shares it.
def _memoized(
    get: Callable, inputs: Tuple[Any, ...], arguments: Tuple[Hashable, ...], compute: Callable[[], Any]
) -> Any:
    key = (get, tuple(id(stored) for stored in inputs), arguments)
    held = _RESULT_OF_KEY.get(key)
    if held is not None:
        _RESULT_OF_KEY.move_to_end(key)
        return held[1]

    result = compute()
    if isinstance(result, np.ndarray):
        result.setflags(write=False)

    def drop(_reference: weakref.ref) -> None:
        _RESULT_OF_KEY.pop(key, None)

    _RESULT_OF_KEY[key] = (tuple(weakref.ref(stored, drop) for stored in inputs), result)
    if len(_RESULT_OF_KEY) > _MEMOIZED_COUNT:
        _RESULT_OF_KEY.popitem(last=False)
    return result


# The ``entries`` as an argument of ``_memoized``: their values. Both ``None`` and ``DEFAULT`` mean all of them.
def _entries_key(entries: Entries | None | DefaultValue) -> Hashable:
    if entries is None or isinstance(entries, DefaultValue):
        return None
    entries_array = np.asarray(entries)
    if entries_array.dtype == object:
        entries_array = entries_array.astype(str)
    return (entries_array.dtype.str, entries_array.tobytes())
