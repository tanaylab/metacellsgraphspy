"""
Data sources for the graphs of a metacells repository. See the Julia
:jl:`documentation <data_sources.html>` for details.

A data source fetches data from a ``Daf`` repository (or a ``pandas`` frame) and writes it into the data source views
of a ``somegraphspy`` graph. The ``get_`` functions fetch and return the data, the ``put_`` functions write data you
already have into the ``sinks``, and the ``fill_`` functions do both. The ``sinks`` are any graph struct (a view, or
one of the data or configuration structs a view holds), or a sequence of them.

A ``fill_`` function which isn't given its ``entries`` (or ``genes``) fills the entries its ``sinks`` are already named
after, or else the whole axis. So when the first data source of a graph picks some entries, the rest follow it without
being told which they are.

Indices are 1-based, as in Julia: the ``entries`` and ``genes`` given by index, the ``indices`` of the low level
queries, and the gene indices returned by the gene selection functions.

The ``entries`` and ``genes`` can also be given by a Boolean mask over the axis. In particular, any Boolean get can
serve as the mask (e.g., ``entries=daf_get_is_marker_vector(daf)``).
"""

# A function per Julia data source, so the module is as long as the Julia one, and its wrappers look alike.
# pylint: disable=too-many-lines,duplicate-code

from typing import Any
from typing import Callable
from typing import Mapping
from typing import Sequence

import numpy as np
import pandas as pd
import scipy.special  # type: ignore
import somegraphspy
from dafpy import DafReader
from somegraphspy import BoolsVector
from somegraphspy import CategoricalPalette
from somegraphspy import HoverFormat
from somegraphspy import IntegersVector
from somegraphspy import LogBase
from somegraphspy import MatrixDataSinks
from somegraphspy import NumbersMatrix
from somegraphspy import NumbersVector
from somegraphspy import Palette
from somegraphspy import Sinks
from somegraphspy import StringsVector
from somegraphspy import VectorDataSinks

from . import metacellsgraphs_schema
from .julia_bridge import _julia_call
from .julia_bridge import _python_struct
from .julia_import import DEFAULT
from .julia_import import DefaultValue
from .julia_import import _from_julia_array
from .julia_import import _from_julia_frame
from .julia_import import _given
from .julia_import import _to_julia
from .julia_import import _to_julia_array
from .julia_import import _to_julia_frame
from .julia_import import jl

__all__ = [
    "BLOCK_POINT_SIZE_FOR_GRAPHS",
    "CORRELATION_HOVER_FORMAT_FOR_GRAPHS",
    "EXPRESSION_LEVEL_HOVER_FORMAT_FOR_GRAPHS",
    "EXPRESSION_LEVEL_PERCENT_HOVER_FORMAT_FOR_GRAPHS",
    "Entries",
    "FOLD_HOVER_FORMAT_FOR_GRAPHS",
    "GENE_FRACTION_REGULARIZATION_FOR_GRAPHS",
    "GENE_POINT_SIZE_FOR_GRAPHS",
    "MAXIMUM_GENE_FRACTION_FOR_GRAPHS",
    "MAX_FOLD_FROM_MEDIAN_FOR_GRAPHS",
    "MEAN_SIZE_HOVER_FORMAT_FOR_GRAPHS",
    "METACELL_POINT_SIZE_FOR_GRAPHS",
    "MINIMAL_FOLD_FROM_MEDIAN_FOR_GRAPHS",
    "MOST_CORRELATED_GENES_COUNT_FOR_GRAPHS",
    "SIGNIFICANT_FOLD_BETWEEN_GROUPS_FOR_GRAPHS",
    "SIGNIFICANT_FOLD_FROM_MEDIAN_FOR_GRAPHS",
    "SIZE_HOVER_FORMAT_FOR_GRAPHS",
    "TOP_MARKERS_COUNT_FOR_GRAPHS",
    "Via",
    "daf_fill_axes_matrix_data",
    "daf_fill_axes_names_data",
    "daf_fill_axis_names_data",
    "daf_fill_axis_vector_data",
    "daf_fill_block",
    "daf_fill_boolean",
    "daf_fill_category",
    "gene_report_fill_column_boolean_annotation",
    "gene_report_fill_column_names_data",
    "gene_report_fill_column_vector_data",
    "daf_fill_correlation",
    "daf_fill_correlation_between_cells_and_projected_metacells",
    "daf_fill_correlation_between_cells_and_projected_punctuated_metacells",
    "daf_fill_correlation_between_cells_and_punctuated_metacells",
    "daf_fill_focused_type",
    "daf_fill_gene_correlation",
    "sharpened_fill_gene_correlation_change",
    "daf_fill_gene_expression",
    "daf_fill_genes_expression_matrix",
    "daf_fill_genes_fold_matrix",
    "daf_fill_global_flow_order",
    "daf_fill_is_correlated_with_skeleton",
    "daf_fill_is_excluded",
    "daf_fill_is_forbidden",
    "daf_fill_is_lateral",
    "daf_fill_is_marker",
    "daf_fill_is_mitochondrial",
    "daf_fill_is_regulator",
    "daf_fill_is_ribosomal",
    "daf_fill_is_skeleton",
    "daf_fill_is_transcription_factor",
    "daf_fill_mean_cells_per_metacell",
    "daf_fill_mean_total_UMIs_per_cell",
    "daf_fill_mean_total_UMIs_per_metacell",
    "gene_report_fill_module_regulators_hovers",
    "daf_fill_n_cells",
    "daf_fill_n_metacells",
    "daf_fill_pooled_UMIs",
    "daf_fill_pooled_fraction",
    "daf_fill_size",
    "daf_fill_total_UMIs",
    "daf_fill_type",
    "daf_fill_umap",
    "function_default",
    "daf_get_axes_matrix",
    "daf_get_axis_entries_vector",
    "daf_get_axis_vector",
    "daf_get_block_colors",
    "daf_get_block_vector",
    "daf_get_boolean_vector",
    "daf_get_category_colors",
    "daf_get_category_vector",
    "gene_report_get_column_vector",
    "daf_get_correlation_between_cells_and_projected_metacells_vector",
    "daf_get_correlation_between_cells_and_projected_punctuated_metacells_vector",
    "daf_get_correlation_between_cells_and_punctuated_metacells_vector",
    "daf_get_correlation_vector",
    "daf_get_differential_expression_report",
    "get_differential_expression_report_of_UMIs",
    "daf_get_focused_type_colors",
    "daf_get_focused_type_vector",
    "sharpened_get_gene_correlation_change_vector",
    "sharpened_get_changed_genes_report",
    "daf_get_gene_correlation_vector",
    "daf_get_gene_expression_vector",
    "daf_get_gene_is_correlated_vector",
    "daf_get_gene_markers_correlation_vector",
    "daf_get_genes_expression_matrix",
    "daf_get_genes_fold_matrix",
    "daf_get_is_significant_gene_vector",
    "daf_get_global_flow_order_vector",
    "daf_get_is_correlated_with_skeleton_vector",
    "daf_get_is_excluded_vector",
    "daf_get_is_forbidden_vector",
    "daf_get_is_in_categories_vector",
    "daf_get_is_in_environment_vector",
    "daf_get_is_in_neighborhood_vector",
    "daf_get_is_lateral_vector",
    "daf_get_is_marker_vector",
    "daf_get_is_mitochondrial_vector",
    "daf_get_is_pertinent_marker_vector",
    "daf_get_is_regulator_vector",
    "daf_get_is_ribosomal_vector",
    "daf_get_is_skeleton_vector",
    "daf_get_is_transcription_factor_vector",
    "daf_get_matrix_query",
    "daf_get_mean_cells_per_metacell_vector",
    "daf_get_mean_total_UMIs_per_cell_vector",
    "daf_get_mean_total_UMIs_per_metacell_vector",
    "gene_report_get_module_regulators_hovers",
    "daf_get_most_correlated_gene_indices",
    "daf_get_most_correlated_gene_names",
    "daf_get_n_cells_vector",
    "daf_get_n_metacells_vector",
    "daf_get_pertinent_marker_gene_indices",
    "daf_get_pertinent_marker_gene_names",
    "daf_get_pooled_UMIs_vector",
    "daf_get_pooled_fraction_vector",
    "daf_get_size_vector",
    "daf_get_skeleton_gene_indices",
    "daf_get_skeleton_gene_names",
    "daf_get_top_marker_gene_indices",
    "daf_get_top_marker_gene_names",
    "daf_get_total_UMIs_vector",
    "daf_get_type_axes",
    "daf_get_type_colors",
    "daf_get_default_type",
    "daf_get_type_group_axes",
    "daf_get_type_vector",
    "daf_get_umap_vector",
    "daf_get_vector_query",
    "put_boolean_configuration",
    "put_boolean_values",
    "put_category_configuration",
    "put_category_values",
    "put_coordinates_configuration",
    "put_correlation_configuration",
    "put_correlation_values",
    "put_expression_level_configuration",
    "put_fixed_size_configuration",
    "put_fold_configuration",
    "put_size_configuration",
    "put_size_values",
    "put_umap_data",
]

#: Which entries of an axis a data source uses: their names, their (1-based) indices, or a Boolean mask over the axis.
Entries = StringsVector | IntegersVector | BoolsVector

#: A chain of axes to walk before asking for a property (e.g., ``["metacell"]`` to ask for the block of the metacell of
#: each cell).
Via = Sequence[str]

#: The regularization added to a gene fraction before taking its log. See the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.GENE_FRACTION_REGULARIZATION_FOR_GRAPHS>`
#: for details.
GENE_FRACTION_REGULARIZATION_FOR_GRAPHS: float = float(metacellsgraphs_schema.GENE_FRACTION_REGULARIZATION_FOR_GRAPHS)

#: The top of both axes of a gene-gene graph, as a gene fraction. See the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.MAXIMUM_GENE_FRACTION_FOR_GRAPHS>`
#: for details.
MAXIMUM_GENE_FRACTION_FOR_GRAPHS: float = float(metacellsgraphs_schema.MAXIMUM_GENE_FRACTION_FOR_GRAPHS)

#: The extreme of the color scale of the log-base-2 fold factors between gene expression and median gene expression.
#: See the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.MAX_FOLD_FROM_MEDIAN_FOR_GRAPHS>`
#: for details.
MAX_FOLD_FROM_MEDIAN_FOR_GRAPHS: float = float(metacellsgraphs_schema.MAX_FOLD_FROM_MEDIAN_FOR_GRAPHS)

#: A gene's log-base-2 fold factor between its expression and its median expression is significant if its absolute
#: value is at least this. A gene with no significant fold is hidden from a genes heatmap. See the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.SIGNIFICANT_FOLD_FROM_MEDIAN_FOR_GRAPHS>`
#: for details.
SIGNIFICANT_FOLD_FROM_MEDIAN_FOR_GRAPHS: float = float(metacellsgraphs_schema.SIGNIFICANT_FOLD_FROM_MEDIAN_FOR_GRAPHS)

#: The log-base-2 fold factors between gene expression and median gene expression of a gene with a significant fold
#: whose absolute value is below this are shown as 0. See the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.MINIMAL_FOLD_FROM_MEDIAN_FOR_GRAPHS>`
#: for details.
MINIMAL_FOLD_FROM_MEDIAN_FOR_GRAPHS: float = float(metacellsgraphs_schema.MINIMAL_FOLD_FROM_MEDIAN_FOR_GRAPHS)

#: A gene's log-base-2 fold factor between the expression of 2 groups, in a differential expression report, is
#: significant if its absolute value is at least this (and its q value is small enough). The differential expression
#: graph draws its bands at this fold. See the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.SIGNIFICANT_FOLD_BETWEEN_GROUPS_FOR_GRAPHS>`
#: for details.
SIGNIFICANT_FOLD_BETWEEN_GROUPS_FOR_GRAPHS: float = float(
    metacellsgraphs_schema.SIGNIFICANT_FOLD_BETWEEN_GROUPS_FOR_GRAPHS
)

#: The number of the strongest marker genes a graph shows when it isn't told which genes to show. See the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.TOP_MARKERS_COUNT_FOR_GRAPHS>`
#: for details.
TOP_MARKERS_COUNT_FOR_GRAPHS: int = int(metacellsgraphs_schema.TOP_MARKERS_COUNT_FOR_GRAPHS)

#: The number of the genes most correlated with a gene which are offered to pick from. See the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.MOST_CORRELATED_GENES_COUNT_FOR_GRAPHS>`
#: for details.
MOST_CORRELATED_GENES_COUNT_FOR_GRAPHS: int = int(metacellsgraphs_schema.MOST_CORRELATED_GENES_COUNT_FOR_GRAPHS)

#: The default size (in pixels) of the points of a graph with a point per gene, when it isn't sized by data. See the
#: Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.GENE_POINT_SIZE_FOR_GRAPHS>`
#: for details.
GENE_POINT_SIZE_FOR_GRAPHS: int = int(metacellsgraphs_schema.GENE_POINT_SIZE_FOR_GRAPHS)

#: The default size (in pixels) of the points of a graph with a point per metacell, when it isn't sized by data. See
#: the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.METACELL_POINT_SIZE_FOR_GRAPHS>`
#: for details.
METACELL_POINT_SIZE_FOR_GRAPHS: int = int(metacellsgraphs_schema.METACELL_POINT_SIZE_FOR_GRAPHS)

#: The default size (in pixels) of the points of a graph with a point per block, when it isn't sized by data. See the
#: Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.BLOCK_POINT_SIZE_FOR_GRAPHS>`
#: for details.
BLOCK_POINT_SIZE_FOR_GRAPHS: int = int(metacellsgraphs_schema.BLOCK_POINT_SIZE_FOR_GRAPHS)


#: The ``hover_format`` of a size (a count): a whole number. See the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.SIZE_HOVER_FORMAT_FOR_GRAPHS>`
#: for details.
SIZE_HOVER_FORMAT_FOR_GRAPHS: HoverFormat = metacellsgraphs_schema.SIZE_HOVER_FORMAT_FOR_GRAPHS

#: The ``hover_format`` of a mean of sizes (e.g., the mean cells per metacell): one digit after the decimal point. See
#: the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.MEAN_SIZE_HOVER_FORMAT_FOR_GRAPHS>`
#: for details.
MEAN_SIZE_HOVER_FORMAT_FOR_GRAPHS: HoverFormat = metacellsgraphs_schema.MEAN_SIZE_HOVER_FORMAT_FOR_GRAPHS

#: The ``hover_format`` of an expression level shown as a fraction: 3 significant digits. See the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.EXPRESSION_LEVEL_HOVER_FORMAT_FOR_GRAPHS>`
#: for details.
EXPRESSION_LEVEL_HOVER_FORMAT_FOR_GRAPHS: HoverFormat = metacellsgraphs_schema.EXPRESSION_LEVEL_HOVER_FORMAT_FOR_GRAPHS

#: The ``hover_format`` of an expression level shown as a percent: 3 significant digits. See the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.EXPRESSION_LEVEL_PERCENT_HOVER_FORMAT_FOR_GRAPHS>`
#: for details.
EXPRESSION_LEVEL_PERCENT_HOVER_FORMAT_FOR_GRAPHS: HoverFormat = (
    metacellsgraphs_schema.EXPRESSION_LEVEL_PERCENT_HOVER_FORMAT_FOR_GRAPHS
)

#: The ``hover_format`` of a fold factor, shown as the ratio it stands for: 3 significant digits. See the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.FOLD_HOVER_FORMAT_FOR_GRAPHS>`
#: for details.
FOLD_HOVER_FORMAT_FOR_GRAPHS: HoverFormat = metacellsgraphs_schema.FOLD_HOVER_FORMAT_FOR_GRAPHS

#: The ``hover_format`` of a correlation: three digits after the decimal point, since small correlations are common.
#: See the Julia
#: :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.CORRELATION_HOVER_FORMAT_FOR_GRAPHS>`
#: for details.
CORRELATION_HOVER_FORMAT_FOR_GRAPHS: HoverFormat = metacellsgraphs_schema.CORRELATION_HOVER_FORMAT_FOR_GRAPHS


def function_default(function: Callable[..., Any], parameter: str) -> Any:
    """
    The default of the ``parameter`` of the Julia function which a ``function`` of this package wraps (e.g.
    ``function_default(daf_fill_n_cells, "log_base")``), as the Julia function declares it. A default which is a Julia
    enum is given as its ``somegraphspy`` enum (e.g. :py:class:`~somegraphspy.LogBase`). A default which depends on
    other parameters (e.g. a title made of the gene's name) is an error. See the Julia
    :tlu:`documentation <documentation.html#TanayLabUtilities.Documentation.function_default>`
    for details.
    """
    julia_name = function.__name__
    if jl.isdefined(jl.MetacellsGraphs, jl.Symbol(julia_name + "!")):
        julia_name += "!"
    # ``TanayLabUtilities`` is reached through ``MetacellsGraphs``, which uses it.
    value = jl.MetacellsGraphs.DataSources.TanayLabUtilities.function_default(
        jl.getproperty(jl.MetacellsGraphs, jl.Symbol(julia_name)), jl.Symbol(parameter)
    )
    if jl.isa(value, jl.Base.Enum):
        enum_class = getattr(somegraphspy, str(jl.nameof(jl.typeof(value))))
        return enum_class(str(value))
    return value


# Generic axis names.


def daf_fill_axis_names_data(
    sinks: VectorDataSinks, daf: DafReader, *, axis: str, entries: Entries | None | DefaultValue = DEFAULT
) -> None:
    """
    Name the entities of the ``sinks`` after each of the ``entries`` of the ``daf`` ``axis``. If left out, the
    ``entries`` are the names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_axis_names_data!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_axis_names_data_b, sinks, daf, axis=axis, **_given(entries=_to_julia_array(entries))
    )


def daf_get_axis_entries_vector(
    daf: DafReader, *, axis: str, entries: Entries | None | DefaultValue = DEFAULT
) -> np.ndarray:
    """
    Get the name for each of the ``entries`` of the ``daf`` ``axis`` (by default, all of them). If left out, the
    ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_axis_entries_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_axis_entries_vector(daf, axis=axis, **_given(entries=_to_julia_array(entries)))
    )


# Generic axis vectors.


def daf_fill_axis_vector_data(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str,
    query_suffix: str,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: str | float | bool | None | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the result of the query ``@ axis query_suffix`` for each of the ``entries`` of the ``daf``
    ``axis``, and name the entities after the ``entries``. If left out, the ``entries`` are the names the sinks hold, or
    else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_axis_vector_data!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_axis_vector_data_b,
        sinks,
        daf,
        axis=axis,
        query_suffix=query_suffix,
        **_given(
            via=_to_julia_array(via),
            empty_value=empty_value,
            entries=_to_julia_array(entries),
            title=title,
            hover_format=hover_format,
        ),
    )


def daf_get_axis_vector(
    daf: DafReader,
    *,
    axis: str,
    query_suffix: str,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: str | float | bool | None | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the result of the query ``@ axis via query_suffix`` for each of the ``entries`` of the ``daf`` ``axis``. If left
    out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_axis_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_axis_vector(
            daf,
            axis=axis,
            query_suffix=query_suffix,
            **_given(via=_to_julia_array(via), empty_value=empty_value, entries=_to_julia_array(entries)),
        )
    )


# Frame columns.


def gene_report_fill_column_vector_data(
    sinks: VectorDataSinks,
    frame: pd.DataFrame,
    *,
    column: str,
    title: str | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the ``column`` of a ``frame``, one value per row. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.gene_report_fill_column_vector_data!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.gene_report_fill_column_vector_data_b,
        sinks,
        _to_julia_frame(frame),
        column=column,
        **_given(title=title, hover_format=hover_format),
    )


def gene_report_fill_column_names_data(sinks: VectorDataSinks, frame: pd.DataFrame, *, column: str) -> None:
    """
    Name the entities of the ``sinks`` after the ``column`` of a ``frame``, one name per row. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.gene_report_fill_column_names_data!>`
    for details.
    """
    _julia_call(jl.MetacellsGraphs.gene_report_fill_column_names_data_b, sinks, _to_julia_frame(frame), column=column)


def gene_report_fill_column_boolean_annotation(
    sinks: VectorDataSinks,
    frame: pd.DataFrame,
    *,
    column: str,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the Boolean ``column`` of a ``frame``, shown as ``true`` in black and ``false`` in light
    grey. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.gene_report_fill_column_boolean_annotation!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.gene_report_fill_column_boolean_annotation_b,
        sinks,
        _to_julia_frame(frame),
        column=column,
        **_given(title=title, show_legend=show_legend),
    )


def gene_report_get_column_vector(frame: pd.DataFrame, *, column: str) -> np.ndarray:
    """
    Get the ``column`` of a ``frame``, one value per row. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.gene_report_get_column_vector>`
    for details.
    """
    return _from_julia_array(jl.MetacellsGraphs.gene_report_get_column_vector(_to_julia_frame(frame), column=column))


# Module regulators.


def gene_report_fill_module_regulators_hovers(
    sinks: VectorDataSinks, frame: pd.DataFrame, *, prefix: str, side_name: str, regulators_count: int
) -> None:
    """
    Add a hover per row of a gene report ``frame`` to the ``sinks``, saying which regulators the gene is in a module
    with in the base blocks of one side. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.gene_report_fill_module_regulators_hovers!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.gene_report_fill_module_regulators_hovers_b,
        sinks,
        _to_julia_frame(frame),
        prefix=prefix,
        side_name=side_name,
        regulators_count=regulators_count,
    )


def gene_report_get_module_regulators_hovers(
    frame: pd.DataFrame, *, prefix: str, side_name: str, regulators_count: int
) -> np.ndarray:
    """
    Get a hover per row of a gene report ``frame``, saying how often the gene is in no module at all in the base blocks
    of one side, and which regulators it is most often in a module with there. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.gene_report_get_module_regulators_hovers>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.gene_report_get_module_regulators_hovers(
            _to_julia_frame(frame), prefix=prefix, side_name=side_name, regulators_count=regulators_count
        )
    )


# Generic axes names and matrices.


def daf_fill_axes_names_data(
    sinks: MatrixDataSinks,
    daf: DafReader,
    *,
    rows_axis: str,
    columns_axis: str,
    row_entries: Entries | DefaultValue = DEFAULT,
    column_entries: Entries | DefaultValue = DEFAULT,
) -> None:
    """
    Name the rows of the ``sinks`` after the ``row_entries`` of the ``daf`` ``rows_axis``, and their columns after the
    ``column_entries`` of its ``columns_axis``. If left out, the ``row_entries`` are the row names the sinks hold, or
    else the whole rows axis, and the ``column_entries`` are the column names the sinks hold, or else the whole columns
    axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_axes_names_data!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_axes_names_data_b,
        sinks,
        daf,
        rows_axis=rows_axis,
        columns_axis=columns_axis,
        **_given(row_entries=_to_julia_array(row_entries), column_entries=_to_julia_array(column_entries)),
    )


def daf_fill_axes_matrix_data(
    sinks: MatrixDataSinks,
    daf: DafReader,
    *,
    rows_axis: str,
    columns_axis: str,
    query_suffix: str,
    row_entries: Entries | DefaultValue = DEFAULT,
    column_entries: Entries | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the result of the query ``@ rows_axis @ columns_axis query_suffix``, and name the rows and
    the columns. If left out, the ``row_entries`` are the row names the sinks hold, or else the whole rows axis, and the
    ``column_entries`` are the column names the sinks hold, or else the whole columns axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_axes_matrix_data!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_axes_matrix_data_b,
        sinks,
        daf,
        rows_axis=rows_axis,
        columns_axis=columns_axis,
        query_suffix=query_suffix,
        **_given(
            row_entries=_to_julia_array(row_entries),
            column_entries=_to_julia_array(column_entries),
            title=title,
            hover_format=hover_format,
        ),
    )


def daf_get_axes_matrix(
    daf: DafReader,
    *,
    rows_axis: str,
    columns_axis: str,
    query_suffix: str,
    row_entries: Entries | DefaultValue = DEFAULT,
    column_entries: Entries | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the result of the query ``@ rows_axis @ columns_axis query_suffix`` for each of the ``row_entries`` and
    ``column_entries`` of the two ``daf`` axes. If left out, the ``row_entries`` are the whole rows axis, and the
    ``column_entries`` are the whole columns axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_axes_matrix>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_axes_matrix(
            daf,
            rows_axis=rows_axis,
            columns_axis=columns_axis,
            query_suffix=query_suffix,
            **_given(row_entries=_to_julia_array(row_entries), column_entries=_to_julia_array(column_entries)),
        )
    )


# Gene expression.


def put_expression_level_configuration(
    sinks: Sinks,
    *,
    gene_fraction_regularization: float | DefaultValue = DEFAULT,
    percent: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
) -> None:
    """
    Show an expression level (of a gene, or of a gene module) on a log scale of the ``log_base`` (10 by default),
    regularized by ``gene_fraction_regularization``, named by the ``title``. A ``log_base`` of ``None`` gives a linear
    scale. If ``percent`` (by default), the fractions are shown as percents. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.put_expression_level_configuration!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.put_expression_level_configuration_b,
        sinks,
        **_given(
            gene_fraction_regularization=gene_fraction_regularization,
            percent=percent,
            title=title,
            show_legend=show_legend,
            log_base=_to_julia(log_base),
        ),
    )


def daf_fill_gene_expression(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    gene: str,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    gene_fraction_regularization: float | DefaultValue = DEFAULT,
    percent: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the ``gene`` expression level (linear fraction) per each of the ``entries`` of some ``daf``
    ``axis``, shown by :py:func:`put_expression_level_configuration`, and name the entities after the ``entries``. The
    default ``title`` and ``hover_format`` follow ``percent``. If left out, the ``entries`` are the names the sinks
    hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_gene_expression!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_gene_expression_b,
        sinks,
        daf,
        gene=gene,
        **_given(
            axis=axis,
            entries=_to_julia_array(entries),
            gene_fraction_regularization=gene_fraction_regularization,
            percent=percent,
            title=title,
            show_legend=show_legend,
            log_base=_to_julia(log_base),
            hover_format=hover_format,
        ),
    )


def daf_get_gene_expression_vector(
    daf: DafReader, *, gene: str, axis: str | DefaultValue = DEFAULT, entries: Entries | None | DefaultValue = DEFAULT
) -> np.ndarray:
    """
    Get the vector of the ``gene`` expression level (linear fraction) per each of the ``entries`` of some ``daf``
    ``axis``. If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_gene_expression_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_gene_expression_vector(
            daf, gene=gene, **_given(axis=axis, entries=_to_julia_array(entries))
        )
    )


def daf_fill_genes_expression_matrix(
    sinks: MatrixDataSinks,
    daf: DafReader,
    *,
    genes: Entries | DefaultValue = DEFAULT,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    gene_fraction_regularization: float | DefaultValue = DEFAULT,
    percent: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the ``genes`` expression level (linear fraction) per each of the ``entries`` of some ``daf``
    ``axis``, shown by :py:func:`put_expression_level_configuration`, and name the rows and the columns. The default
    ``title`` and ``hover_format`` follow ``percent``. If left out, the ``genes`` are the row names the sinks hold, or
    else all the genes, and the ``entries`` are the names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_genes_expression_matrix!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_genes_expression_matrix_b,
        sinks,
        daf,
        **_given(
            genes=_to_julia_array(genes),
            axis=axis,
            entries=_to_julia_array(entries),
            gene_fraction_regularization=gene_fraction_regularization,
            percent=percent,
            title=title,
            show_legend=show_legend,
            log_base=_to_julia(log_base),
            hover_format=hover_format,
        ),
    )


def daf_get_genes_expression_matrix(
    daf: DafReader,
    *,
    genes: Entries | DefaultValue = DEFAULT,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the matrix of the ``genes`` expression level (linear fraction) per each of the ``entries`` of some ``daf``
    ``axis``. If left out, the ``genes`` are all the genes, and the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_genes_expression_matrix>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_genes_expression_matrix(
            daf, **_given(genes=_to_julia_array(genes), axis=axis, entries=_to_julia_array(entries))
        )
    )


# Gene fold matrices.


def daf_fill_genes_fold_matrix(
    sinks: MatrixDataSinks,
    daf: DafReader,
    *,
    genes: Entries | DefaultValue = DEFAULT,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    max_fold: float | DefaultValue = DEFAULT,
    significant_fold: float | None | DefaultValue = DEFAULT,
    minimal_fold: float | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the ``genes`` fold (log base-2 minus the median) per each of the ``entries`` of some ``daf``
    ``axis``, pruned by the ``significant_fold`` and the ``minimal_fold`` (see :py:func:`daf_get_genes_fold_matrix`),
    shown in the range -``max_fold`` (blue) to 0 (white) to +``max_fold`` (red), and name the rows and the columns. If
    left out, the ``genes`` are the row names the sinks hold, or else all the genes, and the ``entries`` are the names
    the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_genes_fold_matrix!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_genes_fold_matrix_b,
        sinks,
        daf,
        **_given(
            genes=_to_julia_array(genes),
            axis=axis,
            entries=_to_julia_array(entries),
            max_fold=max_fold,
            significant_fold=significant_fold,
            minimal_fold=minimal_fold,
            title=title,
            show_legend=show_legend,
            hover_format=hover_format,
        ),
    )


def put_fold_configuration(
    sinks: Sinks,
    *,
    max_fold: float | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Show a fold (the log base 2 of a ratio) in the range -``max_fold`` (blue) to 0 (white) to +``max_fold`` (red),
    named by the ``title``. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.put_fold_configuration!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.put_fold_configuration_b,
        sinks,
        **_given(max_fold=max_fold, title=title, show_legend=show_legend),
    )


def daf_get_genes_fold_matrix(
    daf: DafReader,
    *,
    genes: Entries | DefaultValue = DEFAULT,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    significant_fold: float | None | DefaultValue = DEFAULT,
    minimal_fold: float | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the matrix of the ``genes`` fold (log base-2 minus the median) per each of the ``entries`` of some ``daf``
    ``axis``. Unless the ``significant_fold`` is ``None``, the folds are pruned gene by gene: a gene with no fold
    reaching the ``significant_fold`` is all 0, and in any other gene the folds below the ``minimal_fold`` are 0. A
    ``minimal_fold`` above the ``significant_fold`` is an error. If left out, the ``genes`` are all the genes, and the
    ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_genes_fold_matrix>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_genes_fold_matrix(
            daf,
            **_given(
                genes=_to_julia_array(genes),
                axis=axis,
                entries=_to_julia_array(entries),
                significant_fold=significant_fold,
                minimal_fold=minimal_fold,
            ),
        )
    )


def daf_get_is_significant_gene_vector(
    daf: DafReader,
    *,
    genes: Entries | DefaultValue = DEFAULT,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    significant_fold: float | DefaultValue = DEFAULT,
    minimal_fold: float | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get whether each of the ``genes`` has a fold (see :py:func:`daf_get_genes_fold_matrix`) whose absolute value is at
    least the ``significant_fold``, in any of the ``entries`` of the ``daf`` ``axis``. This is a mask of the rows of the
    genes' fold matrix, which hides the genes with nothing to show. It is an error if no gene has such a fold. The
    ``minimal_fold`` doesn't change the mask; it is given so the get asks for the same folds as a fill of the matrix
    with the same keywords. If left out, the ``genes`` are all the genes, and the ``entries`` are the whole axis. See
    the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_significant_gene_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_significant_gene_vector(
            daf,
            **_given(
                genes=_to_julia_array(genes),
                axis=axis,
                entries=_to_julia_array(entries),
                significant_fold=significant_fold,
                minimal_fold=minimal_fold,
            ),
        )
    )


# Differential expression.


def daf_get_differential_expression_report(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    x_entries: Entries,
    y_entries: Entries,
    genes: Entries | DefaultValue = DEFAULT,
    gene_fraction_regularization: float | DefaultValue = DEFAULT,
    min_significant_gene_UMIs: int | DefaultValue = DEFAULT,  # pylint: disable=invalid-name
) -> pd.DataFrame:
    """
    Compare the expression of the ``genes`` (by default, the markers) between two groups of entries of the ``daf``
    ``axis`` (by default, the metacells): the ``x_entries`` and the ``y_entries``. The report has a row per gene, and
    the columns ``gene``, ``x_UMIs``, ``y_UMIs``, ``x_fraction``, ``y_fraction``, ``fold``, ``q_value`` and
    ``is_lateral``. If left out, the ``genes`` are the marker genes. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_differential_expression_report>`
    for details.
    """
    return _from_julia_frame(
        jl.MetacellsGraphs.daf_get_differential_expression_report(
            daf,
            x_entries=_to_julia_array(x_entries),
            y_entries=_to_julia_array(y_entries),
            **_given(
                axis=axis,
                genes=_to_julia_array(genes),
                gene_fraction_regularization=gene_fraction_regularization,
                min_significant_gene_UMIs=min_significant_gene_UMIs,
            ),
        )
    )


def get_differential_expression_report_of_UMIs(  # pylint: disable=invalid-name
    *,
    gene_names: StringsVector,
    x_UMIs_per_gene: NumbersVector,
    y_UMIs_per_gene: NumbersVector,
    x_total_UMIs: float,
    y_total_UMIs: float,
    is_lateral_per_gene: BoolsVector,
    is_marker_per_gene: BoolsVector,
    genes: Entries | DefaultValue = DEFAULT,
    gene_fraction_regularization: float | DefaultValue = DEFAULT,
    min_significant_gene_UMIs: int | DefaultValue = DEFAULT,
) -> pd.DataFrame:
    """
    Compare the expression of the ``genes`` (by default, the marker genes, by ``is_marker_per_gene``) between two
    groups, given the UMIs of each of the ``gene_names`` in each group, and the total UMIs of each group. The report is
    the same as that of :py:func:`daf_get_differential_expression_report`. If left out, the ``genes`` are the marker
    genes (``is_marker_per_gene``). See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.get_differential_expression_report_of_UMIs>`
    for details.
    """
    if isinstance(gene_fraction_regularization, DefaultValue):
        gene_fraction_regularization = GENE_FRACTION_REGULARIZATION_FOR_GRAPHS
    if isinstance(min_significant_gene_UMIs, DefaultValue):
        min_significant_gene_UMIs = function_default(
            get_differential_expression_report_of_UMIs, "min_significant_gene_UMIs"
        )
    gene_names = np.asarray(gene_names, dtype=str)
    x_UMIs_per_gene = np.asarray(x_UMIs_per_gene)
    y_UMIs_per_gene = np.asarray(y_UMIs_per_gene)
    is_lateral_per_gene = np.asarray(is_lateral_per_gene, dtype=bool)
    is_marker_per_gene = np.asarray(is_marker_per_gene, dtype=bool)
    n_genes = len(gene_names)
    for name, vector in (
        ("x_UMIs_per_gene", x_UMIs_per_gene),
        ("y_UMIs_per_gene", y_UMIs_per_gene),
        ("is_lateral_per_gene", is_lateral_per_gene),
        ("is_marker_per_gene", is_marker_per_gene),
    ):
        if len(vector) != n_genes:
            raise ValueError(f"the {name} has: {len(vector)} entries, not the: {n_genes} genes")
    for name, total in (("x_total_UMIs", x_total_UMIs), ("y_total_UMIs", y_total_UMIs)):
        if not total > 0:
            raise ValueError(f"the {name}: {total} is not positive")

    q_value_per_gene = _chi_squared_q_values(x_UMIs_per_gene, y_UMIs_per_gene)
    selected_gene_indices = _names_indices(gene_names, is_marker_per_gene if isinstance(genes, DefaultValue) else genes)
    gene_indices = selected_gene_indices[
        x_UMIs_per_gene[selected_gene_indices] + y_UMIs_per_gene[selected_gene_indices] >= min_significant_gene_UMIs
    ]
    x_UMIs = x_UMIs_per_gene[gene_indices]  # pylint: disable=invalid-name
    y_UMIs = y_UMIs_per_gene[gene_indices]  # pylint: disable=invalid-name
    x_fraction = (x_UMIs / x_total_UMIs).astype("float32")
    y_fraction = (y_UMIs / y_total_UMIs).astype("float32")
    regularization = np.float32(gene_fraction_regularization)
    return pd.DataFrame(
        {
            "gene": gene_names[gene_indices],
            "x_UMIs": x_UMIs,
            "y_UMIs": y_UMIs,
            "x_fraction": x_fraction,
            "y_fraction": y_fraction,
            "fold": np.log2((y_fraction + regularization) / (x_fraction + regularization)),
            "q_value": q_value_per_gene[gene_indices],
            "is_lateral": is_lateral_per_gene[gene_indices],
        }
    )


# The (0-based) indices of the ``entries`` among the ``names``, given by their names, their (1-based) indices or a mask.
def _names_indices(names: np.ndarray, entries: Entries) -> np.ndarray:
    entries = np.asarray(entries)
    if entries.dtype == bool:
        if len(entries) != len(names):
            raise ValueError(f"the mask has: {len(entries)} entries, not the: {len(names)} names")
        return np.flatnonzero(entries)
    if np.issubdtype(entries.dtype, np.integer):
        return entries.astype("int64") - 1
    index_per_name = {str(name): index for index, name in enumerate(names)}
    return np.array([index_per_name[str(name)] for name in entries], dtype="int64")


# The FDR-corrected (Benjamini-Hochberg) p values of the chi-squared test with Yates' correction of each row of the
# 2x2 tables of the counts in the ``first_column`` and the ``second_column``, as ``TanayLabUtilities``' ``chi_squared``
# gives them (its third column). The statistics are ``Float64``, and the p values are rounded to ``Float32`` before
# they are corrected, as there.
def _chi_squared_q_values(first_column: np.ndarray, second_column: np.ndarray) -> np.ndarray:
    first_values = np.asarray(first_column, dtype="float64")
    second_values = np.asarray(second_column, dtype="float64")
    n_rows = len(first_values)
    if n_rows < 1:
        raise ValueError("the chi-squared columns have no entries")
    if np.any(first_values < 0) or np.any(second_values < 0):
        raise ValueError("the chi-squared columns have negative counts")

    first_column_sum = float(first_values.sum())
    second_column_sum = float(second_values.sum())
    n_total = first_column_sum + second_column_sum
    first_remainder = first_column_sum - first_values
    second_remainder = second_column_sum - second_values
    denominator = (
        first_column_sum * second_column_sum * (first_values + second_values) * (first_remainder + second_remainder)
    )
    difference = first_values * second_remainder - second_values * first_remainder
    corrected = np.maximum(np.abs(difference) - n_total / 2.0, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = np.where(denominator == 0.0, 0.0, corrected * corrected * n_total / denominator)
    p_values = scipy.special.erfc(np.sqrt(statistic / 2.0)).astype("float32")  # pylint: disable=no-member

    order = np.argsort(p_values, kind="stable")
    sorted_q_values = np.minimum(
        p_values[order].astype("float64") * float(n_rows) / np.arange(1, n_rows + 1), 1.0
    ).astype("float32")
    sorted_q_values = np.minimum.accumulate(sorted_q_values[::-1])[::-1]
    q_values = np.empty(n_rows, dtype="float32")
    q_values[order] = sorted_q_values
    return q_values


# Gene correlations.


def daf_fill_gene_correlation(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    gene: str,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the correlation of the ``gene`` per each of the ``entries`` of some ``daf`` ``axis``, shown
    by :py:func:`put_correlation_configuration`, and name the entities after the ``entries``. If left out, the
    ``entries`` are the names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_gene_correlation!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_gene_correlation_b,
        sinks,
        daf,
        gene=gene,
        **_given(
            axis=axis,
            entries=_to_julia_array(entries),
            title=title,
            show_legend=show_legend,
            hover_format=hover_format,
        ),
    )


def daf_get_gene_correlation_vector(
    daf: DafReader, *, gene: str, axis: str | DefaultValue = DEFAULT, entries: Entries | None | DefaultValue = DEFAULT
) -> np.ndarray:
    """
    Get the correlation of the ``gene`` between the cells of the neighborhood of each of the ``entries`` of some ``daf``
    ``axis`` and their punctuated metacells. If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_gene_correlation_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_gene_correlation_vector(
            daf, gene=gene, **_given(axis=axis, entries=_to_julia_array(entries))
        )
    )


def daf_get_gene_is_correlated_vector(
    daf: DafReader, *, gene: str, axis: str | DefaultValue = DEFAULT, entries: Entries | None | DefaultValue = DEFAULT
) -> np.ndarray:
    """
    Get whether the :py:func:`daf_get_gene_correlation_vector` of the ``gene`` is not zero for each of the ``entries``
    of some ``daf`` ``axis``. If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_gene_is_correlated_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_gene_is_correlated_vector(
            daf, gene=gene, **_given(axis=axis, entries=_to_julia_array(entries))
        )
    )


def sharpened_fill_gene_correlation_change(
    sinks: VectorDataSinks,
    *,
    daf: DafReader,
    base_daf: DafReader,
    gene: str,
    axis: str | DefaultValue = DEFAULT,
    base_axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with how much the correlation of the ``gene`` changed between the ``base_daf`` and the ``daf``,
    per each of the ``entries``, and name the entities after them. If left out, the ``entries`` are the names the sinks
    hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.sharpened_fill_gene_correlation_change!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.sharpened_fill_gene_correlation_change_b,
        sinks,
        daf=daf,
        base_daf=base_daf,
        gene=gene,
        **_given(
            axis=axis,
            base_axis=base_axis,
            entries=_to_julia_array(entries),
            title=title,
            show_legend=show_legend,
            hover_format=hover_format,
        ),
    )


def put_correlation_configuration(
    sinks: Sinks,
    values: NumbersVector | NumbersMatrix,
    *,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Show a correlation (or a difference of correlations) on a linear scale, named by the ``title``. As colors, zero is
    white, and the colors follow the range of the ``values``, which always includes zero. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.put_correlation_configuration!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.put_correlation_configuration_b,
        sinks,
        _to_julia(values),
        **_given(title=title, show_legend=show_legend),
    )


def daf_get_correlation_vector(
    daf: DafReader,
    *,
    axis: str,
    property: str,  # pylint: disable=redefined-builtin
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the correlation ``property`` of each of the ``entries`` of the ``daf`` ``axis``. If left out, the ``entries``
    are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_correlation_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_correlation_vector(
            daf,
            axis=axis,
            property=property,
            **_given(entries=_to_julia_array(entries), via=_to_julia_array(via), empty_value=empty_value),
        )
    )


def daf_fill_correlation(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str,
    property: str,  # pylint: disable=redefined-builtin
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the correlation ``property`` of each of the ``entries`` of the ``daf`` ``axis``, shown by
    :py:func:`put_correlation_configuration`, and name the entities after the ``entries``. If left out, the ``entries``
    are the names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_correlation!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_correlation_b,
        sinks,
        daf,
        axis=axis,
        property=property,
        **_given(
            entries=_to_julia_array(entries),
            via=_to_julia_array(via),
            title=title,
            empty_value=empty_value,
            show_legend=show_legend,
            hover_format=hover_format,
        ),
    )


def put_correlation_values(
    sinks: VectorDataSinks,
    value_per_entry: NumbersVector,
    name_per_entry: StringsVector,
    *,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Put the correlation ``value_per_entry`` into the ``sinks``, shown by :py:func:`put_correlation_configuration`, and
    name the entities after the ``name_per_entry``. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.put_correlation_values!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.put_correlation_values_b,
        sinks,
        _to_julia(value_per_entry),
        _to_julia(name_per_entry),
        **_given(title=title, show_legend=show_legend, hover_format=hover_format),
    )


def daf_fill_correlation_between_cells_and_punctuated_metacells(  # pylint: disable=invalid-name
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the correlation of each gene between the cells and their punctuated metacells. If left out,
    the ``entries`` are the names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_correlation_between_cells_and_punctuated_metacells!>`
    for details.
    """  # noqa: E501
    _julia_call(
        jl.MetacellsGraphs.daf_fill_correlation_between_cells_and_punctuated_metacells_b,
        sinks,
        daf,
        **_property_fill_given(axis, entries, via, empty_value, title, show_legend, hover_format=hover_format),
    )


def daf_get_correlation_between_cells_and_punctuated_metacells_vector(  # pylint: disable=invalid-name
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the correlation of each gene between the cells and their punctuated metacells. If left out, the ``entries`` are
    the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_correlation_between_cells_and_punctuated_metacells_vector>`
    for details.
    """  # noqa: E501
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_correlation_between_cells_and_punctuated_metacells_vector(
            daf, **_property_get_given(axis, entries, via, empty_value)
        )
    )


def daf_fill_correlation_between_cells_and_projected_punctuated_metacells(  # pylint: disable=invalid-name
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the correlation of each gene between the cells and their projected punctuated metacells. If
    left out, the ``entries`` are the names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_correlation_between_cells_and_projected_punctuated_metacells!>`
    for details.
    """  # noqa: E501
    _julia_call(
        jl.MetacellsGraphs.daf_fill_correlation_between_cells_and_projected_punctuated_metacells_b,
        sinks,
        daf,
        **_property_fill_given(axis, entries, via, empty_value, title, show_legend, hover_format=hover_format),
    )


def daf_get_correlation_between_cells_and_projected_punctuated_metacells_vector(  # pylint: disable=invalid-name
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the correlation of each gene between the cells and their projected punctuated metacells. If left out, the
    ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_correlation_between_cells_and_projected_punctuated_metacells_vector>`
    for details.
    """  # noqa: E501
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_correlation_between_cells_and_projected_punctuated_metacells_vector(
            daf, **_property_get_given(axis, entries, via, empty_value)
        )
    )


def daf_fill_correlation_between_cells_and_projected_metacells(  # pylint: disable=invalid-name
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the correlation of each gene between the query cells and their projected atlas metacells. If
    left out, the ``entries`` are the names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_correlation_between_cells_and_projected_metacells!>`
    for details.
    """  # noqa: E501
    _julia_call(
        jl.MetacellsGraphs.daf_fill_correlation_between_cells_and_projected_metacells_b,
        sinks,
        daf,
        **_property_fill_given(axis, entries, via, empty_value, title, show_legend, hover_format=hover_format),
    )


def daf_get_correlation_between_cells_and_projected_metacells_vector(  # pylint: disable=invalid-name
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the correlation of each gene between the query cells and their projected atlas metacells. If left out, the
    ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_correlation_between_cells_and_projected_metacells_vector>`
    for details.
    """  # noqa: E501
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_correlation_between_cells_and_projected_metacells_vector(
            daf, **_property_get_given(axis, entries, via, empty_value)
        )
    )


def sharpened_get_gene_correlation_change_vector(
    *,
    daf: DafReader,
    base_daf: DafReader,
    gene: str,
    axis: str | DefaultValue = DEFAULT,
    base_axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get how much the correlation of the ``gene`` changed between the ``base_daf`` and the ``daf``, per each of the
    ``entries``. If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.sharpened_get_gene_correlation_change_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.sharpened_get_gene_correlation_change_vector(
            daf=daf,
            base_daf=base_daf,
            gene=gene,
            **_given(axis=axis, base_axis=base_axis, entries=_to_julia_array(entries)),
        )
    )


def sharpened_get_changed_genes_report(
    *,
    daf: DafReader,
    base_daf: DafReader,
    regulators_count: int | DefaultValue = DEFAULT,
    genes_count: int | DefaultValue = DEFAULT,
    by_improved: bool,
) -> pd.DataFrame:
    """
    Get the rows of the gene report of the ``genes_count`` genes whose correlation with their cells the ``daf``
    metacells changed in the most of the base blocks of the ``base_daf``. The change is improved if ``by_improved``,
    and degraded otherwise. The report lists the ``regulators_count`` regulators each gene is most often in a module
    with. The rows are in ascending order of the change, so the most changed gene is the last. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.sharpened_get_changed_genes_report>`
    for details.
    """
    return _from_julia_frame(
        jl.MetacellsGraphs.sharpened_get_changed_genes_report(
            daf=daf,
            base_daf=base_daf,
            by_improved=by_improved,
            **_given(regulators_count=regulators_count, genes_count=genes_count),
        )
    )


# UMAP coordinates.


def daf_fill_umap(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    coordinate: str,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the UMAP ``coordinate`` per each of the ``entries`` of some ``daf`` ``axis``, shown without
    ticks or a grid, and name the entities after the ``entries``. If left out, the ``entries`` are the names the sinks
    hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_umap!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_umap_b,
        sinks,
        daf,
        coordinate=coordinate,
        **_given(axis=axis, entries=_to_julia_array(entries), title=title),
    )


def put_umap_data(
    sinks: VectorDataSinks, coordinate_per_entry: NumbersVector, *, title: str | None | DefaultValue = DEFAULT
) -> None:
    """
    Put a UMAP ``coordinate_per_entry`` into the ``sinks``, as the values of a role. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.put_umap_data!>`
    for details.
    """
    _julia_call(jl.MetacellsGraphs.put_umap_data_b, sinks, _to_julia(coordinate_per_entry), **_given(title=title))


def put_coordinates_configuration(sinks: Sinks, *, title: str | None | DefaultValue = DEFAULT) -> None:
    """
    Show the coordinates of an embedding (e.g. a UMAP) without ticks or a grid, named by the ``title``. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.put_coordinates_configuration!>`
    for details.
    """
    _julia_call(jl.MetacellsGraphs.put_coordinates_configuration_b, sinks, **_given(title=title))


def daf_get_umap_vector(
    daf: DafReader,
    *,
    coordinate: str,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the vector of the UMAP ``coordinate`` per each of the ``entries`` of some ``daf`` ``axis``. If left out, the
    ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_umap_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_umap_vector(
            daf, coordinate=coordinate, **_given(axis=axis, entries=_to_julia_array(entries))
        )
    )


# Gene selection.


def daf_get_top_marker_gene_indices(daf: DafReader, *, markers_count: int) -> np.ndarray:
    """
    Get the (1-based) indices of the ``markers_count`` best marker genes of a ``daf`` repository, to pass as the
    ``genes`` of another data source. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_top_marker_gene_indices>`
    for details.
    """
    return _from_julia_array(jl.MetacellsGraphs.daf_get_top_marker_gene_indices(daf, markers_count=markers_count))


def daf_get_top_marker_gene_names(daf: DafReader, *, markers_count: int) -> np.ndarray:
    """
    Get the names of the ``markers_count`` best marker genes of a ``daf`` repository, to pass as the ``genes`` of
    another data source, the genes of :py:func:`daf_get_top_marker_gene_indices` in the same order. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_top_marker_gene_names>`
    for details.
    """
    return _from_julia_array(jl.MetacellsGraphs.daf_get_top_marker_gene_names(daf, markers_count=markers_count))


def daf_get_skeleton_gene_indices(daf: DafReader) -> np.ndarray:
    """
    Get the (1-based) indices of the skeleton genes of a ``daf`` repository, to pass as the ``genes`` of another data
    source. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_skeleton_gene_indices>`
    for details.
    """
    return _from_julia_array(jl.MetacellsGraphs.daf_get_skeleton_gene_indices(daf))


def daf_get_skeleton_gene_names(daf: DafReader) -> np.ndarray:
    """
    Get the names of the skeleton genes of a ``daf`` repository, to pass as the ``genes`` of another data source, the
    genes of :py:func:`daf_get_skeleton_gene_indices` in the same order. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_skeleton_gene_names>`
    for details.
    """
    return _from_julia_array(jl.MetacellsGraphs.daf_get_skeleton_gene_names(daf))


def daf_get_pertinent_marker_gene_indices(daf: DafReader) -> np.ndarray:
    """
    Get the (1-based) indices of the pertinent marker genes of a ``daf`` repository (see
    :py:func:`daf_get_is_pertinent_marker_vector`), to pass as the ``genes`` of another data source. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_pertinent_marker_gene_indices>`
    for details.
    """
    return _from_julia_array(jl.MetacellsGraphs.daf_get_pertinent_marker_gene_indices(daf))


def daf_get_pertinent_marker_gene_names(daf: DafReader) -> np.ndarray:
    """
    Get the names of the pertinent marker genes of a ``daf`` repository, to pass as the ``genes`` of another data
    source, the genes of :py:func:`daf_get_pertinent_marker_gene_indices` in the same order. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_pertinent_marker_gene_names>`
    for details.
    """
    return _from_julia_array(jl.MetacellsGraphs.daf_get_pertinent_marker_gene_names(daf))


def daf_get_most_correlated_gene_indices(
    daf: DafReader, *, gene: str, genes_count: int, is_anti_correlated: bool | DefaultValue = DEFAULT
) -> np.ndarray:
    """
    Get the (1-based) indices of the ``genes_count`` genes most correlated with the ``gene`` (or, if
    ``is_anti_correlated``, most anti-correlated with it), strongest first. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_most_correlated_gene_indices>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_most_correlated_gene_indices(
            daf, gene=gene, genes_count=genes_count, **_given(is_anti_correlated=is_anti_correlated)
        )
    )


def daf_get_most_correlated_gene_names(
    daf: DafReader, *, gene: str, genes_count: int, is_anti_correlated: bool | DefaultValue = DEFAULT
) -> np.ndarray:
    """
    Get the names of the ``genes_count`` genes most correlated with the ``gene`` (or, if ``is_anti_correlated``, most
    anti-correlated with it), strongest first, the genes of :py:func:`daf_get_most_correlated_gene_indices` in the same
    order. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_most_correlated_gene_names>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_most_correlated_gene_names(
            daf, gene=gene, genes_count=genes_count, **_given(is_anti_correlated=is_anti_correlated)
        )
    )


def daf_get_gene_markers_correlation_vector(daf: DafReader, *, gene: str) -> np.ndarray:
    """
    Get the correlation between the log expression of the ``gene`` and of each gene across the metacells of a ``daf``
    repository (zero for non-marker genes). See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_gene_markers_correlation_vector>`
    for details.
    """
    return _from_julia_array(jl.MetacellsGraphs.daf_get_gene_markers_correlation_vector(daf, gene=gene))


# Entry masks.


def daf_get_is_in_categories_vector(
    daf: DafReader,
    *,
    axis: str,
    property: str,  # pylint: disable=redefined-builtin
    categories: Sequence[str],
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: str | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get whether the category ``property`` of each entry of the ``daf`` ``axis`` is one of the ``categories``, as a mask
    to pass as the ``entries`` of another data source. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_in_categories_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_in_categories_vector(
            daf,
            axis=axis,
            property=property,
            categories=_to_julia_array(categories),
            **_given(via=_to_julia_array(via), empty_value=empty_value),
        )
    )


def daf_get_is_in_neighborhood_vector(
    daf: DafReader, *, axis: str | DefaultValue = DEFAULT, block: str, via: Via | None | DefaultValue = DEFAULT
) -> np.ndarray:
    """
    Get whether each entry of the ``daf`` ``axis`` (by default, the metacells) is in the neighborhood of the ``block``,
    as a mask to pass as the ``entries`` of another data source. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_in_neighborhood_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_in_neighborhood_vector(
            daf, block=block, **_given(axis=axis, via=_to_julia_array(via))
        )
    )


def daf_get_is_in_environment_vector(
    daf: DafReader, *, axis: str | DefaultValue = DEFAULT, block: str, via: Via | None | DefaultValue = DEFAULT
) -> np.ndarray:
    """
    Get whether each entry of the ``daf`` ``axis`` (by default, the metacells) is in the environment of the ``block``,
    as a mask to pass as the ``entries`` of another data source. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_in_environment_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_in_environment_vector(
            daf, block=block, **_given(axis=axis, via=_to_julia_array(via))
        )
    )


# Counts.


def put_size_configuration(
    sinks: Sinks,
    *,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
) -> None:
    """
    Show a size (a count) on a log scale of the ``log_base`` (10 by default), regularized by 1, in the ``YlOrRd_r``
    color scale (light yellow for low counts, dark red for high ones), named by the ``title``. A ``log_base`` of
    ``None`` gives a linear scale. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.put_size_configuration!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.put_size_configuration_b,
        sinks,
        **_given(title=title, show_legend=show_legend, log_base=_to_julia(log_base)),
    )


def put_fixed_size_configuration(sinks: Sinks, *, size: float) -> None:
    """
    Show every entity in the ``sinks`` with the same ``size`` (in pixels), instead of sizing each by its data. Only
    sizes can be fixed. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.put_fixed_size_configuration!>`
    for details.
    """
    _julia_call(jl.MetacellsGraphs.put_fixed_size_configuration_b, sinks, size=size)


def daf_get_size_vector(
    daf: DafReader,
    *,
    axis: str,
    property: str,  # pylint: disable=redefined-builtin
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the size (count) ``property`` of each of the ``entries`` of the ``daf`` ``axis``. If left out, the ``entries``
    are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_size_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_size_vector(
            daf,
            axis=axis,
            property=property,
            **_given(entries=_to_julia_array(entries), via=_to_julia_array(via), empty_value=empty_value),
        )
    )


def daf_fill_size(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str,
    property: str,  # pylint: disable=redefined-builtin
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the size (count) ``property`` of each of the ``entries`` of the ``daf`` ``axis``, shown by
    :py:func:`put_size_configuration`, and name the entities after the ``entries``. If left out, the ``entries`` are the
    names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_size!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_size_b,
        sinks,
        daf,
        axis=axis,
        property=property,
        **_given(
            entries=_to_julia_array(entries),
            via=_to_julia_array(via),
            title=title,
            empty_value=empty_value,
            show_legend=show_legend,
            log_base=_to_julia(log_base),
            hover_format=hover_format,
        ),
    )


def put_size_values(
    sinks: VectorDataSinks,
    value_per_entry: NumbersVector,
    name_per_entry: StringsVector,
    *,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Put the size (count) ``value_per_entry`` into the ``sinks``, shown by :py:func:`put_size_configuration`, and name
    the entities after the ``name_per_entry``. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.put_size_values!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.put_size_values_b,
        sinks,
        _to_julia(value_per_entry),
        _to_julia(name_per_entry),
        **_given(title=title, show_legend=show_legend, log_base=_to_julia(log_base), hover_format=hover_format),
    )


def daf_fill_total_UMIs(  # pylint: disable=invalid-name
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the total UMIs of each of the ``entries`` of the ``daf`` ``axis``, shown as a count, and
    name the entities after the ``entries``. If left out, the ``entries`` are the names the sinks hold, or else the
    whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_total_UMIs!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_total_UMIs_b,
        sinks,
        daf,
        **_given(
            axis=axis,
            entries=_to_julia_array(entries),
            via=_to_julia_array(via),
            empty_value=empty_value,
            title=title,
            show_legend=show_legend,
            log_base=_to_julia(log_base),
            hover_format=hover_format,
        ),
    )


def daf_get_total_UMIs_vector(  # pylint: disable=invalid-name
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the total UMIs of each of the ``entries`` of the ``daf`` ``axis``. If left out, the ``entries`` are the whole
    axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_total_UMIs_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_total_UMIs_vector(
            daf,
            **_given(axis=axis, entries=_to_julia_array(entries), via=_to_julia_array(via), empty_value=empty_value),
        )
    )


def daf_fill_n_cells(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the number of cells of each of the ``entries`` of the ``daf`` ``axis``, shown as a count,
    and name the entities after the ``entries``. If left out, the ``entries`` are the names the sinks hold, or else the
    whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_n_cells!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_n_cells_b,
        sinks,
        daf,
        **_given(
            axis=axis,
            entries=_to_julia_array(entries),
            via=_to_julia_array(via),
            empty_value=empty_value,
            title=title,
            show_legend=show_legend,
            log_base=_to_julia(log_base),
            hover_format=hover_format,
        ),
    )


def daf_get_n_cells_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the number of cells of each of the ``entries`` of the ``daf`` ``axis``. If left out, the ``entries`` are the
    whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_n_cells_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_n_cells_vector(
            daf,
            **_given(axis=axis, entries=_to_julia_array(entries), via=_to_julia_array(via), empty_value=empty_value),
        )
    )


def daf_fill_n_metacells(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the number of metacells of each of the ``entries`` of the ``daf`` ``axis`` (by default, the
    blocks), shown as a count, and name the entities after the ``entries``. If left out, the ``entries`` are the names
    the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_n_metacells!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_n_metacells_b,
        sinks,
        daf,
        **_given(
            axis=axis,
            entries=_to_julia_array(entries),
            via=_to_julia_array(via),
            empty_value=empty_value,
            title=title,
            show_legend=show_legend,
            log_base=_to_julia(log_base),
            hover_format=hover_format,
        ),
    )


def daf_get_n_metacells_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the number of metacells of each of the ``entries`` of the ``daf`` ``axis`` (by default, the blocks). If left
    out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_n_metacells_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_n_metacells_vector(
            daf,
            **_given(axis=axis, entries=_to_julia_array(entries), via=_to_julia_array(via), empty_value=empty_value),
        )
    )


def daf_fill_mean_cells_per_metacell(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the mean number of cells per metacell of each of the ``entries`` of the ``daf`` ``axis`` (by
    default, the blocks), shown as a count, and name the entities after the ``entries``. If left out, the ``entries``
    are the names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_mean_cells_per_metacell!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_mean_cells_per_metacell_b,
        sinks,
        daf,
        **_given(
            axis=axis,
            entries=_to_julia_array(entries),
            via=_to_julia_array(via),
            title=title,
            show_legend=show_legend,
            log_base=_to_julia(log_base),
            hover_format=hover_format,
        ),
    )


def daf_get_mean_cells_per_metacell_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the mean number of cells per metacell of each of the ``entries`` of the ``daf`` ``axis`` (by default, the
    blocks). If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_mean_cells_per_metacell_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_mean_cells_per_metacell_vector(
            daf, **_given(axis=axis, entries=_to_julia_array(entries), via=_to_julia_array(via))
        )
    )


def daf_fill_mean_total_UMIs_per_metacell(  # pylint: disable=invalid-name
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the mean total UMIs per metacell of each of the ``entries`` of the ``daf`` ``axis`` (by
    default, the blocks), shown as a count, and name the entities after the ``entries``. If left out, the ``entries``
    are the names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_mean_total_UMIs_per_metacell!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_mean_total_UMIs_per_metacell_b,
        sinks,
        daf,
        **_given(
            axis=axis,
            entries=_to_julia_array(entries),
            via=_to_julia_array(via),
            title=title,
            show_legend=show_legend,
            log_base=_to_julia(log_base),
            hover_format=hover_format,
        ),
    )


def daf_get_mean_total_UMIs_per_metacell_vector(  # pylint: disable=invalid-name
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the mean total UMIs per metacell of each of the ``entries`` of the ``daf`` ``axis`` (by default, the blocks). If
    left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_mean_total_UMIs_per_metacell_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_mean_total_UMIs_per_metacell_vector(
            daf, **_given(axis=axis, entries=_to_julia_array(entries), via=_to_julia_array(via))
        )
    )


def daf_fill_mean_total_UMIs_per_cell(  # pylint: disable=invalid-name
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the mean total UMIs per cell of each of the ``entries`` of the ``daf`` ``axis``, shown as a
    count, and name the entities after the ``entries``. If left out, the ``entries`` are the names the sinks hold, or
    else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_mean_total_UMIs_per_cell!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_mean_total_UMIs_per_cell_b,
        sinks,
        daf,
        **_given(
            axis=axis,
            entries=_to_julia_array(entries),
            via=_to_julia_array(via),
            title=title,
            show_legend=show_legend,
            log_base=_to_julia(log_base),
            hover_format=hover_format,
        ),
    )


def daf_get_mean_total_UMIs_per_cell_vector(  # pylint: disable=invalid-name
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the mean total UMIs per cell of each of the ``entries`` of the ``daf`` ``axis``. If left out, the ``entries``
    are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_mean_total_UMIs_per_cell_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_mean_total_UMIs_per_cell_vector(
            daf, **_given(axis=axis, entries=_to_julia_array(entries), via=_to_julia_array(via))
        )
    )


# Pooled UMIs.


def daf_fill_pooled_UMIs(  # pylint: disable=invalid-name
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    pooled_axis: str | DefaultValue = DEFAULT,
    pooled_entries: Entries | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
    log_base: LogBase | None | DefaultValue = DEFAULT,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the UMIs of each of the ``entries`` of the ``daf`` genes, pooled over the ``pooled_entries``
    of the ``pooled_axis`` (by default, all the metacells), shown as a count, and name the entities after the
    ``entries``. If left out, the ``entries`` are the names the sinks hold, or else the whole axis, and the
    ``pooled_entries`` are the whole pooled axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_pooled_UMIs!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_pooled_UMIs_b,
        sinks,
        daf,
        **_given(
            pooled_axis=pooled_axis,
            pooled_entries=_to_julia_array(pooled_entries),
            entries=_to_julia_array(entries),
            title=title,
            show_legend=show_legend,
            log_base=_to_julia(log_base),
            hover_format=hover_format,
        ),
    )


def daf_get_pooled_UMIs_vector(  # pylint: disable=invalid-name
    daf: DafReader,
    *,
    pooled_axis: str | DefaultValue = DEFAULT,
    pooled_entries: Entries | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the UMIs of each of the ``entries`` of the ``daf`` genes, pooled over the ``pooled_entries`` of the
    ``pooled_axis`` (by default, all the metacells). If left out, the ``entries`` are the whole axis, and the
    ``pooled_entries`` are the whole pooled axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_pooled_UMIs_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_pooled_UMIs_vector(
            daf,
            **_given(
                pooled_axis=pooled_axis,
                pooled_entries=_to_julia_array(pooled_entries),
                entries=_to_julia_array(entries),
            ),
        )
    )


def daf_fill_pooled_fraction(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    pooled_axis: str | DefaultValue = DEFAULT,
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
    Fill the ``sinks`` with the expression level of each of the ``entries`` of the ``daf`` genes, pooled over the
    ``pooled_entries`` of the ``pooled_axis`` (by default, all the metacells), shown as an expression level, and name
    the entities after the ``entries``. If left out, the ``entries`` are the names the sinks hold, or else the whole
    axis, and the ``pooled_entries`` are the whole pooled axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_pooled_fraction!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_pooled_fraction_b,
        sinks,
        daf,
        **_given(
            pooled_axis=pooled_axis,
            pooled_entries=_to_julia_array(pooled_entries),
            entries=_to_julia_array(entries),
            gene_fraction_regularization=gene_fraction_regularization,
            percent=percent,
            title=title,
            show_legend=show_legend,
            log_base=_to_julia(log_base),
            hover_format=hover_format,
        ),
    )


def daf_get_pooled_fraction_vector(
    daf: DafReader,
    *,
    pooled_axis: str | DefaultValue = DEFAULT,
    pooled_entries: Entries | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the expression level of each of the ``entries`` of the ``daf`` genes, pooled over the ``pooled_entries`` of the
    ``pooled_axis`` (by default, all the metacells). If left out, the ``entries`` are the whole axis, and the
    ``pooled_entries`` are the whole pooled axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_pooled_fraction_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_pooled_fraction_vector(
            daf,
            **_given(
                pooled_axis=pooled_axis,
                pooled_entries=_to_julia_array(pooled_entries),
                entries=_to_julia_array(entries),
            ),
        )
    )


# Blocks.


def daf_fill_block(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: str | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    colors_axis: str | DefaultValue = DEFAULT,
    empty_color: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the block of each of the ``entries`` of the ``daf`` ``axis``, each block in its own color,
    and name the entities after the ``entries``. If left out, the ``entries`` are the names the sinks hold, or else the
    whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_block!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_block_b,
        sinks,
        daf,
        **_given(
            axis=axis,
            entries=_to_julia_array(entries),
            via=_to_julia_array(via),
            empty_value=empty_value,
            title=title,
            colors_axis=colors_axis,
            empty_color=empty_color,
            show_legend=show_legend,
        ),
    )


def daf_get_block_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: str | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the block of each of the ``entries`` of the ``daf`` ``axis``. If left out, the ``entries`` are the whole axis.
    See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_block_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_block_vector(
            daf,
            **_given(axis=axis, entries=_to_julia_array(entries), via=_to_julia_array(via), empty_value=empty_value),
        )
    )


def daf_get_block_colors(
    daf: DafReader, *, empty_value: str | DefaultValue = DEFAULT, empty_color: str | None | DefaultValue = DEFAULT
) -> Palette:
    """
    Get the palette of the ``daf`` ``block`` axis, with an additional ``empty_color`` for the ``empty_value`` of entries
    with no block (see :py:func:`daf_get_category_colors`). See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_block_colors>`
    for details.
    """
    colors = jl.MetacellsGraphs.daf_get_block_colors(daf, **_given(empty_value=empty_value, empty_color=empty_color))
    return _python_struct(colors, Palette)


# Global flow order.


def daf_fill_global_flow_order(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    type_property: str | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the global flow order of the type of each of the ``entries`` of the ``daf`` ``axis``, and
    name the entities after the ``entries``. The flow order only arranges the entries, so it adds no hover line. If left
    out, the ``entries`` are the names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_global_flow_order!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_global_flow_order_b,
        sinks,
        daf,
        **_given(
            axis=axis,
            entries=_to_julia_array(entries),
            type_property=type_property,
            empty_value=empty_value,
        ),
    )


def daf_get_global_flow_order_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    type_property: str | DefaultValue = DEFAULT,
    empty_value: float | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the global flow order of the type of each of the ``entries`` of the ``daf`` ``axis``. If left out, the
    ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_global_flow_order_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_global_flow_order_vector(
            daf,
            **_given(axis=axis, entries=_to_julia_array(entries), type_property=type_property, empty_value=empty_value),
        )
    )


# Types.


def daf_fill_type(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    type_property: str | DefaultValue = DEFAULT,
    empty_value: str | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    colors_axis: str | DefaultValue = DEFAULT,
    empty_color: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the ``type_property`` (by default, :py:func:`daf_get_default_type`) of each of the
    ``entries`` of the ``daf`` ``axis``, colored by the palette of the ``colors_axis`` (by default, the
    ``type_property``), and name the entities after the ``entries``. If left out, the ``entries`` are the names the
    sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_type!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_type_b,
        sinks,
        daf,
        **_given(
            axis=axis,
            entries=_to_julia_array(entries),
            via=_to_julia_array(via),
            type_property=type_property,
            empty_value=empty_value,
            title=title,
            colors_axis=colors_axis,
            empty_color=empty_color,
            show_legend=show_legend,
        ),
    )


def daf_get_type_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    type_property: str | DefaultValue = DEFAULT,
    empty_value: str | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the ``type_property`` (by default, :py:func:`daf_get_default_type`) of each of the ``entries`` of the ``daf``
    ``axis``. If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_type_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_type_vector(
            daf,
            **_given(
                axis=axis,
                entries=_to_julia_array(entries),
                via=_to_julia_array(via),
                type_property=type_property,
                empty_value=empty_value,
            ),
        )
    )


def daf_get_type_colors(
    daf: DafReader,
    *,
    type_property: str | DefaultValue = DEFAULT,
    empty_value: str | DefaultValue = DEFAULT,
    empty_color: str | None | DefaultValue = DEFAULT,
) -> Palette:
    """
    Get the palette of the ``daf`` ``type_property`` axis (by default, :py:func:`daf_get_default_type`), the ``color``
    of each type, with an additional ``empty_color`` for the ``empty_value`` of entries with no type. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_type_colors>`
    for details.
    """
    colors = jl.MetacellsGraphs.daf_get_type_colors(
        daf, **_given(type_property=type_property, empty_value=empty_value, empty_color=empty_color)
    )
    return _python_struct(colors, Palette)


def daf_get_default_type(daf: DafReader) -> str:
    """
    Get the default type of a ``daf`` repository: its ``String`` scalar ``default_type``, or else ``"type"``. It is the
    default ``type_property`` of the type data sources. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_default_type>`
    for details.
    """
    return str(jl.MetacellsGraphs.daf_get_default_type(daf))


def daf_get_type_axes(daf: DafReader, *, axis: str) -> list[str]:
    """
    Get the names of the type axes of the entries of the ``daf`` ``axis``, sorted by name. An axis ``X`` is a type axis
    if the ``daf`` has a ``Bool`` scalar ``X_is_type`` which is true. The default type axis (see
    :py:func:`daf_get_default_type`) is a type axis without such a scalar, unless its scalar is false. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_type_axes>`
    for details.
    """
    return [str(name) for name in jl.MetacellsGraphs.daf_get_type_axes(daf, axis=axis)]


def daf_get_type_group_axes(daf: DafReader, *, type_axis: str) -> list[str]:
    """
    Get the names of the axes which group the types of the ``daf`` ``type_axis``, sorted by name. An axis ``Y`` groups
    types if the ``daf`` has a ``Bool`` scalar ``Y_is_type_group`` which is true. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_type_group_axes>`
    for details.
    """
    return [str(name) for name in jl.MetacellsGraphs.daf_get_type_group_axes(daf, type_axis=type_axis)]


def daf_get_focused_type_vector(
    daf: DafReader,
    *,
    axis: str,
    type_axis: str,
    group_axis: str,
    group: str,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: str | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the type of each of the ``entries`` of the ``daf`` ``axis``, focused on one ``group`` of the ``group_axis``: an
    entry whose type is in the ``group`` gets its type, and any other entry gets the group of its type. If left out, the
    ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_focused_type_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_focused_type_vector(
            daf,
            axis=axis,
            type_axis=type_axis,
            group_axis=group_axis,
            group=group,
            **_given(entries=_to_julia_array(entries), via=_to_julia_array(via), empty_value=empty_value),
        )
    )


def daf_get_focused_type_colors(
    daf: DafReader,
    *,
    type_axis: str,
    group_axis: str,
    group: str,
    color_other_groups: bool | DefaultValue = DEFAULT,
    empty_value: str | DefaultValue = DEFAULT,
    empty_color: str | None | DefaultValue = DEFAULT,
) -> Palette:
    """
    Get the palette of the values of :py:func:`daf_get_focused_type_vector`: the types of the ``group`` in their colors,
    and the other groups grey, or with ``color_other_groups`` in their own colors. It is a
    ``CombinedCategoricalPalette`` of the other groups' palette, then the types' palette, then the ``empty_color`` of
    the ``empty_value`` (if any). See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_focused_type_colors>`
    for details.
    """
    colors = jl.MetacellsGraphs.daf_get_focused_type_colors(
        daf,
        type_axis=type_axis,
        group_axis=group_axis,
        group=group,
        **_given(color_other_groups=color_other_groups, empty_value=empty_value, empty_color=empty_color),
    )
    return _python_struct(colors, Palette)


def daf_fill_focused_type(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str,
    type_axis: str,
    group_axis: str,
    group: str,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    empty_value: str | DefaultValue = DEFAULT,
    color_other_groups: bool | DefaultValue = DEFAULT,
    empty_color: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the type of each of the ``entries`` of the ``daf`` ``axis``, focused on one ``group`` (see
    :py:func:`daf_get_focused_type_vector`), shown using the palette of :py:func:`daf_get_focused_type_colors`, and name
    the entities after the ``entries``. If left out, the ``entries`` are the names the sinks hold, or else the whole
    axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_focused_type!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_focused_type_b,
        sinks,
        daf,
        axis=axis,
        type_axis=type_axis,
        group_axis=group_axis,
        group=group,
        **_given(
            entries=_to_julia_array(entries),
            via=_to_julia_array(via),
            title=title,
            empty_value=empty_value,
            color_other_groups=color_other_groups,
            empty_color=empty_color,
            show_legend=show_legend,
        ),
    )


# Categories.


def put_category_configuration(
    sinks: Sinks,
    palette: Palette | Mapping[str, str],
    *,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Show the values of a category (e.g. types or blocks) of the ``sinks`` using the ``palette``, named by the
    ``title``. The ``palette`` is a ``Palette``, or a mapping of each category to its color (a ``CategoricalPalette``).
    See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.put_category_configuration!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.put_category_configuration_b,
        sinks,
        _palette(palette),
        **_given(title=title, show_legend=show_legend),
    )


# The ``Palette`` of a category put: a ``Palette`` as it is, or a mapping of each category to its color as a
# ``CategoricalPalette``. It goes to Julia by its wire message, as the bridge sends a struct.
def _palette(palette: Palette | Mapping[str, str]) -> Palette:
    if isinstance(palette, Palette):
        return palette
    if isinstance(palette, Mapping):
        return CategoricalPalette(categories=list(palette.keys()), colors=list(palette.values()))
    raise TypeError(f"expected a Palette or a mapping of categories to colors, got {type(palette).__name__}")


def daf_get_category_colors(
    daf: DafReader,
    *,
    axis: str,
    empty_value: str | DefaultValue = DEFAULT,
    empty_color: str | None | DefaultValue = DEFAULT,
) -> Palette:
    """
    Get the palette mapping each entry of the ``daf`` ``axis`` of a category to its color (its ``color`` if the axis
    has one, or a computed one otherwise), with an additional ``empty_color`` for the ``empty_value`` of entries with no
    value. With a ``color`` vector it is a ``CategoricalPalette``, and otherwise a ``ComputedCategoricalPalette``, whose
    colors are computed when the graph is drawn. For an ``empty_value`` other than ``""`` it is a
    ``CombinedCategoricalPalette``. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_category_colors>`
    for details.
    """
    colors = jl.MetacellsGraphs.daf_get_category_colors(
        daf, axis=axis, **_given(empty_value=empty_value, empty_color=empty_color)
    )
    return _python_struct(colors, Palette)


def daf_get_category_vector(
    daf: DafReader,
    *,
    axis: str,
    property: str,  # pylint: disable=redefined-builtin
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: str | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the category ``property`` (e.g. the type) of each of the ``entries`` of the ``daf`` ``axis``. If left out, the
    ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_category_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_category_vector(
            daf,
            axis=axis,
            property=property,
            **_given(entries=_to_julia_array(entries), via=_to_julia_array(via), empty_value=empty_value),
        )
    )


def daf_fill_category(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str,
    property: str,  # pylint: disable=redefined-builtin
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    empty_value: str | DefaultValue = DEFAULT,
    colors_axis: str | DefaultValue = DEFAULT,
    empty_color: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the category ``property`` of each of the ``entries`` of the ``daf`` ``axis``, shown by
    :py:func:`put_category_configuration` using the palette of the ``colors_axis`` (by default, the axis named after the
    ``property``), and name the entities after the ``entries``. If left out, the ``entries`` are the names the sinks
    hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_category!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_category_b,
        sinks,
        daf,
        axis=axis,
        property=property,
        **_given(
            entries=_to_julia_array(entries),
            via=_to_julia_array(via),
            title=title,
            empty_value=empty_value,
            colors_axis=colors_axis,
            empty_color=empty_color,
            show_legend=show_legend,
        ),
    )


def put_category_values(
    sinks: VectorDataSinks,
    value_per_entry: StringsVector,
    name_per_entry: StringsVector,
    palette: Palette | Mapping[str, str],
    *,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Put the category ``value_per_entry`` into the ``sinks``, shown by :py:func:`put_category_configuration` using the
    ``palette`` (a ``Palette``, or a mapping of each category to its color), and name the entities after the
    ``name_per_entry``. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.put_category_values!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.put_category_values_b,
        sinks,
        _to_julia(value_per_entry),
        _to_julia(name_per_entry),
        _palette(palette),
        **_given(title=title, show_legend=show_legend),
    )


# Booleans.


def put_boolean_configuration(
    sinks: Sinks, *, title: str | None | DefaultValue = DEFAULT, show_legend: bool | DefaultValue = DEFAULT
) -> None:
    """
    Show Boolean *string* values: ``true`` in black and ``false`` in light grey, named by the ``title``. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.put_boolean_configuration!>`
    for details.
    """
    _julia_call(jl.MetacellsGraphs.put_boolean_configuration_b, sinks, **_given(title=title, show_legend=show_legend))


def daf_get_boolean_vector(
    daf: DafReader,
    *,
    axis: str,
    property: str,  # pylint: disable=redefined-builtin
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get the Boolean ``property`` of each of the ``entries`` of the ``daf`` ``axis``. This can be shown as colors, or
    used as a mask. If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_boolean_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_boolean_vector(
            daf,
            axis=axis,
            property=property,
            **_given(entries=_to_julia_array(entries), via=_to_julia_array(via), empty_value=empty_value),
        )
    )


def daf_fill_boolean(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str,
    property: str,  # pylint: disable=redefined-builtin
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with the Boolean ``property`` of each of the ``entries`` of the ``daf`` ``axis``, shown by
    :py:func:`put_boolean_configuration`, and name the entities after the ``entries``. If left out, the ``entries`` are
    the names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_boolean!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_boolean_b,
        sinks,
        daf,
        axis=axis,
        property=property,
        **_given(
            entries=_to_julia_array(entries),
            via=_to_julia_array(via),
            title=title,
            empty_value=empty_value,
            show_legend=show_legend,
        ),
    )


def put_boolean_values(
    sinks: VectorDataSinks,
    value_per_entry: BoolsVector,
    name_per_entry: StringsVector | None,
    *,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Put the Boolean ``value_per_entry`` into the ``sinks``, shown by :py:func:`put_boolean_configuration`, and name the
    entities after the ``name_per_entry`` (if given). See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.put_boolean_values!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.put_boolean_values_b,
        sinks,
        _to_julia(value_per_entry),
        _to_julia(name_per_entry),
        **_given(title=title, show_legend=show_legend),
    )


# Gene flags.


def daf_fill_is_lateral(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with whether each gene is lateral. If left out, the ``entries`` are the names the sinks hold, or
    else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_is_lateral!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_is_lateral_b,
        sinks,
        daf,
        **_property_fill_given(axis, entries, via, empty_value, title, show_legend),
    )


def daf_get_is_lateral_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get whether each gene is lateral. If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_lateral_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_lateral_vector(daf, **_property_get_given(axis, entries, via, empty_value))
    )


def daf_fill_is_marker(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with whether each gene is a marker gene. If left out, the ``entries`` are the names the sinks
    hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_is_marker!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_is_marker_b,
        sinks,
        daf,
        **_property_fill_given(axis, entries, via, empty_value, title, show_legend),
    )


def daf_get_is_marker_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get whether each gene is a marker gene. If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_marker_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_marker_vector(daf, **_property_get_given(axis, entries, via, empty_value))
    )


def daf_get_is_pertinent_marker_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get whether each gene is a pertinent marker gene: a marker gene which isn't lateral. If left out, the ``entries``
    are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_pertinent_marker_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_pertinent_marker_vector(
            daf, **_property_get_given(axis, entries, via, empty_value)
        )
    )


def daf_fill_is_transcription_factor(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with whether each gene is a transcription factor (binds to DNA). If left out, the ``entries`` are
    the names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_is_transcription_factor!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_is_transcription_factor_b,
        sinks,
        daf,
        **_property_fill_given(axis, entries, via, empty_value, title, show_legend),
    )


def daf_get_is_transcription_factor_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get whether each gene is a transcription factor. If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_transcription_factor_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_transcription_factor_vector(
            daf, **_property_get_given(axis, entries, via, empty_value)
        )
    )


def daf_fill_is_regulator(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with whether each gene regulates the expression of other genes. If left out, the ``entries`` are
    the names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_is_regulator!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_is_regulator_b,
        sinks,
        daf,
        **_property_fill_given(axis, entries, via, empty_value, title, show_legend),
    )


def daf_get_is_regulator_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get whether each gene regulates the expression of other genes. If left out, the ``entries`` are the whole axis. See
    the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_regulator_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_regulator_vector(daf, **_property_get_given(axis, entries, via, empty_value))
    )


def daf_fill_is_forbidden(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with whether each gene is forbidden. If left out, the ``entries`` are the names the sinks hold,
    or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_is_forbidden!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_is_forbidden_b,
        sinks,
        daf,
        **_property_fill_given(axis, entries, via, empty_value, title, show_legend),
    )


def daf_get_is_forbidden_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get whether each gene is forbidden. If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_forbidden_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_forbidden_vector(daf, **_property_get_given(axis, entries, via, empty_value))
    )


def daf_fill_is_skeleton(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with whether each gene is a skeleton gene. If left out, the ``entries`` are the names the sinks
    hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_is_skeleton!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_is_skeleton_b,
        sinks,
        daf,
        **_property_fill_given(axis, entries, via, empty_value, title, show_legend),
    )


def daf_get_is_skeleton_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get whether each gene is a skeleton gene. If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_skeleton_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_skeleton_vector(daf, **_property_get_given(axis, entries, via, empty_value))
    )


def daf_fill_is_correlated_with_skeleton(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with whether each gene is correlated with some skeleton gene. If left out, the ``entries`` are
    the names the sinks hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_is_correlated_with_skeleton!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_is_correlated_with_skeleton_b,
        sinks,
        daf,
        **_property_fill_given(axis, entries, via, empty_value, title, show_legend),
    )


def daf_get_is_correlated_with_skeleton_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get whether each gene is correlated with some skeleton gene. If left out, the ``entries`` are the whole axis. See
    the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_correlated_with_skeleton_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_correlated_with_skeleton_vector(
            daf, **_property_get_given(axis, entries, via, empty_value)
        )
    )


def daf_fill_is_mitochondrial(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with whether each gene is mitochondrial. If left out, the ``entries`` are the names the sinks
    hold, or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_is_mitochondrial!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_is_mitochondrial_b,
        sinks,
        daf,
        **_property_fill_given(axis, entries, via, empty_value, title, show_legend),
    )


def daf_get_is_mitochondrial_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get whether each gene is mitochondrial. If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_mitochondrial_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_mitochondrial_vector(daf, **_property_get_given(axis, entries, via, empty_value))
    )


def daf_fill_is_ribosomal(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with whether each gene is ribosomal. If left out, the ``entries`` are the names the sinks hold,
    or else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_is_ribosomal!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_is_ribosomal_b,
        sinks,
        daf,
        **_property_fill_given(axis, entries, via, empty_value, title, show_legend),
    )


def daf_get_is_ribosomal_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get whether each gene is ribosomal. If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_ribosomal_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_ribosomal_vector(daf, **_property_get_given(axis, entries, via, empty_value))
    )


def daf_fill_is_excluded(
    sinks: VectorDataSinks,
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
    title: str | None | DefaultValue = DEFAULT,
    show_legend: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Fill the ``sinks`` with whether each gene is excluded. If left out, the ``entries`` are the names the sinks hold, or
    else the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_fill_is_excluded!>`
    for details.
    """
    _julia_call(
        jl.MetacellsGraphs.daf_fill_is_excluded_b,
        sinks,
        daf,
        **_property_fill_given(axis, entries, via, empty_value, title, show_legend),
    )


def daf_get_is_excluded_vector(
    daf: DafReader,
    *,
    axis: str | DefaultValue = DEFAULT,
    entries: Entries | DefaultValue = DEFAULT,
    via: Via | None | DefaultValue = DEFAULT,
    empty_value: bool | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Get whether each gene is excluded. If left out, the ``entries`` are the whole axis. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_is_excluded_vector>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_is_excluded_vector(daf, **_property_get_given(axis, entries, via, empty_value))
    )


# The keywords given to a per-property fill, as passed to Julia.
def _property_fill_given(  # pylint: disable=too-many-positional-arguments
    axis: str | DefaultValue,
    entries: Entries | DefaultValue,
    via: Via | None | DefaultValue,
    empty_value: bool | float | DefaultValue,
    title: str | None | DefaultValue,
    show_legend: bool | DefaultValue,
    *,
    hover_format: HoverFormat | None | DefaultValue = DEFAULT,
) -> Mapping[str, Any]:
    return _given(
        axis=axis,
        entries=_to_julia_array(entries),
        via=_to_julia_array(via),
        empty_value=empty_value,
        title=title,
        show_legend=show_legend,
        hover_format=hover_format,
    )


# The keywords given to a per-property get, as passed to Julia.
def _property_get_given(
    axis: str | DefaultValue,
    entries: Entries | DefaultValue,
    via: Via | None | DefaultValue,
    empty_value: bool | float | DefaultValue,
) -> Mapping[str, Any]:
    return _given(axis=axis, entries=_to_julia_array(entries), via=_to_julia_array(via), empty_value=empty_value)


# Low level queries.


def daf_get_vector_query(
    daf: DafReader, *, query: str, entries: StringsVector | BoolsVector | DefaultValue = DEFAULT
) -> np.ndarray:
    """
    Execute a vector ``query`` on a ``daf`` repository, for the ``entries`` of its result (their names, or a Boolean
    per entry). If left out, the entries are the whole result. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_vector_query>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_vector_query(daf, query=query, **_given(entries=_to_julia_array(entries)))
    )


def daf_get_matrix_query(
    daf: DafReader,
    *,
    query: str,
    row_entries: StringsVector | BoolsVector | DefaultValue = DEFAULT,
    column_entries: StringsVector | BoolsVector | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Execute a matrix ``query`` on a ``daf`` repository, for the ``row_entries`` and ``column_entries`` of its result
    (their names, or a Boolean per entry). If left out, the row entries are all the rows of the result, and the column
    entries are all the columns of the result. See the Julia
    :jl:`documentation <data_sources.html#MetacellsGraphs.DataSources.daf_get_matrix_query>`
    for details.
    """
    return _from_julia_array(
        jl.MetacellsGraphs.daf_get_matrix_query(
            daf,
            query=query,
            **_given(row_entries=_to_julia_array(row_entries), column_entries=_to_julia_array(column_entries)),
        )
    )
