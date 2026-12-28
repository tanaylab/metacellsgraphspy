"""
Make the calls of a typical session (for internal use).

The Julia package ``MetacellsGraphsPy`` runs this while it is precompiled, so the code these calls compile is cached,
and a session does not compile it again. It is not part of the API, so the package does not import it.
"""

import os
from tempfile import TemporaryDirectory

import dafpy as dp
import numpy as np
import pandas as pd
from anndata import AnnData  # type: ignore

from .anndata_data_sources import ad_embed_type_colors
from .anndata_data_sources import ad_fill_gene_expression
from .anndata_data_sources import ad_fill_is_excluded
from .anndata_data_sources import ad_fill_is_marker
from .anndata_data_sources import ad_fill_pooled_UMIs
from .anndata_data_sources import ad_fill_total_UMIs
from .anndata_data_sources import ad_fill_umap
from .anndata_data_sources import ad_get_is_pertinent_marker_vector
from .anndata_data_sources import ad_get_top_marker_gene_indices
from .anndata_graphs import ad_add_gene_gene_default_colors
from .anndata_graphs import ad_add_gene_gene_default_sizes
from .anndata_graphs import ad_add_genes_heatmap_default_columns_annotations
from .anndata_graphs import ad_add_genes_heatmap_default_rows_annotations
from .anndata_graphs import ad_differential_expression_graph
from .anndata_graphs import ad_gene_gene_graph
from .anndata_graphs import ad_genes_heatmap_graph
from .data_sources import daf_fill_block
from .data_sources import daf_fill_boolean
from .data_sources import daf_fill_focused_type
from .data_sources import daf_fill_gene_expression
from .data_sources import daf_fill_global_flow_order
from .data_sources import daf_fill_is_marker
from .data_sources import daf_fill_mean_cells_per_metacell
from .data_sources import daf_fill_mean_total_UMIs_per_cell
from .data_sources import daf_fill_mean_total_UMIs_per_metacell
from .data_sources import daf_fill_n_metacells
from .data_sources import daf_fill_pooled_UMIs
from .data_sources import daf_fill_total_UMIs
from .data_sources import daf_fill_umap
from .data_sources import daf_get_differential_expression_report
from .data_sources import daf_get_is_in_categories_vector
from .data_sources import daf_get_is_in_environment_vector
from .data_sources import daf_get_is_in_neighborhood_vector
from .data_sources import daf_get_is_marker_vector
from .data_sources import daf_get_is_pertinent_marker_vector
from .data_sources import daf_get_pertinent_marker_gene_indices
from .data_sources import daf_get_skeleton_gene_indices
from .data_sources import daf_get_top_marker_gene_indices
from .data_sources import daf_get_type_axes
from .data_sources import daf_get_type_group_axes
from .heatmap_graphs import add_genes_heatmap_default_columns_annotations
from .heatmap_graphs import add_genes_heatmap_default_rows_annotations
from .heatmap_graphs import genes_heatmap_graph
from .julia_import import jl
from .scatter_graphs import add_differential_expression_default_sizes
from .scatter_graphs import add_gene_gene_default_colors
from .scatter_graphs import add_gene_gene_default_sizes
from .scatter_graphs import differential_expression_graph
from .scatter_graphs import gene_gene_graph

__all__ = ["run_workload"]


def run_workload() -> None:
    """
    Make the calls of a typical session, making each graph from a small fixed ``daf`` chain and ``AnnData``, filling it
    by each data source a notebook offers, and showing it (for internal use).
    """
    with TemporaryDirectory() as directory:
        _run_daf_workload(directory)
        _run_anndata_workload(directory)


def _run_daf_workload(directory: str) -> None:
    # The same calls as ``MetacellsGraphs``' own workload, on the same repositories, opened as a notebook opens them.
    jl.MetacellsGraphs.Workloads.write_workload_daf(directory)
    daf = dp.complete_daf(os.path.join(directory, "top"))

    for axis in ("metacell", "block"):
        points = gene_gene_graph(daf, axis=axis, x_gene="A", y_gene="B")
        add_gene_gene_default_colors(points, daf, axis=axis)
        add_gene_gene_default_sizes(points, daf, axis=axis)
        daf_fill_total_UMIs(points.points_entities(), daf, axis=axis)
        daf_fill_mean_total_UMIs_per_cell(points.points_entities(), daf, axis=axis)
        daf_fill_gene_expression(points.points_entities(), daf, axis=axis, gene="C")
        daf_fill_global_flow_order(points.points_entities(), daf, axis=axis)
        _ = points.compile()

        daf_get_differential_expression_report(daf, axis=axis, x_entries=[1], y_entries=[2])
        daf_get_is_marker_vector(daf)
        daf_get_is_pertinent_marker_vector(daf)
        points = differential_expression_graph(
            daf, axis=axis, x_entries=[1], y_entries=[2], genes=daf_get_pertinent_marker_gene_indices(daf)
        )
        add_differential_expression_default_sizes(points)
        _ = points.compile()
        points = differential_expression_graph(daf, axis=axis, x_entries=[1], y_entries=[2])
        daf_fill_pooled_UMIs(points.points_sizes_vector_fields(), daf, pooled_axis=axis, pooled_entries=[1, 2])
        _ = points.compile()

        for heatmap in (
            genes_heatmap_graph(daf, axis=axis),
            genes_heatmap_graph(
                daf,
                axis=axis,
                genes=daf_get_top_marker_gene_indices(daf, markers_count=3),
                entries=daf_get_is_in_neighborhood_vector(daf, axis=axis, block="B1")
                | daf_get_is_in_categories_vector(daf, axis=axis, property="type", categories=["T2"]),
            ),
        ):
            add_genes_heatmap_default_rows_annotations(heatmap, daf)
            add_genes_heatmap_default_columns_annotations(heatmap, daf, axis=axis)
            daf_fill_is_marker(heatmap.rows_annotations_colors_vector_fields(index=heatmap.add_rows_annotation()), daf)
            _ = heatmap.compile()

    points = gene_gene_graph(daf, axis="metacell", x_gene="A", y_gene="B")
    daf_fill_block(points.points_colors_vector_fields(), daf, axis="metacell")
    daf_fill_boolean(points.points_entities(), daf, axis="metacell", property="is_doublet")
    daf_fill_umap(points.points_entities(), daf, axis="metacell", coordinate="x")
    daf_get_is_in_environment_vector(daf, axis="metacell", block="B1")
    daf_get_skeleton_gene_indices(daf)
    daf_get_type_axes(daf, axis="metacell")
    daf_get_type_group_axes(daf, type_axis="type")
    _ = points.compile()

    points = gene_gene_graph(daf, axis="metacell", x_gene="A", y_gene="B")
    daf_fill_focused_type(
        points.points_colors_vector_fields(), daf, axis="metacell", type_axis="type", group_axis="system", group="S1"
    )
    _ = points.compile()

    points = gene_gene_graph(daf, axis="block", x_gene="A", y_gene="B")
    daf_fill_n_metacells(points.points_sizes_vector_fields(), daf, axis="block")
    daf_fill_mean_cells_per_metacell(points.points_entities(), daf, axis="block")
    daf_fill_mean_total_UMIs_per_metacell(points.points_entities(), daf, axis="block")
    _ = points.compile()


def _run_anndata_workload(directory: str) -> None:
    # A metacells ``AnnData`` in the Python metacells layout, with no marker rank, so the heatmap computes it.
    adata = AnnData(
        X=np.array(
            [[0.1, 0.4, 0.0, 0.2], [0.2, 0.3, 0.1, 0.2], [0.3, 0.2, 0.0, 0.2], [0.4, 0.1, 0.1, 0.2]], dtype="float32"
        ),
        obs=pd.DataFrame(
            {
                "cell_type": pd.Categorical(["T1", "T1", "T2", None]),
                "total_umis": np.array([100, 200, 300, 400], dtype="float32"),
                "grouped": np.array([10, 20, 30, 40], dtype="int32"),
                "x": np.array([0, 1, 2, 3], dtype="float32"),
                "y": np.array([3, 2, 1, 0], dtype="float32"),
            },
            index=["M1", "M2", "M3", "M4"],
        ),
        var=pd.DataFrame(
            {
                "lateral_gene": [False, True, False, False],
                "excluded_gene": [False, False, False, True],
                "marker_gene": [True, True, True, False],
            },
            index=["A", "B", "C", "D"],
        ),
    )
    type_colors_csv = os.path.join(directory, "type_colors.csv")
    with open(type_colors_csv, "w", encoding="utf8") as file:
        file.write("type,color\nT1,red\nT2,blue\n")
    ad_embed_type_colors(adata, type_colors_csv, "cell_type")
    adata.uns["default_type"] = "cell_type"

    points = ad_gene_gene_graph(adata, x_gene="A", y_gene="B")
    ad_add_gene_gene_default_colors(points, adata)
    ad_add_gene_gene_default_sizes(points, adata)
    ad_fill_total_UMIs(points.points_entities(), adata)
    ad_fill_gene_expression(points.points_entities(), adata, gene="C")
    ad_fill_umap(points.points_entities(), adata, coordinate="x")
    _ = points.compile()

    points = ad_differential_expression_graph(
        adata, x_entries=["M1", "M2"], y_entries=["M3", "M4"], genes=ad_get_is_pertinent_marker_vector(adata)
    )
    _ = points.compile()
    points = ad_differential_expression_graph(adata, x_entries=["M1", "M2"], y_entries=["M3", "M4"])
    ad_fill_pooled_UMIs(points.points_sizes_vector_fields(), adata, pooled_entries=["M1", "M2", "M3", "M4"])
    _ = points.compile()

    for heatmap in (
        ad_genes_heatmap_graph(adata),
        ad_genes_heatmap_graph(adata, genes=ad_get_top_marker_gene_indices(adata, markers_count=2)),
    ):
        ad_add_genes_heatmap_default_rows_annotations(heatmap, adata)
        ad_add_genes_heatmap_default_columns_annotations(heatmap, adata)
        annotation = heatmap.rows_annotations_colors_vector_fields(index=heatmap.add_rows_annotation())
        ad_fill_is_marker(annotation, adata)
        annotation = heatmap.rows_annotations_colors_vector_fields(index=heatmap.add_rows_annotation())
        ad_fill_is_excluded(annotation, adata)
        _ = heatmap.compile()
