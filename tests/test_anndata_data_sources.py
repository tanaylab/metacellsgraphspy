"""
Test the ``AnnData`` data sources.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp  # type: ignore
import somegraphspy as sg
from anndata import AnnData  # type: ignore

import metacellsgraphspy as mg
from metacellsgraphspy.anndata_data_sources import _MEMOIZED_COUNT
from metacellsgraphspy.anndata_data_sources import _RESULT_OF_KEY

from .test_data_sources import _hover_texts
from .test_data_sources import _list


def _test_adata() -> AnnData:
    """
    Metacells with fractions of two genes, a type for all but one of them, a UMAP, total UMIs and numbers of cells, and
    the gene flags.
    """
    adata = AnnData(
        X=np.array([[0.1, 0.3], [0.2, 0.2], [0.3, 0.1]], dtype="float32"),
        obs=pd.DataFrame(
            {
                "cell_type": pd.Categorical(["T1", None, "T2"]),
                "x": [0.0, 1.0, 2.0],
                "y": [5.0, 4.0, 3.0],
                "total_umis": [100.0, 200.0, 300.0],
                "grouped": [10, 20, 30],
            },
            index=["M1", "M2", "M3"],
        ),
        var=pd.DataFrame(
            {"lateral_gene": [True, False], "excluded_gene": [False, False], "marker_gene": [True, True]},
            index=["A", "B"],
        ),
    )
    return adata


def _type_colors_csv(tmp_path: Path) -> str:
    """
    A type colors file listing a type nothing has, in an order which isn't sorted.
    """
    path = tmp_path / "type_colors.csv"
    path.write_text('"cell_type","color"\n"T2","#00ff00"\n"T1","#ff0000"\n"T3","#0000ff"\n')
    return str(path)


def test_ad_get_gene_expression_vector() -> None:
    """
    The vector is the gene's column of ``X``, for the entries.
    """
    adata = _test_adata()
    assert _list(mg.ad_get_gene_expression_vector(adata, gene="B")) == [
        np.float32(0.3),
        np.float32(0.2),
        np.float32(0.1),
    ]
    assert _list(mg.ad_get_gene_expression_vector(adata, gene="A", entries=["M3", "M1"])) == [
        np.float32(0.3),
        np.float32(0.1),
    ]
    assert _list(mg.ad_get_gene_expression_vector(adata, gene="A", entries=[2])) == [np.float32(0.2)]


def test_ad_get_gene_expression_vector_of_sparse() -> None:
    """
    A sparse ``X`` gives the same vector as a dense one.
    """
    adata = _test_adata()
    adata.X = sp.csr_matrix(adata.X)
    assert _list(mg.ad_get_gene_expression_vector(adata, gene="B")) == [
        np.float32(0.3),
        np.float32(0.2),
        np.float32(0.1),
    ]


def test_ad_unknown_entries() -> None:
    """
    An entry name which isn't in the ``obs`` is an error.
    """
    with pytest.raises(KeyError, match="M4"):
        mg.ad_get_gene_expression_vector(_test_adata(), gene="A", entries=["M1", "M4"])


def test_ad_masked_entries() -> None:
    """
    A Boolean mask picks the entries, and must cover the whole ``obs``.
    """
    adata = _test_adata()
    assert _list(mg.ad_get_gene_expression_vector(adata, gene="A", entries=np.array([True, False, True]))) == [
        np.float32(0.1),
        np.float32(0.3),
    ]
    with pytest.raises(ValueError, match="mask length: 2"):
        mg.ad_get_gene_expression_vector(adata, gene="A", entries=[True, False])


def test_ad_fill_gene_expression() -> None:
    """
    The gene expression fills an axis the same way as the ``Daf`` data source.
    """
    graph = sg.points_graph()
    mg.ad_fill_gene_expression(graph.x_axis_vector_fields(), _test_adata(), gene="A")
    assert _list(graph.data.x.vector) == [np.float32(0.1), np.float32(0.2), np.float32(0.3)]
    assert _list(_hover_texts(graph.data.points.entities))[0] == "A percent: 10.0% (<sub>10</sub>1.00)"
    assert _list(graph.data.points.entities.names) == ["M1", "M2", "M3"]
    assert graph.configuration.x_axis.title == "A percent"
    assert graph.configuration.x_axis.scale.log_base == sg.LogBase.Log10Base
    assert graph.configuration.x_axis.scale.log_regularization == np.float32(mg.GENE_FRACTION_REGULARIZATION_FOR_GRAPHS)
    assert graph.configuration.x_axis.scale.percent

    graph = sg.points_graph()
    mg.ad_fill_gene_expression(graph.x_axis_vector_fields(), _test_adata(), gene="A", percent=False)
    assert _list(_hover_texts(graph.data.points.entities))[0] == "A fraction: 0.100 (<sub>10</sub>-1.00)"
    assert graph.configuration.x_axis.title == "A fraction"
    assert not graph.configuration.x_axis.scale.percent

    graph = sg.points_graph()
    mg.ad_fill_gene_expression(graph.x_axis_vector_fields(), _test_adata(), gene="A", log_base=sg.LogBase.Log10Base)
    assert graph.configuration.x_axis.scale.log_base == sg.LogBase.Log10Base


def test_ad_get_type_vector() -> None:
    """
    A missing type is the empty string.
    """
    adata = _test_adata()
    assert _list(mg.ad_get_type_vector(adata, type_property="cell_type")) == ["T1", "", "T2"]
    assert _list(mg.ad_get_type_vector(adata, type_property="cell_type", entries=[3, 2])) == ["T2", ""]
    adata.uns["default_type"] = "cell_type"
    assert _list(mg.ad_get_type_vector(adata)) == ["T1", "", "T2"]


def test_ad_embed_type_colors(tmp_path: Path) -> None:
    """
    The colors file becomes the column's categories, in its order, and their colors. A type it lacks is an error, and so
    is a type it repeats.
    """
    adata = _test_adata()
    mg.ad_embed_type_colors(adata, _type_colors_csv(tmp_path), "cell_type")
    assert list(adata.obs["cell_type"].cat.categories) == ["T2", "T1", "T3"]
    assert list(adata.obs["cell_type"].astype(object).fillna("")) == ["T1", "", "T2"]
    assert list(adata.uns["cell_type_colors"]) == ["#00ff00", "#ff0000", "#0000ff"]

    lacking_csv = tmp_path / "lacking.csv"
    lacking_csv.write_text("type,color\nT1,#ff0000\n")
    with pytest.raises(ValueError, match="lacks the cell_type: T2 of the AnnData"):
        mg.ad_embed_type_colors(_test_adata(), str(lacking_csv), "cell_type")

    repeating_csv = tmp_path / "repeating.csv"
    repeating_csv.write_text("type,color\nT1,#ff0000\nT2,#00ff00\nT1,#0000ff\n")
    with pytest.raises(ValueError, match="repeats the types: T1"):
        mg.ad_embed_type_colors(_test_adata(), str(repeating_csv), "cell_type")


def test_ad_get_type_colors(tmp_path: Path) -> None:
    """
    The palette is the colors of the ``uns``, aligned with the categories, and adds a color for the empty type.
    """
    adata = _test_adata()
    with pytest.raises(ValueError, match="the uns has no colors: cell_type_colors"):
        mg.ad_get_type_colors(adata, type_property="cell_type")
    mg.ad_embed_type_colors(adata, _type_colors_csv(tmp_path), "cell_type")
    assert list(mg.ad_get_type_colors(adata, type_property="cell_type").items()) == [
        ("T2", "#00ff00"),
        ("T1", "#ff0000"),
        ("T3", "#0000ff"),
        ("", sg.EMPTY_CATEGORY_COLOR),
    ]
    assert mg.ad_get_type_colors(adata, type_property="cell_type", empty_color="grey")[""] == "grey"
    assert "" not in mg.ad_get_type_colors(adata, type_property="cell_type", empty_color=None)

    adata.uns["cell_type_colors"] = ["#00ff00", "#ff0000"]
    with pytest.raises(ValueError, match="has: 2 colors for the: 3 categories of the obs column: cell_type"):
        mg.ad_get_type_colors(adata, type_property="cell_type")

    adata.obs["cell_type"] = ["T1", "", "T2"]
    with pytest.raises(ValueError, match="the obs column: cell_type is not categorical"):
        mg.ad_get_type_colors(adata, type_property="cell_type")


def test_ad_fill_type(tmp_path: Path) -> None:
    """
    The types fill the points colors the same way as the ``Daf`` data source. The default type is the
    ``uns["default_type"]``, and it is the default title.
    """
    adata = _test_adata()
    mg.ad_embed_type_colors(adata, _type_colors_csv(tmp_path), "cell_type")
    adata.uns["default_type"] = "cell_type"
    graph = sg.points_graph()
    mg.ad_fill_type(graph.points_colors_vector_fields(), adata)
    assert _list(graph.data.points.colors.vector) == ["T1", "", "T2"]
    assert _list(_hover_texts(graph.data.points.entities)) == ["cell_type: T1", "cell_type: ", "cell_type: T2"]
    assert _list(graph.data.points.entities.names) == ["M1", "M2", "M3"]
    palette = graph.configuration.points.colors.palette
    assert isinstance(palette, sg.CategoricalPalette)
    assert {str(category): str(color) for category, color in zip(palette.categories, palette.colors)} == {
        "T1": "#ff0000",
        "T2": "#00ff00",
        "T3": "#0000ff",
        "": sg.EMPTY_CATEGORY_COLOR,
    }
    assert graph.configuration.points.colors.legend.show
    assert graph.configuration.points.colors.title == "cell_type"


def test_ad_type_axes() -> None:
    """
    The default type is a type, any other column with colors is unless it is a type group, and an explicit ``X_is_type``
    overrides both. Two meanings of one key of the ``uns`` are an error.
    """
    adata = _test_adata()
    assert mg.ad_get_default_type(adata) == "type"
    assert mg.ad_get_type_axes(adata) == []
    adata.obs["type"] = pd.Categorical(["T1", "T1", "T2"])
    assert mg.ad_get_type_axes(adata) == ["type"]
    adata.uns["cell_type_colors"] = ["#ff0000", "#00ff00"]
    assert mg.ad_get_type_axes(adata) == ["cell_type", "type"]
    adata.uns["cell_type_is_type_group"] = True
    assert mg.ad_get_type_axes(adata) == ["type"]
    adata.uns["cell_type_is_type"] = True
    adata.uns["type_is_type"] = False
    assert mg.ad_get_type_axes(adata) == ["cell_type"]
    adata.uns["default_type"] = "cell_type"
    assert mg.ad_get_default_type(adata) == "cell_type"

    adata = _test_adata()
    adata.obs["type"] = pd.Categorical(["T1", "T1", "T2"])
    adata.uns["type_is_type"] = "yes"
    with pytest.raises(ValueError, match="the uns: type_is_type is not a Bool"):
        mg.ad_get_type_axes(adata)

    # The group map of the group ``type_colors`` of the column ``cell`` is also the colors of the column ``cell_type``.
    adata = _test_adata()
    adata.obs["cell"] = pd.Categorical(["C1", "C1", "C2"])
    adata.obs["type_colors"] = pd.Categorical(["G1", "G1", "G2"])
    adata.uns["type_colors_is_type_group"] = True
    with pytest.raises(ValueError, match="the uns key: cell_type_colors is both"):
        mg.ad_get_type_axes(adata)


def test_ad_type_group_axes() -> None:
    """
    A group column gives each type its group, which each metacell of the type must have.
    """
    adata = _test_adata()
    adata.obs["system"] = pd.Categorical(["S1", None, "S2"])
    adata.uns["system_is_type_group"] = True
    adata.uns["system_colors"] = ["#111111", "#222222"]
    assert mg.ad_get_type_group_axes(adata, type_axis="cell_type") == []
    adata.uns["cell_type_system"] = ["S1", "S2"]
    assert mg.ad_get_type_group_axes(adata, type_axis="cell_type") == ["system"]
    assert mg.ad_get_type_axes(adata) == []

    adata.obs["system"] = pd.Categorical(["S2", None, "S2"])
    with pytest.raises(
        ValueError, match="the system: S2 of the metacell: M1 is not the system: S1 of its cell_type: T1"
    ):
        mg.ad_get_type_group_axes(adata, type_axis="cell_type")

    adata.uns["cell_type_system"] = ["S1"]
    with pytest.raises(ValueError, match="has: 1 groups for the: 2 categories of the obs column: cell_type"):
        mg.ad_get_type_group_axes(adata, type_axis="cell_type")


def test_ad_repeated_names() -> None:
    """
    An ``AnnData`` which repeats an ``obs`` or ``var`` name is an error.
    """
    adata = _test_adata()
    adata.obs_names = ["M1", "M2", "M1"]
    with pytest.raises(ValueError, match="the AnnData repeats the names: M1"):
        mg.ad_get_n_cells_vector(adata)


def test_ad_fill_named_entries(tmp_path: Path) -> None:
    """
    A fill which isn't given its entries fills the entries its sinks are already named after.
    """
    graph = sg.points_graph()
    adata = _test_adata()
    mg.ad_embed_type_colors(adata, _type_colors_csv(tmp_path), "cell_type")
    mg.ad_fill_gene_expression(graph.x_axis_vector_fields(), adata, gene="A", entries=["M3", "M1"])
    mg.ad_fill_type(graph.points_colors_vector_fields(), adata, type_property="cell_type")
    assert _list(graph.data.points.colors.vector) == ["T2", "T1"]
    assert _list(graph.data.points.entities.names) == ["M3", "M1"]


def test_ad_umap() -> None:
    """
    The UMAP coordinates are the ``x`` and ``y`` of the ``obs``, shown without ticks.
    """
    adata = _test_adata()
    assert _list(mg.ad_get_umap_vector(adata, coordinate="y", entries=[3])) == [3.0]
    graph = sg.points_graph()
    mg.ad_fill_umap(graph.x_axis_vector_fields(), adata, coordinate="x")
    mg.ad_fill_umap(graph.y_axis_vector_fields(), adata, coordinate="y")
    assert _list(graph.data.x.vector) == [0.0, 1.0, 2.0]
    assert graph.configuration.x_axis.title == "umap_x"
    assert not graph.configuration.x_axis.show_ticks
    assert not graph.configuration.y_axis.show_grid
    assert _list(graph.data.points.entities.names) == ["M1", "M2", "M3"]


def test_ad_total_UMIs() -> None:  # pylint: disable=invalid-name
    """
    The total UMIs are the ``total_umis`` of the ``obs``, shown as a size.
    """
    adata = _test_adata()
    assert _list(mg.ad_get_total_UMIs_vector(adata, entries=["M2"])) == [200.0]
    graph = sg.points_graph()
    mg.ad_fill_total_UMIs(graph.points_colors_vector_fields(), adata, log_base=sg.LogBase.Log2Base)
    assert _list(graph.data.points.colors.vector) == [100.0, 200.0, 300.0]
    assert graph.configuration.points.colors.title == "total_UMIs"
    assert graph.configuration.points.colors.scale.log_base == sg.LogBase.Log2Base


def test_ad_n_cells() -> None:
    """
    The numbers of cells are the ``grouped`` of the ``obs``, shown as a size.
    """
    adata = _test_adata()
    assert _list(mg.ad_get_n_cells_vector(adata, entries=["M2"])) == [20]
    graph = sg.points_graph()
    mg.ad_fill_n_cells(graph.points_sizes_vector_fields(), adata)
    assert _list(graph.data.points.sizes.vector) == [10, 20, 30]
    assert graph.configuration.points.sizes.title == "n_cells"


def test_ad_gene_flags() -> None:
    """
    The gene flags are Boolean columns of the ``var``, whose entries are genes, and any of them serves as a mask.
    """
    adata = _test_adata()
    assert _list(mg.ad_get_is_lateral_vector(adata)) == [True, False]
    assert _list(mg.ad_get_is_excluded_vector(adata, entries=["B"])) == [False]
    assert _list(mg.ad_get_is_marker_vector(adata, entries=mg.ad_get_is_lateral_vector(adata))) == [True]

    heatmap = sg.heatmap_graph()
    mg.ad_fill_is_lateral(heatmap.rows_annotations_colors_vector_fields(index=heatmap.add_rows_annotation()), adata)
    mg.ad_fill_is_excluded(heatmap.rows_annotations_colors_vector_fields(index=heatmap.add_rows_annotation()), adata)
    mg.ad_fill_is_marker(heatmap.rows_annotations_colors_vector_fields(index=heatmap.add_rows_annotation()), adata)
    assert _list(heatmap.data.rows.entities.names) == ["A", "B"]
    assert _list(heatmap.data.rows.annotations[0].values.vector) == ["true", "false"]
    assert heatmap.data.rows.annotations[0].colors.title == "is_lateral"
    assert heatmap.data.rows.annotations[1].colors.title == "is_excluded"
    assert heatmap.data.rows.annotations[2].colors.title == "is_marker"


def test_ad_genes_expression_matrix() -> None:
    """
    The matrix is ``X`` as stored, with a row per gene and a column per metacell, from a dense or a sparse ``X``.
    """
    adata = _test_adata()
    matrix = mg.ad_get_genes_expression_matrix(adata, genes=["B"], entries=[1, 3])
    assert matrix.shape == (1, 2)
    assert list(matrix[0, :]) == [np.float32(0.3), np.float32(0.1)]

    adata.X = sp.csr_matrix(adata.X)
    heatmap = sg.heatmap_graph()
    mg.ad_fill_genes_expression_matrix(heatmap.entries_matrix_fields(), adata)
    entries_matrix = heatmap.data.entries.matrix
    assert entries_matrix is not None
    assert list(entries_matrix[:, 0]) == [np.float32(0.1), np.float32(0.3)]
    assert _list(heatmap.data.rows.entities.names) == ["A", "B"]
    assert _list(heatmap.data.columns.entities.names) == ["M1", "M2", "M3"]
    assert heatmap.configuration.entries.colors.title == "percent"
    assert heatmap.configuration.entries.colors.scale.percent

    heatmap = sg.heatmap_graph()
    mg.ad_fill_genes_expression_matrix(heatmap.entries_matrix_fields(), adata, percent=False)
    assert heatmap.configuration.entries.colors.title == "fraction"
    assert not heatmap.configuration.entries.colors.scale.percent


def test_ad_genes_fold_matrix() -> None:
    """
    The fold is the log of the expression level, regularized as ``Metacells`` does, minus each gene's median. The fill
    shows the ratio each fold stands for. Without a ``significant_fold``, no fold is pruned. A ``minimal_fold`` above
    the ``significant_fold`` is an error.
    """
    adata = _test_adata()
    folds = mg.ad_get_genes_fold_matrix(adata, significant_fold=None)
    assert [round(float(fold), 3) for fold in folds[0, :]] == [-1.0, 0.0, 0.585]

    # The regularization makes the largest fold just under 1, so by default every fold is pruned.
    assert not mg.ad_get_genes_fold_matrix(adata).any()

    with pytest.raises(ValueError, match="minimal_fold: 2.0 is above the significant_fold: 1.5"):
        mg.ad_get_genes_fold_matrix(adata, significant_fold=1.5, minimal_fold=2.0)

    heatmap = sg.heatmap_graph()
    mg.ad_fill_genes_fold_matrix(
        heatmap.entries_matrix_fields(), adata, genes=["B"], entries=["M3", "M1"], significant_fold=None
    )
    matrix = heatmap.data.entries.matrix
    assert matrix is not None
    assert [round(float(ratio), 3) for ratio in matrix[0, :]] == [0.577, 1.732]
    assert _list(heatmap.data.columns.entities.names) == ["M3", "M1"]
    assert heatmap.configuration.entries.colors.palette == sg.NamedPalette(name="BuWtRd")


def test_ad_is_in_categories() -> None:
    """
    The categories mask reads an ``obs`` column, with a missing value as the empty string, and rejects a category which
    occurs nowhere.
    """
    adata = _test_adata()
    assert list(mg.ad_get_is_in_categories_vector(adata, property="cell_type", categories=["T2", ""])) == [
        False,
        True,
        True,
    ]
    with pytest.raises(KeyError, match="unknown cell_type: T3"):
        mg.ad_get_is_in_categories_vector(adata, property="cell_type", categories=["T3"])


def test_ad_marker_rank() -> None:
    """
    A missing marker rank is computed as ``Metacells`` does, without writing it into the ``AnnData``, and non-markers
    get the maximal rank.
    """
    adata = _test_adata()
    assert "marker_rank" not in adata.var
    assert _list(mg.ad_get_marker_rank_vector(adata)) == [2, 1]
    assert "marker_rank" not in adata.var
    assert mg.ad_get_marker_rank_vector(adata) is mg.ad_get_marker_rank_vector(adata)
    assert _list(mg.ad_get_top_marker_gene_indices(adata, markers_count=1)) == [2]
    assert _list(mg.ad_get_top_marker_gene_names(adata, markers_count=1)) == ["B"]

    adata = _test_adata()
    adata.var["marker_gene"] = [False, True]
    assert _list(mg.ad_get_marker_rank_vector(adata, entries=["A"])) == [np.iinfo(np.uint32).max]
    assert _list(mg.ad_get_top_marker_gene_indices(adata, markers_count=100)) == [2]


def _groups_adata() -> AnnData:
    """
    Two groups of metacells, where gene ``D`` falls from the X group to the Y one, ``U`` and the lateral ``L`` rise, and
    ``S`` stays the same. ``F`` is not a marker, and has too few UMIs to be shown. ``X`` holds the linear fractions, so
    the estimated UMIs are exact, up to the precision of ``X``.
    """
    x_fractions = [0.04, 0.004, 0.005, 0.0025, 0.0001]
    y_fractions = [0.004, 0.04, 0.005, 0.02, 0.0001]
    return AnnData(
        X=np.array([x_fractions, x_fractions, y_fractions, y_fractions], dtype="float32"),
        obs=pd.DataFrame({"total_umis": [10000.0, 10000.0, 10000.0, 10000.0]}, index=["M1", "M2", "M3", "M4"]),
        var=pd.DataFrame(
            {"lateral_gene": [False, False, False, True, False], "marker_gene": [True, True, True, True, False]},
            index=["D", "U", "S", "L", "F"],
        ),
    )


def test_ad_pooled_UMIs() -> None:  # pylint: disable=invalid-name
    """
    The estimated UMIs of each gene, pooled over some of the metacells (all of them by default).
    """
    adata = _groups_adata()
    assert np.allclose(mg.ad_get_pooled_UMIs_vector(adata), [880, 880, 200, 450, 4], rtol=1e-5)
    pooled = mg.ad_get_pooled_UMIs_vector(adata, pooled_entries=["M1"], entries=["L", "D"])
    assert np.allclose(pooled, [25, 400], rtol=1e-5)
    pooled_fractions = mg.ad_get_pooled_fraction_vector(adata, pooled_entries=["M1", "M2"])
    assert np.allclose(pooled_fractions, [0.04, 0.004, 0.005, 0.0025, 0.0001], rtol=1e-5)


def test_ad_differential_expression_report() -> None:
    """
    The report of the estimated UMIs is that of the exact UMIs, with a dense or a sparse ``X``.
    """
    exact_report = mg.get_differential_expression_report_of_UMIs(
        gene_names=np.array(["D", "U", "S", "L", "F"], dtype=str),
        x_UMIs_per_gene=np.array([800, 80, 100, 50, 2], dtype="float64"),
        y_UMIs_per_gene=np.array([80, 800, 100, 400, 2], dtype="float64"),
        x_total_UMIs=20000.0,
        y_total_UMIs=20000.0,
        is_lateral_per_gene=np.array([False, False, False, True, False]),
        is_marker_per_gene=np.array([True, True, True, True, False]),
    )
    adata = _groups_adata()
    for x_matrix in (adata.X, sp.csr_matrix(adata.X)):
        adata.X = x_matrix
        report = mg.ad_get_differential_expression_report(adata, x_entries=["M1", "M2"], y_entries=["M3", "M4"])
        assert list(report["gene"]) == ["D", "U", "S", "L"]
        assert list(report["is_lateral"]) == [False, False, False, True]
        for column in ("x_UMIs", "y_UMIs", "x_fraction", "y_fraction", "fold", "q_value"):
            assert np.allclose(report[column], exact_report[column], rtol=1e-4)


def test_ad_differential_expression_groups() -> None:
    """
    Neither group may be empty, and they may not share a metacell.
    """
    adata = _groups_adata()
    with pytest.raises(ValueError, match="the X entries of the metacell are empty"):
        mg.ad_get_differential_expression_report(adata, x_entries=np.array([], dtype=str), y_entries=["M3"])
    with pytest.raises(ValueError, match="the X and Y entries share the metacell: M2"):
        mg.ad_get_differential_expression_report(adata, x_entries=["M1", "M2"], y_entries=["M2", "M3"])


def test_ad_is_pertinent_marker() -> None:
    """
    A pertinent marker is a marker which isn't lateral.
    """
    assert list(mg.ad_get_is_pertinent_marker_vector(_groups_adata())) == [True, True, True, False, False]


def test_ad_get_is_memoized() -> None:
    """
    A get returns the same read-only array for the same data and arguments, given equal entries in any form.
    """
    adata = _test_adata()
    vector = mg.ad_get_umap_vector(adata, coordinate="x", entries=["M1", "M3"])
    assert mg.ad_get_umap_vector(adata, coordinate="x", entries=np.array(["M1", "M3"])) is vector
    assert mg.ad_get_umap_vector(adata, coordinate="y", entries=["M1", "M3"]) is not vector
    assert not vector.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        vector[0] = 1.0


def test_ad_get_sees_assigned_data() -> None:
    """
    Assigning a new column is seen by the next get.
    """
    adata = _test_adata()
    assert list(mg.ad_get_umap_vector(adata, coordinate="x")) == [0.0, 1.0, 2.0]
    adata.obs["x"] = [7.0, 8.0, 9.0]
    assert list(mg.ad_get_umap_vector(adata, coordinate="x")) == [7.0, 8.0, 9.0]


def test_ad_memo_drops_collected_data() -> None:
    """
    The memo drops a result once the data it was computed from is collected.
    """
    adata = _test_adata()
    mg.ad_get_umap_vector(adata, coordinate="x")
    count = len(_RESULT_OF_KEY)
    del adata
    assert len(_RESULT_OF_KEY) < count


def test_ad_memo_is_bounded() -> None:
    """
    The memo holds at most ``_MEMOIZED_COUNT`` results.
    """
    adata = _test_adata()
    for index in range(_MEMOIZED_COUNT + 10):
        mg.ad_get_umap_vector(adata, coordinate="x", entries=[1 + index % 3] * (1 + index))
    assert len(_RESULT_OF_KEY) == _MEMOIZED_COUNT


def test_ad_fills_share_arrays() -> None:
    """
    Filling two graphs from the same data reads it once: the memo gives the same array to both fills. Each graph holds
    the array the Julia put wrote, which the bridge brings back as a new array per call.
    """
    adata = _test_adata()
    assert mg.ad_get_umap_vector(adata, coordinate="x") is mg.ad_get_umap_vector(adata, coordinate="x")
    graphs = [sg.points_graph(), sg.points_graph()]
    for graph in graphs:
        mg.ad_fill_umap(graph.x_axis_vector_fields(), adata, coordinate="x")
    assert _list(graphs[0].data.x.vector) == _list(graphs[1].data.x.vector)
    assert _list(graphs[0].data.points.entities.names) == _list(graphs[1].data.points.entities.names)
