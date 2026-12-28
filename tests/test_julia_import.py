"""
Test that the Julia side is reachable.

Importing this package starts Julia and imports ``MetacellsGraphs``, so a failure here means the environment is not set
up rather than that anything in the package is wrong - which is worth saying separately from any test of what the
package computes.
"""

import json
import os
import re
import tomllib
from typing import Any
from typing import Collection

import numpy as np
import pandas as pd
import pytest

import metacellsgraphspy as mg
from metacellsgraphspy.julia_import import _GLUE_PROJECT_PATH
from metacellsgraphspy.julia_import import _JULIA_ARRAY_OF_ID
from metacellsgraphspy.julia_import import _JULIA_FRAME_OF_ID
from metacellsgraphspy.julia_import import _to_julia
from metacellsgraphspy.julia_import import _to_julia_frame
from metacellsgraphspy.julia_import import jl


def test_julia_is_reachable() -> None:
    """
    Importing the package starts Julia and imports the Julia package it wraps.
    """
    assert mg.jl_version is not None
    assert mg.jl.MetacellsGraphs is not None


def _frame() -> pd.DataFrame:
    return pd.DataFrame({"gene": pd.Series(["A", "B"], dtype=object), "fold": np.array([1.0, -1.0])})


def test_frame_columns_in_julia() -> None:
    """
    A frame becomes a Julia data frame whose columns are Julia copies: strings, and numbers of the same type.
    """
    julia_frame = _to_julia_frame(_frame())
    assert jl.seval("frame -> frame.gene isa AbstractVector{<:AbstractString}")(julia_frame)  # NOT F-STRING
    assert str(jl.seval("frame -> typeof(frame.fold)")(julia_frame)) == "Vector{Float64}"  # NOT F-STRING
    assert list(jl.seval("frame -> frame.gene")(julia_frame)) == ["A", "B"]


def test_same_frame_is_same_in_julia() -> None:
    """
    The same frame always becomes the same Julia frame, and an equal frame becomes another one.
    """
    frame = _frame()
    other_frame = _frame()
    is_same = jl.seval("(left, right) -> left === right")
    assert is_same(_to_julia_frame(frame), _to_julia_frame(frame))
    assert not is_same(_to_julia_frame(frame), _to_julia_frame(other_frame))


def test_collected_frame_leaves_julia_memo() -> None:
    """
    The Julia frame of a frame is forgotten when the frame is collected.
    """
    frame = _frame()
    _to_julia_frame(frame)
    key = id(frame)
    assert key in _JULIA_FRAME_OF_ID
    del frame
    assert key not in _JULIA_FRAME_OF_ID


def _glue_project() -> dict[str, Any]:
    """
    The ``Project.toml`` of ``MetacellsGraphsPy``.
    """
    with open(_GLUE_PROJECT_PATH, "rb") as file:
        return tomllib.load(file)


def test_glue_version_is_the_package_version() -> None:
    """
    ``MetacellsGraphsPy`` ships inside this package, so their versions are the same.
    """
    assert _glue_project()["version"] == mg.__version__


def test_julia_names_are_bound_in_the_glue() -> None:
    """
    While ``MetacellsGraphsPy`` is precompiled, ``jl`` is that module rather than ``Main``. So each Julia name this
    package uses through ``jl`` is bound in it too. For example, each Julia package it uses is a dependency of it.
    """
    package_directory = os.path.dirname(mg.__file__)
    names: set[str] = set()
    for file_name in os.listdir(package_directory):
        if file_name.endswith(".py"):
            with open(os.path.join(package_directory, file_name), encoding="utf8") as file:
                names.update(re.findall(r"\bjl\.([A-Z]\w*)", file.read()))
    assert "MetacellsGraphs" in names
    glue = jl.MetacellsGraphsPy
    unbound = sorted(name for name in names if not jl.isdefined(glue, jl.Symbol(name)))
    assert not unbound, f"not bound in MetacellsGraphsPy: {unbound}"


def _dependencies_of(package: str) -> Collection[str]:
    """
    The dependencies a Julia package's own ``Project.toml`` lists, if it is loaded in ``Main``.
    """
    if not jl.seval(f"isdefined(Main, :{package})"):
        return ()
    directory = jl.seval(f"pkgdir({package})")
    if directory is None:
        return ()
    with open(os.path.join(str(directory), "Project.toml"), "rb") as file:
        return tomllib.load(file).get("deps", {})


def test_url_packages_are_glue_dependencies() -> None:
    """
    A package comes by URL when it is not registered. It is a dependency of ``MetacellsGraphsPy``, or of one of
    ``MetacellsGraphsPy``'s dependencies.
    """
    with open(os.path.join(os.path.dirname(mg.__file__), "juliapkg.json"), encoding="utf8") as file:
        packages = json.load(file)["packages"]
    glue_packages = _glue_project()["deps"]
    for name, package in packages.items():
        if "url" in package and name != "MetacellsGraphsPy":
            assert name in glue_packages or any(
                name in _dependencies_of(glue_package) for glue_package in glue_packages
            ), (
                f"the URL package {name} of juliapkg.json is not a dependency of MetacellsGraphsPy, "
                "nor of its dependencies"
            )


def _is_julia_strings_vector(value: Any) -> bool:
    return bool(jl.seval("value -> value isa AbstractVector{<:AbstractString}")(value))  # NOT F-STRING


def test_to_julia_of_strings() -> None:
    """
    An array of strings as objects or as bytes becomes a Julia vector of strings.
    """
    for value in (np.array(["a", "b"], dtype=object), np.array([b"a", b"b"])):
        converted = _to_julia(value)
        assert _is_julia_strings_vector(converted), f"not a vector of strings: {value.dtype}"
        assert [str(entry) for entry in converted] == ["a", "b"]


def test_empty_strings_are_empty_in_julia() -> None:
    """
    An empty string from Python is empty in Julia, whatever holds it.
    """
    is_empty_per_entry = jl.seval("strings -> Bool[isempty(text) for text in strings]")
    for value in (
        ["a", "", "bc"],
        np.array(["a", "", "bc"]),
        np.array(["a", "", "bc"], dtype=object),
        np.array([b"a", b"", b"bc"]),
    ):
        assert list(is_empty_per_entry(_to_julia(value))) == [False, True, False], f"for: {type(value)}"


def test_to_julia_of_pandas_strings() -> None:
    """
    A ``pandas`` series, index or categorical of strings becomes a Julia vector of strings.
    """
    for value in (pd.Series(["a", "b"]), pd.Index(["a", "b"]), pd.Categorical(["a", "b"])):
        converted = _to_julia(value)
        assert _is_julia_strings_vector(converted), f"not a vector of strings: {type(value)}"
        assert [str(entry) for entry in converted] == ["a", "b"]


def test_to_julia_of_numbers() -> None:
    """
    An array of numbers as objects becomes a Julia vector of numbers.
    """
    converted = _to_julia(np.array([1, 2], dtype=object))
    assert str(jl.eltype(converted)) == "Int64"
    assert list(converted) == [1, 2]


def _is_same_in_julia(left: Any, right: Any) -> bool:
    return bool(jl.seval("(left, right) -> left === right")(left, right))  # NOT F-STRING


def test_same_array_is_same_in_julia() -> None:
    """
    The same array always becomes the same Julia array.
    """
    for value in (np.array([1.0, 2.0]), np.array([[1, 2], [3, 4]]), np.array([True, False]), np.array(["a", "b"])):
        assert _is_same_in_julia(_to_julia(value), _to_julia(value)), f"not the same: {value.dtype} {value.shape}"


def test_equal_arrays_are_different_in_julia() -> None:
    """
    An equal array becomes another Julia array.
    """
    left = np.array([1.0, 2.0])
    right = np.array([1.0, 2.0])
    assert not _is_same_in_julia(_to_julia(left), _to_julia(right))


def test_collected_array_leaves_julia_memo() -> None:
    """
    The Julia array of an array is forgotten when the array is collected.
    """
    value = np.array([1.0, 2.0])
    _to_julia(value)
    key = id(value)
    assert key in _JULIA_ARRAY_OF_ID
    del value
    # The conversion's temporary ``PyArray`` holds the array until Julia collects it.
    jl.GC.gc()
    assert key not in _JULIA_ARRAY_OF_ID


def test_to_julia_rejects_missing_strings() -> None:
    """
    An array of objects which aren't all strings or all numbers is an error.
    """
    with pytest.raises(TypeError, match="entry 0 is a str and whose entry 1 is a NoneType"):
        _to_julia(np.array(["a", None], dtype=object))

    with pytest.raises(TypeError, match="an array of NoneType"):
        _to_julia(np.array([None, None], dtype=object))
