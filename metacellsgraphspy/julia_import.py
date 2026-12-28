"""
Import the Julia environment.

The Julia run-time is obtained by ``dafpy``, which this package depends on, so everything here is taken from
``dafpy.julia_import`` rather than repeated. See it for how Julia is chosen and configured, which is by ``juliacall``'s
own environment variables, plus the ``@default`` value those variables accept here. All of them have to be set before
importing this package, since importing it imports ``dafpy``, which starts Julia.

The exceptions are the conversions of the values which cross into SomeGraphs.jl's structs and back. Here the same
array always becomes the same Julia array, and the same ``pandas`` frame the same Julia frame.
"""

import builtins
import os
import tomllib
import weakref
from typing import Any
from typing import Mapping
from typing import MutableMapping

import numpy as np
import pandas as pd
from dafpy.julia_import import DEFAULT  # pylint: disable=unused-import
from dafpy.julia_import import DefaultValue  # pylint: disable=unused-import
from dafpy.julia_import import _from_julia_array  # pylint: disable=unused-import
from dafpy.julia_import import _from_julia_frame  # pylint: disable=unused-import
from dafpy.julia_import import _given  # pylint: disable=unused-import
from dafpy.julia_import import _to_julia_array  # pylint: disable=unused-import
from dafpy.julia_import import _to_julia_scalar_or_collection  # pylint: disable=unused-import
from dafpy.julia_import import jl as _dafpy_jl
from dafpy.julia_import import jl_version
from juliacall import AnyValue  # type: ignore
from juliacall import JuliaError  # type: ignore # pylint: disable=unused-import
from somegraphspy.somegraphs_schema import SchemaEnum

__all__ = ["jl", "jl_version"]

# The Julia package ``MetacellsGraphsPy``, in ``julia/MetacellsGraphsPy`` beside this file, caches the code our calls
# compile. Its ``Project.toml`` lists the Julia packages we use. It also holds the Julia helpers of the conversions and
# of the bridge (see ``julia_bridge``).
_GLUE_PROJECT_PATH = os.path.join(os.path.dirname(__file__), "julia", "MetacellsGraphsPy", "Project.toml")

# While ``MetacellsGraphsPy`` itself is precompiled, Julia may not import anything into ``Main``, so
# ``MetacellsGraphsPy`` hands itself over instead, and it binds the same names.
_METACELLSGRAPHSPY_GLUE: Any = getattr(builtins, "_metacellsgraphspy_glue", None)

#: The interface to the Julia run-time. This is Julia's ``Main``, as in ``dafpy``, except while ``MetacellsGraphsPy``
#: itself is precompiled.
jl = _dafpy_jl if _METACELLSGRAPHSPY_GLUE is None else _METACELLSGRAPHSPY_GLUE

if _METACELLSGRAPHSPY_GLUE is None:
    with open(_GLUE_PROJECT_PATH, "rb") as glue_project_file:
        _GLUE_PACKAGES = tomllib.load(glue_project_file)["deps"]
    # Everything is imported rather than ``using``, so no package's exports leak into Julia's ``Main``. This keeps
    # ``Main`` clear for other Python packages that wrap Julia packages and are used in the same session. The packages
    # ``MetacellsGraphsPy`` uses are imported through it, since the Julia environment need not list them itself.
    jl.seval("import MetacellsGraphsPy")
    for package in sorted(_GLUE_PACKAGES):
        if package != "PrecompileTools":
            jl.seval("import MetacellsGraphsPy." + package)

# The Julia data frame of each ``pandas`` frame passed to Julia, by the ``id`` of the frame. An entry is removed when
# its frame is collected.
_JULIA_FRAME_OF_ID: MutableMapping[int, Any] = {}


# The Julia data frame of a ``pandas`` frame. The same frame always gives the same Julia frame, so Julia can tell
# unchanged data by identity (``===``). Each column is a Julia copy, as ``_julia_array`` passes an array. So a change
# made to the frame in place after its first crossing isn't seen in Julia.
def _to_julia_frame(frame: pd.DataFrame) -> Any:
    key = id(frame)
    julia_frame = _JULIA_FRAME_OF_ID.get(key)
    if julia_frame is None:
        columns = [_julia_array(_typed_array(frame[name].to_numpy())) for name in frame.columns]
        julia_frame = jl.DafPy._to_frame([str(name) for name in frame.columns], columns)
        _JULIA_FRAME_OF_ID[key] = julia_frame
        weakref.finalize(frame, _JULIA_FRAME_OF_ID.pop, key, None)
    return julia_frame


# The conversions of the values which cross into SomeGraphs.jl's structs and back, for the bridge (see ``julia_bridge``)
# and the wrappers which call MetacellsGraphs.jl. ``somegraphspy`` is pure Python, so they are here, with the bridge,
# until the puts, configures and builders are Python (framework-DS-PY-9).


def _to_julia(value: Any) -> Any:  # pylint: disable=too-many-return-statements
    # Anything not handled here is left to PythonCall, which converts it as needed for the (typed) Julia field.

    # An enum of the generated module has the same name in SomeGraphs.jl.
    if isinstance(value, SchemaEnum):
        return jl.getproperty(jl.SomeGraphs, jl.Symbol(value.value))

    value = _typed_array(value)

    if isinstance(value, np.ndarray):
        return _julia_array(value)

    # Strings have to go through ``numpy``; a plain Python list of them would arrive as a ``PyList{Any}``, which isn't
    # an ``AbstractVector{<:AbstractString}`` so Julia would reject it.
    if isinstance(value, (list, tuple)) and len(value) > 0 and all(isinstance(entry, str) for entry in value):
        return jl.Vector(np.array(value, dtype=str))

    # Ordered, since the order of a palette is the order of its legend.
    if isinstance(value, Mapping):
        return jl.MetacellsGraphsPy.OrderedDict(
            jl.Vector([jl.Pair(key, _to_julia(entry)) for key, entry in value.items()])
        )

    if isinstance(value, (list, tuple)) and len(value) > 0 and all(_is_pair(entry) for entry in value):
        return jl.MetacellsGraphsPy._tuples_vector(
            jl.Vector([entry[0] for entry in value]), jl.Vector([entry[1] for entry in value])
        )

    # A tuple of numbers is a Julia tuple (e.g., the limits of a selected box), while a list of numbers is a vector.
    if isinstance(value, tuple) and len(value) > 0 and all(isinstance(entry, (bool, int, float)) for entry in value):
        return jl.Tuple(np.array(value))

    if isinstance(value, (list, tuple)) and len(value) > 0:
        # A ``PyList{Any}`` is not an ``AbstractVector`` of anything specific, so Julia rejects it for a typed field.
        if all(isinstance(entry, (bool, int, float)) for entry in value):
            return np.array(value)
        return jl.MetacellsGraphsPy._typed_vector(jl.Vector([_to_julia(entry) for entry in value]))

    return value


# Julia cannot type the elements of a ``pandas`` ``Series``, ``Index`` or ``Categorical``, or of a ``numpy`` array of
# ``object`` or ``bytes``. Each would arrive as a ``PyIterable{Any}`` or a ``PyArray{Py}``, which a typed field rejects.
# So these are converted to a ``numpy`` array of strings or of numbers. An ``object`` array is converted only if all its
# elements are strings, or all are numbers. Anything else (e.g., a ``None`` or a ``NaN`` among strings) is an error,
# rather than silently becoming the string ``"None"`` or ``"nan"``.
def _typed_array(value: Any) -> Any:
    if isinstance(value, (pd.Series, pd.Index, pd.Categorical)):
        value = np.asarray(value)

    if not isinstance(value, np.ndarray):
        return value

    if value.dtype.type == np.bytes_:
        return np.char.decode(value, "utf-8")

    if value.dtype != object:
        return value

    entries = value.ravel()
    if all(isinstance(entry, str) for entry in entries):
        return value.astype(str)

    if all(isinstance(entry, (bool, int, float, np.bool_, np.integer, np.floating)) for entry in entries):
        return np.array(value.tolist())

    first_type = type(entries[0])
    for index, entry in enumerate(entries):
        if type(entry) is not first_type:  # pylint: disable=unidiomatic-typecheck
            raise TypeError(
                f"can't pass to Julia an array whose entry 0 is a {first_type.__name__} "
                f"and whose entry {index} is a {type(entry).__name__}"
            )
    raise TypeError(f"can't pass to Julia an array of {first_type.__name__}")


# The Julia copy of each ``numpy`` array passed to Julia, by the ``id`` of the array. An entry is removed when its array
# is collected.
_JULIA_ARRAY_OF_ID: MutableMapping[int, Any] = {}


# The Julia copy of a ``numpy`` array. The same array always gives the same Julia array, so Julia can tell unchanged
# data by identity (``===``). Without the copy, each crossing into Julia makes a new ``PyArray`` wrapper. So a change
# made to the array in place after its first crossing isn't seen in Julia.
def _julia_array(value: np.ndarray) -> Any:
    key = id(value)
    julia_array = _JULIA_ARRAY_OF_ID.get(key)
    if julia_array is None:
        julia_array = jl.Matrix(value) if value.ndim == 2 else jl.Vector(value)
        _JULIA_ARRAY_OF_ID[key] = julia_array
        weakref.finalize(value, _JULIA_ARRAY_OF_ID.pop, key, None)
    return julia_array


def _is_pair(value: Any) -> bool:
    return isinstance(value, tuple) and len(value) == 2


def _from_julia(value: Any) -> Any:  # pylint: disable=too-many-return-statements
    # The Python value of a Julia value which a call into MetacellsGraphs.jl returns.
    if not isinstance(value, AnyValue):
        return value

    plain_value = _plain_schema_value(value)
    if plain_value is not None:
        return plain_value

    if bool(jl.isa(value, jl.AbstractDict)):
        return {str(key): _from_julia(jl.getindex(value, key)) for key in jl.keys(value)}

    if bool(jl.isa(value, jl.AbstractArray)):
        return _from_julia_entries(value)

    if bool(jl.isa(value, jl.Tuple)):
        return tuple(_from_julia(entry) for entry in value)

    return value


def _plain_schema_value(value: Any) -> Any:
    # The plain Python value of a struct of SomeGraphs.jl's schema which the wrappers give as one: a palette as a dict
    # of categories, a list of value and color pairs, or a name, and a box or a point as a tuple. ``None`` for any other
    # value.
    schema = jl.SomeGraphs.SomeGraphsSchema
    if bool(jl.isa(value, schema.CategoricalPalette)):
        return {str(category): str(color) for category, color in zip(value.categories, value.colors)}
    if bool(jl.isa(value, schema.ContinuousPalette)):
        return [(float(number), str(color)) for number, color in zip(value.values, value.colors)]
    if bool(jl.isa(value, schema.NamedPalette)):
        return str(value.name)
    if bool(jl.isa(value, schema.Box)):
        return (float(value.x0), float(value.x1), float(value.y0), float(value.y1))
    if bool(jl.isa(value, schema.Point)):
        return (float(value.x), float(value.y))
    return None


def _from_julia_entries(julia_array: Any) -> Any:
    # Only arrays of numbers and of strings become ``numpy`` arrays; anything else (a vector of vectors, of tuples, or
    # of structs) becomes a list, whose entries are converted individually.
    kind = str(jl.MetacellsGraphsPy._array_kind(julia_array))

    if kind == "numbers":
        return np.asarray(julia_array)

    if kind == "strings":
        # Julia iterates a matrix column by column, so the entries are laid back out in that order.
        shape = tuple(int(size) for size in jl.size(julia_array))
        return np.array([str(entry) for entry in julia_array], dtype=str).reshape(shape, order="F")

    return [_from_julia(entry) for entry in julia_array]
