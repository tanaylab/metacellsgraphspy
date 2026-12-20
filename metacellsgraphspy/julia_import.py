"""
Import the Julia environment.

The Julia run-time is obtained by ``dafpy``, which this package depends on, so everything here is taken from
``dafpy.julia_import`` rather than repeated. See it for how Julia is chosen and configured, which is by ``juliacall``'s
own environment variables, plus the ``@default`` value those variables accept here. All of them have to be set before
importing this package, since importing it imports ``dafpy``, which starts Julia.

The one exception is passing a ``pandas`` frame to Julia. Here the same frame always becomes the same Julia frame, as
the same array does in ``somegraphspy``.
"""

import builtins
import os
import tomllib
import weakref
from typing import Any
from typing import MutableMapping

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
from somegraphspy.julia_import import _julia_array
from somegraphspy.julia_import import _typed_array

__all__ = ["jl", "jl_version"]

# The Julia package ``MetacellsGraphsPy``, in ``julia/MetacellsGraphsPy`` beside this file, caches the code our calls
# compile. Its ``Project.toml`` lists the Julia packages we use. Like ``metacellspy``, this package needs no Julia code
# of its own.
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
# unchanged data by identity (``===``). Each column is a Julia copy, as ``somegraphspy`` passes an array. So a change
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
