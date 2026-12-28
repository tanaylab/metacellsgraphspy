# The Julia side of `metacellsgraphspy`: the Julia packages it uses, the helpers of its conversions and of its bridge to
# the generated Python graphs, and the precompilation of the calls Python makes.
#
# Python always loads `PythonCall` before anything else, so this loads it first too, and is precompiled the same way.
# Its workload runs `metacellsgraphspy.workloads.run_workload()` from Python, so this package caches the code those
# calls compile, and a session does not compile it again.
module MetacellsGraphsPy

using PythonCall
using PrecompileTools

import DafPy
import DataAxesFormats
import Metacells
import MetacellsGraphs
import MetacellsPy
import SomeGraphs
import SomeGraphs.Common.OrderedDict

# The code this caches depends on the Python code of `metacellsgraphspy`, which runs the workload. Julia only knows of
# its own sources, so this tells it to compile again when any of those files changes.
const METACELLSGRAPHSPY_DIRECTORY = joinpath(@__DIR__, "..", "..", "..")
for name in readdir(METACELLSGRAPHSPY_DIRECTORY)
    if endswith(name, ".py")
        include_dependency(joinpath(METACELLSGRAPHSPY_DIRECTORY, name); track_content = true)
    end
end

# Build a vector of pairs of values, whose element type Julia infers from the (already converted) vectors. A list of
# Python tuples would arrive as a ``PyList{Any}``, which Julia can't convert to a vector of tuples.
function _tuples_vector(firsts::AbstractVector, seconds::AbstractVector)::AbstractVector
    return [(first, second) for (first, second) in zip(firsts, seconds)]  # NOFLOSS
end

# Re-infer the element type of a vector whose entries are already Julia values. This turns the ``Vector{Any}`` we get
# for a list of arrays or of objects into a properly typed vector.
function _typed_vector(items::AbstractVector)::AbstractVector
    return [item for item in items]  # NOFLOSS
end

# Classify an array by what its entries are, to pick the matching Python representation.
function _array_kind(array::AbstractArray)::String
    element_type = eltype(array)
    if element_type <: Real
        return "numbers"
    elseif element_type <: AbstractString
        return "strings"
    else
        return "other"
    end
end

# The Julia half of the bridge, through which a Julia call fills the sinks of generated Python graphs (see
# `metacellsgraphspy.julia_bridge`). A leaf struct crosses by its wire message. SomeGraphs.jl's public types are the
# schema's, so it reads it with its generated `from_wire` and uses it as it is. A leaf, or a graph, goes back the other
# way.

# The SomeGraphs.jl leaf struct of the wire `message` and `buffers` of a leaf of the schema's type of the `type_name`.
Base.@nospecializeinfer function _bridge_from_wire(
    type_name::AbstractString,
    message::AbstractString,
    buffers::AbstractVector,
)::Any
    schema_type = getfield(SomeGraphs.SomeGraphsSchema, Symbol(type_name))
    wire_buffers = AbstractVector{UInt8}[buffer for buffer in buffers]
    return SomeGraphs.SomeGraphsSchema.from_wire(schema_type, String(message), wire_buffers)
end

# The SomeGraphs.jl graph of the wire `message` and `buffers` of a graph of the schema's type of the `type_name`.
Base.@nospecializeinfer function _bridge_graph_from_wire(
    type_name::AbstractString,
    message::AbstractString,
    buffers::AbstractVector,
)::Any
    schema_type = getfield(SomeGraphs.SomeGraphsSchema, Symbol(type_name))
    wire_buffers = AbstractVector{UInt8}[buffer for buffer in buffers]
    return SomeGraphs.SomeGraphsSchema.from_wire(schema_type, String(message), wire_buffers)
end

# The wire message and buffers of a SomeGraphs.jl leaf struct `value`.
Base.@nospecializeinfer function _bridge_to_wire(@nospecialize(value::Any))::Tuple{String, Vector{Vector{UInt8}}}
    return SomeGraphs.SomeGraphsSchema.to_wire(value)
end

# Whether a `value` which a Julia call returned is a SomeGraphs.jl graph, which goes back to Python whole.
Base.@nospecializeinfer function _bridge_is_graph(@nospecialize(value::Any))::Bool
    return value isa SomeGraphs.Graph
end

# The name of the schema's type of a SomeGraphs.jl `graph`, and the wire message and buffers of it.
Base.@nospecializeinfer function _bridge_graph_to_wire(
    @nospecialize(graph::SomeGraphs.Graph),
)::Tuple{String, String, Vector{Vector{UInt8}}}
    message, buffers = SomeGraphs.SomeGraphsSchema.to_wire(graph; name = "graph")
    return (String(nameof(typeof(graph))), message, buffers)
end

# A tuple of the `sinks`, which Python gives as a vector.
Base.@nospecializeinfer function _bridge_tuple(@nospecialize(sinks::AbstractVector))::Tuple
    return Tuple(sinks)
end

# Whether the Python that `PythonCall` runs imports the `metacellsgraphspy` this package belongs to. A precompilation
# started from plain Julia gets whatever Python `PythonCall` finds, which may lack `metacellsgraphspy`, or have a
# version of it without this package beside it. A directory named `metacellsgraphspy` in the working directory is also
# found, as a namespace with no origin.
function is_matching_metacellsgraphspy()::Bool
    spec = pyimport("importlib.util").find_spec("metacellsgraphspy")
    if pyis(spec, pybuiltins.None) || pyis(spec.origin, pybuiltins.None)
        return false
    end
    project_path = joinpath(dirname(pyconvert(String, spec.origin)), "julia", "MetacellsGraphsPy", "Project.toml")
    return isfile(project_path) &&
           occursin("uuid = \"$(Base.PkgId(MetacellsGraphsPy).uuid)\"", read(project_path, String))
end

@compile_workload begin
    if !is_matching_metacellsgraphspy()
        error(
            "MetacellsGraphsPy could not be precompiled: the Python that PythonCall runs " *
            "($(PythonCall.C.CTX.exe_path)) does not import the metacellsgraphspy " *
            "that MetacellsGraphsPy belongs to.\n" *
            "This is harmless: MetacellsGraphsPy will be precompiled the first time you import metacellsgraphspy " *
            "from Python.\n" *
            "To do it now, run: python -c \"import metacellsgraphspy\" " *
            "(with the Python where metacellsgraphspy is installed).",
        )
    end
    # While this is precompiled, neither `metacellsgraphspy` nor the Python packages below it can import anything into
    # Julia's `Main`, so their Julia packages are handed over here instead.
    pysetattr(pyimport("builtins"), "_dafpy_glue", Py(DafPy))
    pysetattr(pyimport("builtins"), "_metacellspy_glue", Py(MetacellsPy))
    pysetattr(pyimport("builtins"), "_metacellsgraphspy_glue", Py(MetacellsGraphsPy))
    # Debug logging of `Daf` makes progress meters, so its loops compile for them, and a user's session (without debug
    # logging) compiles them again. So the workload always runs without it, whoever installs the package.
    withenv("JULIA_DEBUG" => nothing) do
        return pyexec("from metacellsgraphspy.workloads import run_workload\nrun_workload()", pydict())
    end
end

end  # module
