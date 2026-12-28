"""
The bridge through which a Julia call fills the sinks of generated Python graphs (for internal use).

A Julia put (e.g. one of ``MetacellsGraphs``) fills its sinks in place. A sink of a generated Python graph is a view of
it (e.g. a ``VectorFields``), a leaf struct of it (e.g. a ``VectorTitledData``), or a tuple or list of these. So
``_julia_call`` sends each leaf struct to Julia once, by its wire message, and builds each view there as the
SomeGraphs.jl struct of the same name. A whole graph (e.g. the one an add of defaults changes) crosses by its wire
message. After the call, it writes each leaf, and each graph, back into the same Python object, so every view of the
graph sees what the call put. A SomeGraphs.jl graph which the call returns comes back whole, as a generated Python
graph.
"""

from typing import Any
from typing import Dict
from typing import List
from typing import Tuple
from typing import TypeVar

import numpy as np
from somegraphspy import somegraphs_schema as schema

from .julia_import import _to_julia
from .julia_import import jl

__all__: List[str] = []

# Each Python leaf struct (or whole graph) sent to Julia, with the Julia value it became, by the Python value's ``id``.
_Sent = Dict[int, Tuple[schema.SchemaStruct, Any]]

_GraphT = TypeVar("_GraphT", bound=schema.Graph)


def _julia_call(function: Any, *arguments: Any, **keywords: Any) -> Any:
    """
    Call the Julia ``function``, sending each sink among the ``arguments`` and ``keywords`` by its leaf structs, and
    each whole graph by its wire message, and writing each back after it. Any other argument is converted as the
    wrappers convert theirs. A SomeGraphs.jl graph which the call returns comes back as a generated Python graph.
    Anything else it returns is returned as is.
    """
    sent: _Sent = {}
    julia_arguments = [_julia_argument(argument, sent) for argument in arguments]
    julia_keywords = {name: _julia_argument(value, sent) for name, value in keywords.items()}
    result = function(*julia_arguments, **julia_keywords)
    for python_value, julia_value in sent.values():
        returned: schema.SchemaStruct
        if isinstance(python_value, schema.Graph):
            returned = _python_graph(julia_value, type(python_value))
        else:
            message, buffers = jl.MetacellsGraphsPy._bridge_to_wire(julia_value)
            returned = schema.from_wire(type(python_value), str(message), _python_buffers(buffers))
        _write_back(python_value, returned)
    if jl.MetacellsGraphsPy._bridge_is_graph(result):
        return _any_python_graph(result)
    return result


def _write_back(python_struct: schema.SchemaStruct, returned: schema.SchemaStruct) -> None:
    # Write each field of the ``returned`` struct into the same ``python_struct``. A field which holds a struct of the
    # same type on both sides is written into, rather than replaced, so a view which holds it sees the new values.
    for name in python_struct.__match_args__:
        python_field = getattr(python_struct, name)
        returned_field = getattr(returned, name)
        if isinstance(python_field, schema.SchemaStruct) and type(python_field) is type(returned_field):
            _write_back(python_field, returned_field)
        else:
            setattr(python_struct, name, returned_field)


def _python_graph(julia_graph: Any, graph_type: type[_GraphT]) -> _GraphT:
    """
    The generated Python graph of a SomeGraphs.jl graph (e.g. one which a builder of ``MetacellsGraphs`` returns), by
    its wire message. A graph which isn't of the ``graph_type`` is a ``TypeError``.
    """
    graph = _any_python_graph(julia_graph)
    if not isinstance(graph, graph_type):
        raise TypeError(f"Julia gave a {type(graph).__name__} where a {graph_type.__name__} was expected")
    return graph


def _any_python_graph(julia_graph: Any) -> schema.Graph:
    # The generated Python graph of a SomeGraphs.jl graph, of whatever kind it is, by its wire message.
    type_name, message, buffers = jl.MetacellsGraphsPy._bridge_graph_to_wire(julia_graph)
    return schema.from_wire(getattr(schema, str(type_name)), str(message), _python_buffers(buffers), name="graph")


def _python_struct(julia_value: Any, struct_type: type[schema.SchemaStruct]) -> Any:
    """
    The generated Python struct of the ``struct_type`` of a SomeGraphs.jl struct of the schema (e.g. the ``GraphSizes``
    of a compiled graph), by its wire message.
    """
    message, buffers = jl.MetacellsGraphsPy._bridge_to_wire(julia_value)
    return schema.from_wire(struct_type, str(message), _python_buffers(buffers))


def _julia_graph(graph: schema.Graph) -> Any:
    """
    The SomeGraphs.jl graph of a generated ``graph``, by its wire message, for a Julia call which reads a whole graph
    (e.g. the page message of metacellswidgets). Nothing comes back into the ``graph``.
    """
    message, buffers = schema.to_wire(graph, name="graph")
    julia_buffers = [np.frombuffer(buffer, dtype=np.uint8) for buffer in buffers]
    return jl.MetacellsGraphsPy._bridge_graph_from_wire(type(graph).__name__, message, julia_buffers)


def _julia_argument(value: Any, sent: _Sent) -> Any:
    # A whole graph (e.g. the one an add of defaults of ``MetacellsGraphs`` changes) crosses by its wire message.
    if isinstance(value, schema.Graph):
        if id(value) not in sent:
            sent[id(value)] = (value, _julia_graph(value))
        return sent[id(value)][1]
    if _is_sink(value):
        return _julia_sink(value, sent)
    return _to_julia(value)


def _is_sink(value: Any) -> bool:
    if isinstance(value, (tuple, list)):
        return len(value) > 0 and all(_is_sink(entry) for entry in value)
    return isinstance(value, (schema.SchemaStruct, schema._ReadOnly))  # pylint: disable=protected-access


def _julia_sink(value: Any, sent: _Sent) -> Any:
    if isinstance(value, schema.Graph):
        raise TypeError(f"a {type(value).__name__} goes to Julia only by its sinks (its views or leaves)")
    if isinstance(value, tuple):
        return jl.MetacellsGraphsPy._bridge_tuple(jl.Vector([_julia_sink(entry, sent) for entry in value]))
    if isinstance(value, list):
        return jl.MetacellsGraphsPy._typed_vector(jl.Vector([_julia_sink(entry, sent) for entry in value]))
    if isinstance(value, schema.SchemaStruct):
        if id(value) not in sent:
            type_name = type(value).__name__
            message, buffers = schema.to_wire(value, name=type_name)
            julia_buffers = [np.frombuffer(buffer, dtype=np.uint8) for buffer in buffers]
            sent[id(value)] = (value, jl.MetacellsGraphsPy._bridge_from_wire(type_name, message, julia_buffers))
        return sent[id(value)][1]
    if isinstance(value, (schema.PartShape, schema.PartFields, schema.HeatmapSide)):
        raise TypeError(f"a {type(value).__name__} doesn't go to Julia by its leaves, since it holds its whole graph")
    fields = [_julia_field(value, name, sent) for name in type(value).__slots__]
    return getattr(jl.SomeGraphs, type(value).__name__)(*fields)


def _julia_field(view: Any, name: str, sent: _Sent) -> Any:
    value = getattr(view, name)
    if value is None:
        return None
    if not _is_sink(value):
        raise TypeError(f"the field {name} of a {type(view).__name__} is not a sink: {type(value).__name__}")
    return _julia_sink(value, sent)


def _python_buffers(buffers: Any) -> List[memoryview]:
    return [memoryview(np.asarray(buffer)) for buffer in buffers]
