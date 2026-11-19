"""
Test that the copies of compile tracing in ``dafpy`` and ``somegraphspy`` share their state.
"""

# pylint: disable=missing-function-docstring

from dafpy import compile_tracing as dafpy_compile_tracing
from somegraphspy import compile_tracing as somegraphspy_compile_tracing


def test_shared_state() -> None:
    assert dafpy_compile_tracing is not somegraphspy_compile_tracing
    assert dafpy_compile_tracing.STATE is somegraphspy_compile_tracing.STATE
    previous = dafpy_compile_tracing.set_handler("ErrorHandler")
    try:
        assert somegraphspy_compile_tracing.STATE.handler == "ErrorHandler"
        assert somegraphspy_compile_tracing.set_handler("IgnoreHandler") == "ErrorHandler"
        assert dafpy_compile_tracing.STATE.handler == "IgnoreHandler"
    finally:
        dafpy_compile_tracing.set_handler(previous)
