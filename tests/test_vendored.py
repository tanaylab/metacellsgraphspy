"""
Test the module vendored from metacellsgraphsts.
"""

import os

import somegraphspy as sg

import metacellsgraphspy as mg


def _source_lines(package_file: str) -> list[str]:
    """
    The lines of the ``vendored/SOURCE`` of the package of the ``package_file``.
    """
    with open(os.path.join(os.path.dirname(package_file), "vendored", "SOURCE"), encoding="utf8") as file:
        return file.read().splitlines()


def test_same_somegraphsts_commit() -> None:
    """
    The vendored module's fronts import somegraphspy's names, so metacellsgraphsts must vendor the somegraphsts commit
    which the installed somegraphspy vendors.
    """
    lines = _source_lines(mg.__file__)
    assert lines[0].startswith("metacellsgraphsts ")
    assert lines[1].startswith("somegraphsts ")
    assert lines[1] == _source_lines(sg.__file__)[0]
