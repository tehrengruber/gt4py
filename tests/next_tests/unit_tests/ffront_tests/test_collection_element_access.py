# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Field operators and programs accept the same element accesses on tuples and named collections."""

import linecache
from typing import NamedTuple

import pytest

import gt4py.next as gtx
from gt4py.next import errors
from gt4py.next.ffront.func_to_foast import FieldOperatorParser
from gt4py.next.ffront.func_to_past import ProgramParser


IDim = gtx.Dimension("IDim")
Field = gtx.Field[gtx.Dims[IDim], gtx.float64]
# The elements that are not accessed have another type, so that accessing the wrong element fails.
OtherField = gtx.Field[gtx.Dims[IDim], gtx.int32]


class Pair(NamedTuple):
    u: OtherField
    v: Field


Tuple = tuple[OtherField, Field]
NestedTuple = tuple[tuple[OtherField, Field], OtherField]


@gtx.field_operator
def identity(a: Field) -> Field:
    return a


_NAMESPACE = {
    "Field": Field,
    "OtherField": OtherField,
    "Pair": Pair,
    "Tuple": Tuple,
    "NestedTuple": NestedTuple,
    "identity": identity,
    "float64": gtx.float64,
    "int32": gtx.int32,
}


def _make_function(source: str):
    # The parsers read the source of the function, so register it like a file.
    filename = f"<{__name__}:{len(linecache.cache)}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(_NAMESPACE)
    exec(compile(source, filename, "exec"), namespace)
    return namespace["f"]


def _field_operator(annotation: str, expr: str):
    return _make_function(f"def f(t: {annotation}, i: int32) -> Field:\n    return {expr}\n")


def _program(annotation: str, expr: str):
    return _make_function(
        f"def f(t: {annotation}, i: int32, out: Field):\n    identity({expr}, out=out)\n"
    )


# Fields of named collections are accessed by name only.
_NOT_SUBSCRIPTABLE_PAIR = r"Values of type 'NamedTuple\{u: .*\}' can not be subscripted"


def _invalid_index(got: str) -> str:
    return rf"Tuples need to be indexed with literal integers in \[-2, 2\), got '{got}'"


@pytest.mark.parametrize(
    "annotation, expr, error",
    [
        ("Tuple", "t[1]", None),
        ("Tuple", "t[-1]", None),
        ("Tuple", "t[+1]", None),
        ("NestedTuple", "t[0][1]", None),
        ("NestedTuple", "t[-2][-1]", None),
        ("Pair", "t.v", None),
        ("Tuple", "t[2]", _invalid_index("2")),
        ("Tuple", "t[-3]", _invalid_index("-3")),
        ("Pair", "t[1]", _NOT_SUBSCRIPTABLE_PAIR),
        ("Tuple", "t[True]", _invalid_index("True")),
        ("Tuple", "t[i]", _invalid_index("i")),
        ("float64", "t[0]", r"Values of type 'float64' can not be subscripted"),
        ("Pair", "t.w", r"Object does not have attribute 'w'"),
        ("Tuple", "t.u", r"Object does not have attribute 'u'"),
    ],
)
@pytest.mark.parametrize(
    "make, parser",
    [
        (_field_operator, FieldOperatorParser),
        (_program, ProgramParser),
    ],
    ids=["field_operator", "program"],
)
def test_element_access(make, parser, annotation, expr, error):
    definition = make(annotation, expr)
    if error is None:
        parser.apply_to_function(definition)
    else:
        with pytest.raises(errors.DSLError, match=error):
            parser.apply_to_function(definition)
