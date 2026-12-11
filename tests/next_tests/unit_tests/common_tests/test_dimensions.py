# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import io
import itertools
import pickle
import re
import sys
import types
from typing import Optional, Pattern

import numpy as np
import pytest

import gt4py.next.common as common
from gt4py import next as gtx
from gt4py.next.common import (
    CartesianDimension,
    Dimension,
    DimensionKind,
    Domain,
    Dimension,
    IndexRange,
    Infinity,
    UnitRange,
    index_range,
    promote_dims,
)

from next_tests.unit_tests.common_tests.dims import CARTESIAN_SHIFT_CASES


# The dimensions are declared here, not imported from `dims`, because the tests below check the
# module a dimension is declared in (its tag, and the pickled form of a definition).
class IDim(CartesianDimension):
    class Staggered(common.StaggeredDimension): ...


class JDim(CartesianDimension): ...


class KDim(CartesianDimension, kind=DimensionKind.VERTICAL):
    class Staggered(common.StaggeredDimension): ...


class ECDim(Dimension): ...


class V2E(Dimension, kind=DimensionKind.LOCAL): ...


class E2C2V(Dimension, kind=DimensionKind.LOCAL): ...


IHalfDim = IDim.Staggered


@pytest.mark.parametrize(
    "index_range_like", [(IDim, (2, 4)), (IDim, range(2, 4)), (IDim, UnitRange(2, 4))]
)
def test_index_range_like(index_range_like):
    assert index_range(index_range_like) == (IDim, UnitRange(2, 4))


@pytest.mark.parametrize(
    "selection, expected",
    [
        (IDim.at(3), "IDim=3"),
        (IDim.at(0, 9), "IDim=(0:9)"),
        (IDim.at(None, 3), "IDim=(-inf:3)"),
        (IDim.at(3, None), "IDim=(3:inf)"),
    ],
)
def test_index_selection_str(selection, expected):
    # a point and a range print alike, by the dimension's short name
    assert str(selection) == expected


class TestDimensionAt:
    def test_one_integer_is_a_point(self):
        point = IDim.at(3)
        assert point == IDim.at(3) and type(point) is common.IndexPoint
        assert point.dim is IDim and point.value == 3

    def test_a_dimension_has_no_instances(self):
        with pytest.raises(TypeError, match=r"cannot be instantiated.*IDim\.at\(3\)"):
            IDim(3)

    def test_a_plain_definition_makes_points_too(self):
        plain = common.plain_definition(IDim)
        assert plain.at(3) == IDim.at(3) and hash(plain.at(3)) == hash(IDim.at(3))
        assert plain.at(0, 10) == IDim.at(0, 10)

    @pytest.mark.parametrize("value", [0, -3, np.int32(5)])
    def test_point_is_absolute(self, value):
        assert IDim.at(value) == IDim.at(int(value))

    def test_point_on_a_staggered_dimension(self):
        assert IDim.Staggered.at(1).dim is IDim.Staggered

    @pytest.mark.parametrize(
        "args, expected",
        [
            ((0, 10), UnitRange(0, 10)),
            ((-5, -2), UnitRange(-5, -2)),
            ((None, 10), UnitRange(Infinity.NEGATIVE, 10)),
            ((0, None), UnitRange(0, Infinity.POSITIVE)),
            ((None, None), UnitRange.infinite()),
            ((UnitRange(2, 4),), UnitRange(2, 4)),
            ((range(2, 4),), UnitRange(2, 4)),
            ((range(2, 4, 1),), UnitRange(2, 4)),
        ],
    )
    def test_range(self, args, expected):
        assert IDim.at(*args) == IndexRange(IDim, expected)

    @pytest.mark.parametrize("args", [(), (0, 1, 2), (slice(0, 1),), ("0",), (1.0,), (0, "1")])
    def test_invalid_arguments(self, args):
        with pytest.raises(TypeError, match=r"'IDim.at\(\)' takes"):
            IDim.at(*args)

    def test_range_with_step(self):
        with pytest.raises(ValueError, match="step"):
            IDim.at(range(0, 10, 2))

    def test_not_visible_on_an_index(self):
        assert not hasattr(IDim.at(3), "at")

    def test_cannot_be_shadowed(self):
        with pytest.raises(TypeError, match="'at'"):

            class _Shadowing(Dimension):
                def at(self) -> None: ...


class TestIndexSelection:
    """A point (an `Dimension` instance) and a range on a dimension are read alike."""

    @pytest.mark.parametrize(
        "selection, value",
        [(IDim.at(3), 3), (IDim.at(3), 3), (IDim.at(0, 10), UnitRange(0, 10))],
    )
    def test_dim_and_value(self, selection, value):
        assert selection.dim is IDim and selection.value == value

    def test_index_slice(self):
        assert common.is_index_slice(slice(IDim.at(0), IDim.at(10)))
        assert common.is_index_slice(slice(IDim.at(0), None))
        assert common.is_index_slice(slice(None, IDim.at(10)))
        assert common.is_index_slice(slice(IDim.at(0), IDim.at(10), 1))
        assert not common.is_index_slice(slice(IDim.at(0), IDim.at(10), 2))
        assert not common.is_index_slice(slice(0, 10))
        assert not common.is_index_slice(slice(None))
        assert not common.is_index_slice(slice(IDim.at(0), 10))
        assert not common.is_index_slice(IDim.at(0))

    def test_index_slice_alias_is_lazy(self):
        # `slice` is not subscriptable at runtime, so the alias must never be evaluated
        assert common.IndexSlice.__name__ == "IndexSlice"
        assert common.IndexSlice[IDim] is not None


@pytest.mark.parametrize(
    "obj, expected",
    [
        (slice(IDim.at(1), IDim.at(3)), True),
        (slice(IDim.at(1), IDim.at(3), 1), True),
        (slice(IDim.at(1), None), True),
        (slice(None, IDim.at(3)), True),
        (slice(None, None), False),
        (slice(IDim.at(1), 7), False),
        (slice(IDim.at(1), IDim.at(3), 2), False),
        (IDim.at(1), False),
    ],
)
def test_is_index_slice(obj, expected):
    assert common.is_index_slice(obj) is expected


def dimension_promotion_cases() -> list[
    tuple[list[list[Dimension]], list[Dimension] | None, None | Pattern]
]:
    raw_list = [
        # list of list of dimensions, expected result, expected error message
        ([[IDim, JDim], [IDim]], [IDim, JDim], None),
        ([[JDim], [IDim, JDim]], [IDim, JDim], None),
        ([[JDim, KDim], [IDim, JDim]], [IDim, JDim, KDim], None),
        (
            [[IDim, JDim], [JDim, IDim]],
            None,
            "Dimensions 'JDim[horizontal], IDim[horizontal]' are not ordered correctly, expected 'IDim[horizontal], JDim[horizontal]'.",
        ),
        ([[JDim, KDim], [IDim, KDim]], [IDim, JDim, KDim], None),
        (
            [[KDim, JDim], [IDim, KDim]],
            None,
            "Dimensions 'KDim[vertical], JDim[horizontal]' are not ordered correctly, expected 'JDim[horizontal], KDim[vertical]'.",
        ),
        (
            [[JDim, V2E], [IDim, E2C2V, KDim]],
            None,
            "There are more than one dimension with DimensionKind 'LOCAL'.",
        ),
        ([[JDim, V2E], [IDim, KDim]], [IDim, JDim, V2E, KDim], None),
        # a dimension and its staggered counterpart must not be promoted into the same field
        (
            [[IDim], [IDim.Staggered]],
            None,
            "staggered counterpart must not appear together",
        ),
    ]
    return [
        ([[el for el in arg] for arg in args], [el for el in result] if result else result, msg)
        for args, result, msg in raw_list
    ]


@pytest.mark.parametrize("dim_list,expected_result,expected_error_msg", dimension_promotion_cases())
def test_dimension_promotion(
    dim_list: list[list[Dimension]],
    expected_result: Optional[list[Dimension]],
    expected_error_msg: Optional[str],
):
    if expected_result:
        assert promote_dims(*dim_list) == expected_result
    else:
        with pytest.raises(Exception) as exc_info:
            promote_dims(*dim_list)

        assert exc_info.match(re.escape(expected_error_msg))


def test_dimension_promotion_repeated_calls():
    I, K = IDim, KDim

    first = promote_dims([I], [K])
    first.append(JDim)

    assert promote_dims([I], [K]) == [I, K]
    for _ in range(2):
        with pytest.raises(ValueError, match="not ordered correctly"):
            promote_dims([K, I])
        with pytest.raises(ValueError, match="not ordered correctly"):
            common.check_dims([K, I])


@pytest.mark.parametrize("dim, offset, exp_codomain, exp_offset", CARTESIAN_SHIFT_CASES)
def test_cartesian_shift(dim, offset, exp_codomain, exp_offset):
    shift_offset, codomain = common.cartesian_shift(dim, offset)
    assert codomain == exp_codomain
    assert shift_offset == exp_offset and type(shift_offset) is int


class TestDimensionComparisonOperators:
    """Test Dimension comparison operators return correct Domain objects."""

    def test_gt(self):
        result = IDim > 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(4, Infinity.POSITIVE),))

    def test_ge(self):
        result = IDim >= 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(3, Infinity.POSITIVE),))

    def test_lt(self):
        result = IDim < 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(Infinity.NEGATIVE, 3),))

    def test_le(self):
        result = IDim <= 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(Infinity.NEGATIVE, 4),))

    def test_eq_int(self):
        result = IDim == 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(3, 4),))

    def test_ne_int(self):
        """Dimension.__ne__ with int raises NotImplementedError."""
        with pytest.raises(NotImplementedError):
            IDim != 3

    def test_reverse_gt(self):
        assert (5 > IDim) == (IDim < 5)

    def test_reverse_ge(self):
        assert (5 >= IDim) == (IDim <= 5)

    def test_reverse_lt(self):
        assert (5 < IDim) == (IDim > 5)

    def test_reverse_le(self):
        assert (5 <= IDim) == (IDim >= 5)

    def test_reverse_eq(self):
        assert (3 == IDim) == (IDim == 3)

    def test_reverse_ne(self):
        with pytest.raises(NotImplementedError):
            3 != IDim


class TestStaggered:
    def test_nested_class(self):
        assert KDim.Staggered.is_staggered() and not KDim.is_staggered()
        assert KDim.Staggered.staggered and not KDim.staggered
        assert KDim.flip_staggered() is KDim.Staggered
        assert KDim.Staggered.flip_staggered() is KDim
        assert KDim.Staggered.as_non_staggered() is KDim and KDim.as_non_staggered() is KDim
        assert KDim.Staggered.kind is DimensionKind.VERTICAL  # the axis's kind
        assert KDim.Staggered.qualname == "KDim"  # the axis's qualname, `staggered` tells apart
        assert KDim.Staggered.tag == f"{__name__}:KDim.Staggered"

    def test_a_staggered_dimension_is_an_axis_but_not_a_declared_one(self):
        assert isinstance(KDim.Staggered, common.CartesianDimensionDefinition)
        assert not issubclass(KDim.Staggered, common.CartesianDimension)
        assert not issubclass(KDim.Staggered, KDim)
        assert KDim.Staggered.Staggered is KDim  # the link back, not a doubly staggered one
        assert not hasattr(KDim.Staggered, "base") and not hasattr(KDim, "base")

    def test_staggering_is_opt_in(self):
        assert not hasattr(JDim, "Staggered")
        with pytest.raises(TypeError, match="has no staggered partner"):
            JDim.flip_staggered()
        with pytest.raises(TypeError, match="has no staggered partner"):
            JDim + 0.5

    @pytest.mark.parametrize("dim", [ECDim, V2E])
    def test_only_an_axis_can_be_staggered(self, dim):
        assert not hasattr(dim, "Staggered")
        assert not isinstance(dim, common.CartesianDimensionDefinition)
        assert not hasattr(dim, "flip_staggered") and not hasattr(dim, "staggered")

    @pytest.mark.parametrize(
        "source, match",
        [
            # nested in a mesh location, or in a staggered dimension
            (
                "class Redeclared(Dimension):\n    class Staggered(StaggeredDimension): ...",
                "must be the nested",
            ),
            ("class Redeclared(StaggeredDimension): ...", "must be declared as the nested"),
            ("class Redeclared(CartesianDimension):\n    Staggered = IDim", "must be the nested"),
            (
                "class Redeclared(CartesianDimension):\n    class Other(StaggeredDimension): ...",
                "must be declared as the nested",
            ),
            (
                "class Redeclared(CartesianDimension):\n    class Staggered(StaggeredDimension):\n        kind = DimensionKind.VERTICAL",
                "cannot declare a kind",
            ),
            (
                "class Redeclared(CartesianDimension):\n    class Staggered(StaggeredDimension):\n        x = 1",
                "declares 'x'",
            ),
            ("class Staggered(CartesianDimension): ...\nRedeclared = Staggered", "is reserved"),
        ],
    )
    def test_declaration_is_validated(self, source, match):
        with pytest.raises(TypeError, match=match):
            _redeclare(source)

    def test_a_staggered_class_outside_an_axis_is_rejected_on_use(self):
        dim = _redeclare(
            "class Plain:\n    class Staggered(StaggeredDimension): ...\nRedeclared = Plain.Staggered"
        )
        with pytest.raises(TypeError, match="is not the nested 'Staggered' class"):
            dim.flip_staggered()
        with pytest.raises(TypeError, match="is not the nested 'Staggered' class"):
            hash(dim)

    def test_the_partner_is_fixed(self):
        with pytest.raises(AttributeError, match="fixed by its declaration"):
            KDim.Staggered = IDim
        with pytest.raises(AttributeError, match="fixed by its declaration"):
            del KDim.Staggered

    def test_plain_definitions(self):
        k = common.plain_definition(KDim)
        assert type(k) is common.CartesianDimensionDefinition and not k.staggered
        assert k.flip_staggered() == KDim.Staggered
        assert type(k.flip_staggered()) is common.CartesianDimensionDefinition
        assert k.flip_staggered().flip_staggered() == k
        assert k.flip_staggered().as_non_staggered() == k
        # a plain definition does not know whether its class declares a partner
        assert common.plain_definition(JDim).flip_staggered().tag == f"{__name__}:JDim.Staggered"

    def test_pickles_by_reference(self):
        assert pickle.loads(pickle.dumps(KDim.Staggered)) is KDim.Staggered
        field = gtx.as_field([KDim.Staggered], np.arange(3.0))
        assert pickle.loads(pickle.dumps(field)).domain.dims == (KDim.Staggered,)


class TestDimensionDefinition:
    def test_tag_format(self):
        assert IDim.tag == f"{__name__}:IDim"

    def test_a_class_is_its_definition(self):
        assert isinstance(IDim, common.DimensionDefinition)
        assert isinstance(IDim, common.CartesianDimensionDefinition)
        assert (IDim.module, IDim.qualname, IDim.kind, IDim.staggered) == (
            __name__,
            "IDim",
            DimensionKind.HORIZONTAL,
            False,
        )
        assert not isinstance(ECDim, common.CartesianDimensionDefinition)
        assert (ECDim.module, ECDim.qualname, ECDim.kind) == (__name__, "ECDim", "horizontal")

    def test_fields(self):
        definition = common.plain_definition(KDim.Staggered)
        assert type(definition) is common.CartesianDimensionDefinition
        assert definition.kind is common.DimensionKind.VERTICAL
        assert definition.staggered is True and definition.qualname == "KDim"
        assert definition.flip_staggered() == KDim
        assert type(definition.flip_staggered()) is common.CartesianDimensionDefinition

    def test_from_tag(self):
        for dim in (ECDim, V2E):
            assert common.DimensionDefinition.from_tag(dim.tag, dim.kind) == dim
        # only a non-axis: `staggered` is not in a tag
        assert common.DimensionDefinition.from_tag(IDim.tag, IDim.kind) != IDim

    def test_pickles_by_value(self):
        definition = common.plain_definition(KDim.Staggered)
        data = pickle.dumps(definition)
        assert __name__.encode() in data  # the tag is a string in the stream...
        assert pickle.loads(data) == definition

        class _NoGlobals(pickle.Unpickler):
            def find_class(self, module, name):
                # ...and no class other than the definition's own machinery is referenced
                assert module.startswith("gt4py.") or module in ("builtins", "copyreg"), module
                return super().find_class(module, name)

        assert _NoGlobals(io.BytesIO(data)).load() == definition

    def test_plain_definition_pickler(self):
        buffer = io.BytesIO()
        common.PlainDefinitionPickler(buffer).dump([IDim, KDim.Staggered, Dimension])
        loaded = pickle.loads(buffer.getvalue())
        assert [type(d) for d in loaded[:2]] == [common.CartesianDimensionDefinition] * 2
        assert loaded[:2] == [IDim, KDim.Staggered]
        assert loaded[2] is Dimension  # a declaration base by reference

    def test_an_axis_is_never_equal_to_a_non_axis(self):
        assert common.DimensionDefinition(__name__, "IDim", "horizontal") != IDim
        assert common.CartesianDimensionDefinition(__name__, "ECDim", "horizontal") != ECDim

    def test_a_cartesian_axis_is_not_local(self):
        with pytest.raises(TypeError, match="cannot have kind 'local'"):
            exec(
                "class LocalAxis(CartesianDimension, kind=DimensionKind.LOCAL): ...",
                {"CartesianDimension": CartesianDimension, "DimensionKind": common.DimensionKind},
            )

    def test_must_be_declared_at_module_level(self):
        with pytest.raises(TypeError, match="must be declared at module level"):

            class _Local(CartesianDimension): ...

    @pytest.mark.parametrize(
        "make",
        [
            lambda: common.DimensionMeta("Made", (CartesianDimension,), {}),
            lambda: type(IDim)("Made", (Dimension,), {"__module__": __name__}),
            lambda: types.new_class("Made", (Dimension,)),
        ],
    )
    def test_must_be_declared_with_a_class_statement(self, make):
        with pytest.raises(TypeError, match="must be declared with a 'class' statement"):
            make()

    @pytest.mark.parametrize(
        "body, match",
        [
            ("def helper(self): ...", "declares 'helper'"),
            ("size = 3", "declares 'size'"),
            ("x: int", "declares '__annotat"),
            ("__slots__ = ('x',)", "cannot declare '__slots__'"),
            ("kind = (lambda: __class__, DimensionKind.VERTICAL)[1]", "declares '__classcell__'"),
        ],
    )
    def test_body_must_be_empty(self, body, match):
        with pytest.raises(TypeError, match=match):
            _redeclare(f"class Redeclared(CartesianDimension):\n    {body}")

    def test_body_may_have_a_docstring_the_kind_and_a_staggered_partner(self):
        dim = _redeclare(
            "class Redeclared(CartesianDimension):\n"
            "    'A documented dimension.'\n"
            "    kind = DimensionKind.VERTICAL\n"
            "    __slots__ = ()\n"
            "    class Staggered(StaggeredDimension): ...\n"
        )
        assert dim.kind is common.DimensionKind.VERTICAL
        assert dim.Staggered.kind is common.DimensionKind.VERTICAL

    def test_kind_is_normalized_and_fixed(self):
        dim = _redeclare("class Redeclared(Dimension, kind='local'): ...")
        assert dim.kind is common.DimensionKind.LOCAL
        with pytest.raises(ValueError, match="not a valid DimensionKind"):
            _redeclare("class Redeclared(Dimension, kind='diagonal'): ...")
        with pytest.raises(AttributeError, match="cannot be changed"):
            dim.kind = common.DimensionKind.VERTICAL

    @pytest.mark.parametrize("name", ["__module__", "__qualname__", "__name__"])
    def test_names_are_fixed(self, name):
        dim = _redeclare("class Redeclared(Dimension): ...")
        tag = dim.tag
        with pytest.raises(AttributeError, match="cannot be renamed"):
            setattr(dim, name, "other")
        with pytest.raises(AttributeError, match="cannot be renamed"):
            delattr(dim, name)
        assert dim.tag == tag and "Redeclared" in repr(dim)

    def test_kind_cannot_be_deleted(self):
        dim = _redeclare("class Redeclared(Dimension, kind='vertical'): ...")
        with pytest.raises(AttributeError, match="cannot be changed"):
            del dim.kind
        assert dim.kind is common.DimensionKind.VERTICAL

    @pytest.mark.parametrize(
        "bases", ["IDim", "Mixin, Dimension", "CartesianDimension, StaggeredDimension"]
    )
    def test_must_subclass_one_declaration_base(self, bases):
        with pytest.raises(TypeError, match="must subclass exactly one"):
            _redeclare(f"class Mixin: ...\nclass Redeclared({bases}): ...")

    @pytest.mark.parametrize("base", [Dimension, CartesianDimension, common.StaggeredDimension])
    def test_declaration_bases_are_not_dimensions(self, base):
        from gt4py.next import fingerprinting

        with pytest.raises(TypeError, match="base class for declaring dimensions"):
            common.plain_definition(base)
        with pytest.raises(ValueError, match="not their base classes"):
            Domain(dims=(base,), ranges=(UnitRange(0, 3),))
        assert base == base and base != IDim and hash(base) == hash(base)
        assert repr(base) == f"{base.__module__}:{base.__qualname__}[horizontal]"
        # e.g. in an annotation of a fingerprinted function
        assert fingerprinting.strict_fingerprinter(base)
        assert fingerprinting.strict_fingerprinter(type[base])
        assert fingerprinting.strict_fingerprinter(list[type[base]])
        assert pickle.loads(pickle.dumps(base)) is base

    def test_declaration_bases_cannot_be_staggered(self):
        with pytest.raises(TypeError, match="not a Cartesian axis"):
            CartesianDimension + 1


def _redeclare(
    source: str = "class Redeclared(CartesianDimension): ...",
) -> common.DimensionDefinition:
    """Run the declaration of `Redeclared` again, as a re-run notebook cell would."""
    namespace = {
        "__name__": __name__,
        "CartesianDimension": CartesianDimension,
        "StaggeredDimension": common.StaggeredDimension,
        "Dimension": Dimension,
        "DimensionKind": common.DimensionKind,
        "IDim": IDim,
    }
    exec(source, namespace)
    return namespace["Redeclared"]


class TestDimensionEquality:
    def test_a_redeclared_dimension_is_an_equal_dimension(self):
        source = (
            "class Redeclared(CartesianDimension):\n    class Staggered(StaggeredDimension): ..."
        )
        first, second = _redeclare(source), _redeclare(source)
        assert first is not second  # no registry: a new class
        assert first == second and not first != second
        assert hash(first) == hash(second)
        assert {first: 1}[second] == 1
        assert first.Staggered == second.Staggered and first.Staggered != first
        assert hash(first.Staggered) == hash(second.Staggered)
        # points compare by their dimension's fields too
        assert first.at(3) == second.at(3) and hash(first.at(3)) == hash(second.at(3))

    @pytest.mark.parametrize(
        "source",
        [
            "class Redeclared(CartesianDimension, kind=DimensionKind.VERTICAL): ...",
            "class Redeclared(Dimension): ...",
        ],
    )
    def test_a_different_kind_or_axis_is_a_different_dimension(self, source):
        first, other = _redeclare(), _redeclare(source)
        assert first != other and not first == other
        assert first.at(3) != other.at(3)

    def test_a_different_name_is_a_different_dimension(self):
        assert IDim != JDim and not IDim == JDim
        assert KDim != KDim.Staggered

    def test_pickled_by_reference(self):
        for dim in (IDim, KDim.Staggered, V2E, Dimension):
            assert pickle.loads(pickle.dumps(dim)) is dim

    def test_with_an_integer_a_domain(self):
        assert (IDim == 3) == Domain(dims=(IDim,), ranges=(UnitRange(3, 4),))

    @pytest.mark.parametrize("dim", [IDim, KDim.Staggered, V2E])
    def test_a_class_equals_and_hashes_like_its_plain_definition(self, dim):
        plain = common.plain_definition(dim)
        assert not isinstance(plain, common.DimensionMeta)
        for a, b in ((plain, dim), (dim, plain)):
            assert a == b and not a != b
            assert a in [b] and a in {b} and {b: 1}[a] == 1
        assert hash(plain) == hash(dim)
        assert plain != JDim and JDim != plain

    def test_repr_is_distinct_from_the_class(self):
        definition = common.plain_definition(IDim)
        assert repr(definition) == f"CartesianDimensionDefinition({IDim.tag}, horizontal)"
        assert repr(definition) != repr(IDim)
        assert str(definition) == str(IDim) == "IDim[horizontal]"  # the display form is shared

    def test_equal_definitions_need_not_be_the_same_object(self):
        definition = common.plain_definition(KDim.Staggered)
        rebuilt = [
            common.CartesianDimensionDefinition(*definition._identity_key()),
            pickle.loads(pickle.dumps(definition)),
            common.CartesianDimensionDefinition(__name__, "KDim", "vertical").flip_staggered(),
        ]
        for other in rebuilt:
            assert other is not definition
            assert other == definition and not other != definition
            assert hash(other) == hash(definition) and {definition: 1}[other] == 1

    def test_plain_definitions_are_immutable(self):
        definition = common.plain_definition(IDim)
        with pytest.raises(AttributeError, match="immutable"):
            definition.kind = common.DimensionKind.VERTICAL
        with pytest.raises(AttributeError, match="immutable"):
            del definition.qualname

    def test_construction_is_validated(self):
        definition = common.plain_definition(IDim)
        # a string kind is coerced to the enum
        coerced = common.CartesianDimensionDefinition(
            definition.module, definition.qualname, "horizontal"
        )
        assert coerced == definition and coerced.kind is common.DimensionKind.HORIZONTAL
        with pytest.raises(ValueError, match="not a valid DimensionKind"):
            common.CartesianDimensionDefinition(definition.module, definition.qualname, "sideways")
        with pytest.raises(ValueError, match="cannot have kind 'local'"):
            common.CartesianDimensionDefinition(definition.module, definition.qualname, "local")
        with pytest.raises(TypeError, match="must be a 'bool'"):
            common.CartesianDimensionDefinition(
                definition.module, definition.qualname, "horizontal", "staggered"
            )
        with pytest.raises(TypeError, match="Invalid dimension module or qualname"):
            common.DimensionDefinition(definition.module, None, "horizontal")

    def test_hash_is_not_pickled(self):
        definition = common.plain_definition(IDim)
        hash(definition)
        assert b"_hash" not in pickle.dumps(definition)
        assert hash(definition) == hash(pickle.loads(pickle.dumps(definition)))

    @pytest.mark.parametrize("dim", [IDim, KDim.Staggered])
    def test_fingerprint_and_content_hash_of_a_class_and_its_plain_value(self, dim):
        from gt4py.eve import utils as eve_utils
        from gt4py.next import fingerprinting
        from gt4py.next.type_system import type_specifications as ts

        plain = common.plain_definition(dim)
        for fingerprint in (
            fingerprinting.strict_fingerprinter,
            fingerprinting.lenient_fingerprinter,
        ):
            assert fingerprint(dim) == fingerprint(plain)
        dtype = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)

        def content_hash(d):
            return eve_utils.content_hash(
                [ts.FieldType(dims=[d], dtype=dtype), d],
                ignore_identity=True,
                pickler_type=common.PlainDefinitionPickler,
            )

        assert content_hash(dim) == content_hash(plain)

    def test_staggering_of_a_plain_definition_is_a_field(self):
        plain = common.CartesianDimensionDefinition(__name__, "KDim", "vertical", staggered=True)
        assert plain == KDim.Staggered and plain.is_staggered()
        assert plain.flip_staggered() == KDim
        # not from the name
        assert (
            common.CartesianDimensionDefinition(__name__, "KDim.Staggered", "vertical")
            != KDim.Staggered
        )

    def test_a_spawn_worker_main_is_the_main_module(self):
        dim = _redeclare_in("__mp_main__")
        assert dim.module == "__main__"
        assert dim == common.CartesianDimensionDefinition("__main__", "Redeclared", "horizontal")


def _redeclare_in(module: str) -> common.DimensionDefinition:
    namespace = {"__name__": module, "CartesianDimension": CartesianDimension}
    exec("class Redeclared(CartesianDimension): ...", namespace)
    return namespace["Redeclared"]


class TestCodegenName:
    """`codegen_name` must be injective: a collision means two dimensions sharing a symbol."""

    @pytest.mark.parametrize(
        "tag, expected",
        [
            ("IDim", "IDim"),
            ("mod.V2E.Local", "mod_dV2E_dLocal"),
            ("mod:V2E.Local", "mod_cV2E_dLocal"),
            ("a.b_c", "a_db_uc"),
            ("a_b.c", "a_ub_dc"),
            ("my__mod.X", "my_u_umod_dX"),
            ("_CONST_DIM", "_uCONST_uDIM"),
            ("pkg:K.Staggered", "pkg_cK_dStaggered"),
        ],
    )
    def test_known_values(self, tag, expected):
        assert common.codegen_name(tag) == expected

    def test_injective_on_escape_lookalikes(self):
        """Tags that look like the escape sequences themselves must still be told apart."""
        tags = ["_u", "_d", "_c", "_l", "_r", "a_ud.b", "_ud_du", "..", "__", "[]", "a[b.c]"]
        tags += ["_l[_r]", "a:_c", "u", ".", "_"]
        assert len({common.codegen_name(tag) for tag in tags}) == len(tags)

    def test_output_is_a_valid_identifier(self):
        for tag in ["mod.V2E.Local", "a.b_c", "_CONST_DIM", "pkg.sub.Dim", "mod:K.Staggered"]:
            assert re.fullmatch(r"[A-Za-z_]\w*", common.codegen_name(tag)), tag

    def test_injective_exhaustively(self):
        """
        Exhaustive over the characters that can actually collide, to a length that covers
        every interaction between them.

        The naive scheme -- `_` -> `__` then `.` -> `_` -- fails this with 686 collisions,
        because a dot becomes a single underscore and `'..'` collides with an escaped `'_'`.
        """
        # every character a tag can contain that needs escaping, plus the escape letters
        alphabet = "a._:[]udclr"
        seen: dict[str, str] = {}
        for length in range(1, 5):
            for tag in map("".join, itertools.product(alphabet, repeat=length)):
                mangled = common.codegen_name(tag)
                assert mangled not in seen, (
                    f"collision: {seen.get(mangled)!r} and {tag!r} both map to {mangled!r}"
                )
                seen[mangled] = tag
        assert len(seen) == sum(len(alphabet) ** n for n in range(1, 5))


class TestCartesianIndex:
    def test_axis_levels(self):
        assert issubclass(IDim, common.CartesianDimension)
        assert issubclass(common.CartesianDimension, Dimension) and issubclass(
            common.StaggeredDimension, Dimension
        )
        assert isinstance(IDim, common.CartesianDimensionDefinition)
        assert not isinstance(ECDim, common.CartesianDimensionDefinition)

    @pytest.mark.parametrize("dim", [IDim, IHalfDim])
    def test_shift_along_an_axis(self, dim):
        assert (dim + 1).codomain is dim
        assert (dim - 1).codomain is dim
        assert (dim + 0.5).codomain is dim.flip_staggered()

    @pytest.mark.parametrize("dim", [ECDim, V2E])
    @pytest.mark.parametrize("op", [lambda d: d + 1, lambda d: d - 1, lambda d: d + 0.5])
    def test_no_index_arithmetic_off_an_axis(self, dim, op):
        with pytest.raises(TypeError, match="is not a Cartesian axis"):
            op(dim)

    def test_comparisons_stay_on_every_dimension(self):
        # `concat_where(EdgeDim < n, ...)` over a mesh location must keep working
        assert (ECDim < 5) == Domain(
            dims=(ECDim,), ranges=(UnitRange(common.Infinity.NEGATIVE, 5),)
        )
        assert (ECDim == 3) == Domain(dims=(ECDim,), ranges=(UnitRange(3, 4),))


def test_a_dimension_fingerprint_includes_its_definition():
    # `kind` sets the layout order and a Cartesian axis allows index arithmetic, so a dimension
    # redefined under the same name with another one (a re-run notebook cell) must not reuse
    # cached stages or artifacts; a staggered dimension follows its base.
    from gt4py.next import fingerprinting

    def declare(source: str) -> type:
        namespace = {"__name__": __name__, "common": common}
        exec(source, namespace)
        return namespace["Redefined"]

    horizontal = declare("class Redefined(common.CartesianDimension): ...")
    vertical = declare(
        "class Redefined(common.CartesianDimension, kind=common.DimensionKind.VERTICAL): ..."
    )
    fingerprint = fingerprinting.lenient_fingerprinter
    assert fingerprint(horizontal) != fingerprint(vertical)
    assert fingerprint(horizontal) != fingerprint(declare("class Redefined(common.Dimension): ..."))
    assert fingerprint(horizontal) == fingerprint(
        declare("class Redefined(common.CartesianDimension): ...")
    )
    assert fingerprinting.strict_fingerprinter(KDim) == fingerprinting.strict_fingerprinter(KDim)
