# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import enum
import functools
import pickle
import re
import types
from collections.abc import Iterable, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Generic,
    Literal,
    NamedTuple,
    NoReturn,
    Optional,
    TypeAlias,
    TypeGuard,
    TypeVar,
    TypeVarTuple,
    Unpack,
    cast,
    overload,
)

from typing_extensions import Protocol, TypeIs

from gt4py._core import definitions as core_defs
from gt4py.eve import utils
from gt4py.eve.type_definitions import StrEnum
from gt4py.next.common import ranges


if TYPE_CHECKING:
    from gt4py.next.common import connectivities, domains
else:
    # An import cycle: the `Dimension` operators build objects of higher layers (`I < 1` a
    # `Domain`, `I + 1` a `Connectivity`). Importing them lazily only hides it (also from `tach`).
    # TODO(egparedes): break the cycle, e.g. by registering the operators from outside, as done
    #   for the fbuiltins.
    connectivities = utils.lazy_import_module(".connectivities")
    domains = utils.lazy_import_module(".domains")


DimT = TypeVar("DimT", bound="Dimension")  # , covariant=True)


DimT_co = TypeVar("DimT_co", bound="Dimension", covariant=True)


ShapeTs = TypeVarTuple("ShapeTs")


class Dims(tuple[Unpack[ShapeTs]]): ...


DimsT = TypeVar("DimsT", bound=Dims, covariant=True)


_T = TypeVar("_T")


DomainDimT = TypeVar("DomainDimT", bound="Dimension")


Tag: TypeAlias = str


@enum.unique
class DimensionKind(StrEnum):
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"
    LOCAL = "local"

    def __str__(self) -> str:
        return self.value


_DIM_KIND_ORDER = {DimensionKind.HORIZONTAL: 0, DimensionKind.LOCAL: 1, DimensionKind.VERTICAL: 2}


class DimensionDefinition:
    """
    The definition of a dimension: what identifies it, without the class that declared it.

    A dimension class *is* a definition: its metaclass `IndexType` subclasses this class, so the
    toolchain is typed against `DimensionDefinition` and takes classes as they are. A plain instance
    is the same definition without the class, e.g. after pickling for a compile worker or when
    parsed from the IR. A class and a plain definition with the same fields compare and hash equal.
    A Cartesian axis is a `CartesianDimensionDefinition`.

    Examples:
        >>> class Cell(Index): ...
        >>> plain = DimensionDefinition(Cell.module, "Cell", DimensionKind.HORIZONTAL)
        >>> plain
        DimensionDefinition(gt4py.next.common.dimensions:Cell, horizontal)
        >>> plain == Cell, hash(plain) == hash(Cell)
        (True, True)
        >>> str(plain)  # the display form, same as the class's
        'Cell[horizontal]'
    """

    module: str
    qualname: str
    kind: DimensionKind

    def __init__(self, module: str, qualname: str, kind: DimensionKind | str) -> None:
        if not isinstance(module, str) or not isinstance(qualname, str):
            raise TypeError(f"Invalid dimension module or qualname: {module!r}, {qualname!r}.")
        object.__setattr__(self, "module", module)
        object.__setattr__(self, "qualname", qualname)
        object.__setattr__(self, "kind", DimensionKind(kind))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"'{type(self).__name__}' is immutable.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"'{type(self).__name__}' is immutable.")

    def _fields(self) -> tuple[Any, ...]:
        return (self.module, self.qualname, self.kind)

    @property
    def full_qualname(self) -> str:
        """The qualified name of the declaring class, e.g. `K.Staggered` (`qualname` is `K`)."""
        return self.qualname

    @property
    def tag(self) -> Tag:
        """The dimension's IR spelling: `module:full_qualname`."""
        return f"{self.module}:{self.full_qualname}"

    # All fields: the same qualified name with e.g. another kind is another dimension. An axis has
    # one more field (`staggered`), so it is never equal to a dimension that is not one.
    def _identity_key(self) -> tuple[Any, ...]:
        return self._fields()

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, DimensionDefinition):
            return self._identity_key() == other._identity_key()
        return NotImplemented

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __hash__(self) -> int:
        return hash(self._identity_key())

    def __str__(self) -> str:
        # the display form, same as `str()` of the class
        return f"{self.full_qualname}[{self.kind}]"

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.tag}, {self.kind})"

    @classmethod
    def from_tag(cls, tag: Tag, kind: DimensionKind) -> DimensionDefinition:
        """Rebuild a plain (non-axis) definition from a tag."""
        module, sep, qualname = tag.partition(":")
        if not sep or not module or not qualname or ":" in qualname:
            raise ValueError(f"'{tag}' is not a dimension tag ('module:qualname').")
        return cls(module, qualname, kind)


#: The name of the nested class declaring an axis's staggered partner.
_STAGGERED_NAME: Final = "Staggered"


class CartesianDimensionDefinition(DimensionDefinition):
    """
    The definition of a Cartesian axis (a `CartesianIndex`) or of its staggered partner.

    Both partners have the axis's `qualname`; `staggered` tells them apart. On a plain definition,
    `flip_staggered` toggles it.

    Examples:
        >>> k = CartesianDimensionDefinition("pkg", "K", DimensionKind.VERTICAL)
        >>> k.flip_staggered()
        CartesianDimensionDefinition(pkg:K.Staggered, vertical)
        >>> k.flip_staggered().flip_staggered() == k
        True
    """

    staggered: bool

    def __init__(
        self, module: str, qualname: str, kind: DimensionKind | str, staggered: bool = False
    ) -> None:
        super().__init__(module, qualname, kind)
        if not isinstance(staggered, bool):
            raise TypeError(f"'staggered' must be a 'bool', got {staggered!r}.")
        if self.kind is DimensionKind.LOCAL:
            raise ValueError(f"A Cartesian axis cannot have kind 'local': '{module}:{qualname}'.")
        object.__setattr__(self, "staggered", staggered)

    def _fields(self) -> tuple[Any, ...]:
        return (self.module, self.qualname, self.kind, self.staggered)

    @property
    def full_qualname(self) -> str:
        return f"{self.qualname}.{_STAGGERED_NAME}" if self.staggered else self.qualname

    def is_staggered(self) -> bool:
        return self.staggered

    def flip_staggered(self) -> CartesianDimensionDefinition:
        """The staggered partner of an axis, or the axis of a staggered dimension."""
        return CartesianDimensionDefinition(
            self.module, self.qualname, self.kind, not self.staggered
        )

    def as_non_staggered(self) -> CartesianDimensionDefinition:
        """The axis of a staggered dimension, the dimension itself otherwise."""
        return self.flip_staggered() if self.is_staggered() else self


def _axis_of(dim: DimensionDefinition) -> DimensionDefinition:
    """The axis of a staggered `dim`, `dim` itself otherwise (any dimension)."""
    return dim.as_non_staggered() if isinstance(dim, CartesianDimensionDefinition) else dim


_DECLARATION_BASE_NAMES: Final = frozenset({"Index", "CartesianIndex", "StaggeredIndex"})


def is_declaration_base(dim: DimensionDefinition) -> bool:
    """Whether `dim` is one of the classes of this module that dimensions are declared from."""
    return (
        isinstance(dim, IndexType)
        and dim.__module__ == __name__
        and dim.__qualname__ in _DECLARATION_BASE_NAMES
    )


#: The names a dimension declaration may have in its class body, besides those Python sets.
#: Not `__classcell__`: Python adds it only for a body that refers to `__class__` or calls
#: `super()`. `__classdictcell__` is never in an empty body either, but harmless, and Python
#: 3.14 adds it for a method, which would hide the specific error for one named `at`.
_DECLARATION_NAMES: Final = frozenset(
    {
        "kind",
        "__module__",
        "__qualname__",
        "__doc__",
        "__slots__",
        "__firstlineno__",
        "__static_attributes__",
        "__classdictcell__",
        "__orig_bases__",
        "__type_params__",
    }
)

#: Class attributes of a dimension class holding (part of) its definition, see `IndexType`.
#: The enclosing axis of a nested `Staggered` class, see `IndexType.__set_name__`.
_AXIS_ATTR: Final = "_gt_staggered_axis_"
_HASH_ATTR: Final = "_gt_dimension_hash_"


# NOTE: `DimensionDefinition` first, so that its `__init__` would be found before `type`'s: it is
# restated below as `type.__init__`. The plain fields are properties derived from the class.
class IndexType(DimensionDefinition, type):
    """
    The metaclass of all dimension classes: a dimension class *is* its definition.

    The fields of `DimensionDefinition` are read-only properties derived from the class, and
    equality and hashing are by these fields. A dimension declared again, e.g. in a re-run notebook
    cell, is a new class equal to the old one. With an integer, `==` builds a `Domain`, like the
    ordering operators (`I < 5`); `I + 1` a Cartesian shift.
    """

    kind: DimensionKind

    __init__ = type.__init__  # type: ignore[assignment] # never `DimensionDefinition.__init__`

    def __new__(
        mcs, name: str, bases: tuple[type, ...], namespace: dict[str, Any], /, **kwargs: Any
    ) -> IndexType:
        # NOTE: a `class` statement puts `__qualname__` in the namespace, a plain call of the
        # metaclass (e.g. in a factory function) does not. Classes made that way could share a
        # tag while being meant as different dimensions. This guards against accidents only.
        if "__qualname__" not in namespace:
            raise TypeError(
                f"Dimension '{name}' must be declared with a 'class' statement: a dimension's"
                " tag is its qualified name, which has to name one declaration."
            )
        if namespace.get("__module__") != __name__:
            # NOTE: a dimension is what its definition holds, a plain definition has nothing else.
            # `tag` and `at` have their own errors; a nested `Staggered` is checked in
            # `CartesianIndex.__init_subclass__`.
            if extra := namespace.keys() - _DECLARATION_NAMES - {"tag", "at", _STAGGERED_NAME}:
                hint = (
                    " ('__classcell__' comes from a use of '__class__' or 'super()')"
                    if "__classcell__" in extra
                    else ""
                )
                raise TypeError(
                    f"Dimension '{name}' declares {', '.join(sorted(map(repr, extra)))}{hint}:"
                    " the body of a dimension class must be empty, apart from a docstring,"
                    " 'kind' and a nested 'Staggered' class."
                )
            if namespace.get("__slots__", ()) != ():
                raise TypeError(f"Dimension '{name}' cannot declare '__slots__' other than '()'.")
        return super().__new__(mcs, name, bases, namespace, **kwargs)

    # --- the fields of the definition ---

    @property  # type: ignore[override] # a read-only field
    def module(cls) -> str:
        return cls.__module__

    @property  # type: ignore[override] # a read-only field
    def qualname(cls) -> str:
        return cls.__qualname__

    def _identity_key(cls) -> tuple[Any, ...]:
        if is_declaration_base(cls):
            # not a dimension: equal only to itself (a plain module is never `None`)
            return (None, cls.__qualname__)
        return super()._identity_key()

    def __hash__(cls) -> int:
        # NOTE: cached in the class's own `__dict__`, never inherited from a base class
        if (result := cls.__dict__.get(_HASH_ATTR)) is None:
            result = hash(cls._identity_key())
            type.__setattr__(cls, _HASH_ATTR, result)
        return result

    def __set_name__(cls, owner: type, name: str) -> None:
        # Python calls this on a class nested in a class body, once the enclosing class exists:
        # it links the nested `Staggered` to its axis.
        if not issubclass(cls, StaggeredIndex) or is_declaration_base(cls):
            return
        if (
            name != _STAGGERED_NAME
            or not isinstance(owner, IndexType)
            or not issubclass(owner, CartesianIndex)
            or cls.__qualname__ != f"{owner.__qualname__}.{_STAGGERED_NAME}"
            or cls.__bases__ != (StaggeredIndex,)
            or _AXIS_ATTR in cls.__dict__
        ):
            raise TypeError(
                f"'{cls.__qualname__}' must be the nested 'Staggered' class of a 'CartesianIndex',"
                " declared in its body and subclassing 'StaggeredIndex' only."
            )
        type.__setattr__(cls, _AXIS_ATTR, owner)

    # --- immutability ---

    def _check_not_in_definition(cls, name: str) -> None:
        if name == "kind":
            raise AttributeError(
                f"The kind of dimension '{cls.__qualname__}' cannot be changed after its declaration."
            )
        if name in ("__module__", "__qualname__", "__name__"):
            # the definition, and with it the tag, keeps the names of the declaration
            raise AttributeError(
                f"Dimension '{cls.__qualname__}' cannot be renamed after its declaration."
            )
        if name in (_STAGGERED_NAME, _AXIS_ATTR, _HASH_ATTR):
            raise AttributeError(
                f"The staggered partner of '{cls.__qualname__}' is fixed by its declaration."
            )

    def __setattr__(cls, name: str, value: Any) -> None:
        cls._check_not_in_definition(name)
        type.__setattr__(cls, name, value)

    def __delattr__(cls, name: str) -> None:
        # deleting e.g. `kind` would uncover the inherited value
        cls._check_not_in_definition(name)
        type.__delattr__(cls, name)

    @property
    def value(cls) -> NoReturn:
        """
        Reject `SomeDim.value`: a dimension's name is `tag`, `value` is an index position.

        Without this the read would silently return the slot descriptor of the instance attribute.
        """
        raise AttributeError(
            f"'{cls.__qualname__}' is a dimension and has no 'value': its name is '.tag',"
            f" and an *index* into it -- '{cls.__qualname__}(0)' -- is what has '.value'."
        )

    def __repr__(cls) -> str:
        if is_declaration_base(cls):
            return type.__repr__(cls)
        return f"{cls.tag}[{cls.kind}]"

    def __str__(cls) -> str:
        # the unqualified name, for readable diagnostics; `repr` has the full tag
        if is_declaration_base(cls):
            return type.__repr__(cls)
        return f"{cls.__qualname__}[{cls.kind}]"

    # The self-type is an unbounded `TypeVar` (as in typeshed's `EnumMeta.__iter__`), because mypy
    # rejects a bound one: it is not a supertype of the metaclass.
    @overload
    def at(cls: type[_T], value: IntIndex, /) -> _T: ...
    @overload
    def at(
        cls, start: Optional[IntIndex], stop: Optional[IntIndex], /
    ) -> IndexRange[ranges.UnitRange]: ...
    @overload
    def at(cls, range_: ranges.UnitRange | range, /) -> IndexRange[ranges.UnitRange]: ...
    def at(cls, *args: Any) -> Any:
        """
        Select a point or a range on this dimension, in absolute coordinates.

        One integer is always a point; two bounds or a range are a range. Bounds are
        absolute coordinates (a negative number is not counted from the end), and a `None`
        bound is open: indexing a field with it extends to the field's own bound.

        Args:
            *args: Either one integer (a point), two bounds `start, stop` (each an integer
                or `None`), or one `UnitRange` or `range` with step 1.

        Returns:
            The point `cls(value)`, or an `IndexRange` on `cls`.

        Raises:
            TypeError: If the arguments are none of the forms above.
            ValueError: If a `range` has a step other than 1.

        Examples:
            >>> class I(CartesianIndex): ...
            >>> I.at(3)
            I=3
            >>> print(I.at(0, 10))
            I=(0:10)
            >>> I.at(5, None).value
            UnitRange(5, Infinity.POSITIVE)
            >>> I.at(range(2, 4)) == I.at(ranges.UnitRange(2, 4)) == I.at(2, 4)
            True
        """
        dim = cast(Dimension, cls)
        match args:
            case (value,) if is_int_index(value):
                return dim(int(value))
            case (ranges.UnitRange() | range() as rng,):
                return IndexRange(dim, ranges.unit_range(rng))
            case (start, stop) if all(b is None or is_int_index(b) for b in args):
                return IndexRange(
                    dim,
                    ranges.UnitRange(
                        ranges.Infinity.NEGATIVE if start is None else start,
                        ranges.Infinity.POSITIVE if stop is None else stop,
                    ),
                )
        raise TypeError(
            f"'{cls.__qualname__}.at()' takes a point ('at(3)'), two bounds ('at(0, 10)',"
            f" 'None' for an open bound) or a range ('at(range(0, 10))'), got {args!r}."
        )

    # NOTE: the self-type restricts index arithmetic to Cartesian axes. mypy applies it at the call
    # sites, but rejects the definition, hence the suppression.
    def __add__(  # type: ignore[misc]
        cls: type[CartesianIndex] | type[StaggeredIndex],
        offset: int | float,
    ) -> connectivities.Connectivity:
        if not isinstance(cls, CartesianDimensionDefinition) or is_declaration_base(cls):
            raise TypeError(
                f"'{cls.__qualname__}' is not a Cartesian axis: only a dimension declared as"
                " 'CartesianIndex' (or its nested 'Staggered') has index arithmetic."
            )
        return connectivities.connectivity_for_cartesian_shift(cls, offset)

    def __sub__(  # type: ignore[misc]
        cls: type[CartesianIndex] | type[StaggeredIndex],
        offset: int | float,
    ) -> connectivities.Connectivity:
        return cls + (-offset)

    def __gt__(cls: Dimension, value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(value + 1, ranges.Infinity.POSITIVE),)
        )

    def __ge__(cls: Dimension, value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(value, ranges.Infinity.POSITIVE),)
        )

    def __lt__(cls: Dimension, value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(ranges.Infinity.NEGATIVE, value),)
        )

    def __le__(cls: Dimension, value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(ranges.Infinity.NEGATIVE, value + 1),)
        )

    @overload  # type: ignore[override]  # incompatible with `DimensionDefinition.__eq__`.
    def __eq__(cls, value: DimensionDefinition) -> bool: ...
    @overload
    def __eq__(cls, value: core_defs.IntegralScalar) -> domains.Domain: ...
    def __eq__(  # type: ignore[misc]
        cls: Dimension, value: DimensionDefinition | core_defs.IntegralScalar
    ) -> bool | domains.Domain:
        if isinstance(value, DimensionDefinition):
            # a class or a plain definition: by fields
            return cls is value or cls._identity_key() == value._identity_key()
        if isinstance(value, core_defs.INTEGRAL_TYPES):
            return domains.Domain(dims=(cls,), ranges=(ranges.UnitRange(value, value + 1),))
        return NotImplemented

    @overload  # type: ignore[override]  # incompatible with `DimensionDefinition.__ne__`.
    def __ne__(cls, value: DimensionDefinition) -> bool: ...
    @overload
    def __ne__(cls, value: core_defs.IntegralScalar) -> domains.Domain: ...
    def __ne__(  # type: ignore[misc]
        cls: Dimension, value: DimensionDefinition | core_defs.IntegralScalar
    ) -> bool | domains.Domain:
        if isinstance(value, core_defs.INTEGRAL_TYPES):
            raise NotImplementedError(
                "'Dimension.__ne__' with an integer value produces two disjoint domains, "
                "which is not supported. Use 'concat_where(dim < value, ...) "
                "concat_where(dim > value, ...)' to express the condition, see ADR 22."
            )
        if isinstance(value, DimensionDefinition):
            return not (cls is value or cls._identity_key() == value._identity_key())
        return NotImplemented


class CartesianIndexType(CartesianDimensionDefinition, IndexType):
    """
    The metaclass of Cartesian axes (`CartesianIndex`) and their staggered partners.

    `qualname` is the axis's for both partners, `staggered` whether the class is the nested
    `Staggered`, as in a plain `CartesianDimensionDefinition`.
    """

    # restated: `CartesianDimensionDefinition` precedes `IndexType` in the MRO
    __init__ = type.__init__  # type: ignore[assignment]
    __repr__ = IndexType.__repr__
    __str__ = IndexType.__str__

    def _axis(cls) -> CartesianIndexType:
        # the enclosing axis of a nested `Staggered`, see `IndexType.__set_name__`
        if (axis := cls.__dict__.get(_AXIS_ATTR)) is None:
            raise TypeError(
                f"'{cls.__qualname__}' is not the nested 'Staggered' class of a 'CartesianIndex'."
            )
        return axis

    @property  # type: ignore[override] # a read-only field
    def qualname(cls) -> str:
        return cls._axis().__qualname__ if cls.staggered else cls.__qualname__

    @property  # type: ignore[override] # a read-only field
    def staggered(cls) -> bool:
        return issubclass(cls, StaggeredIndex) and not is_declaration_base(cls)

    def is_staggered(cls) -> bool:
        return cls.staggered

    def flip_staggered(cls) -> Any:
        """The nested `Staggered` class of an axis (`K.Staggered`), or the axis of it (`K`)."""
        if is_declaration_base(cls):
            raise TypeError(f"'{cls.__qualname__}' is a base class for declaring dimensions.")
        if cls.staggered:
            return cls._axis()
        if (staggered := cls.__dict__.get(_STAGGERED_NAME)) is None:
            raise TypeError(
                f"'{cls.__qualname__}' has no staggered partner: declare one as a nested class,"
                f" 'class {cls.__name__}(CartesianIndex):\n    class Staggered(StaggeredIndex):"
                " ...'."
            )
        return staggered

    def as_non_staggered(cls) -> Any:
        return cls._axis() if cls.staggered else cls


class Index(metaclass=IndexType):
    """
    The base of all dimensions. A concrete dimension is a *subclass*; an index along it an
    *instance*.

    As in `enum.Enum`, the class is the collection and the instances are its members. `tag`, its
    qualified Python name, is how a dimension is spelled in the IR.

    Examples:
        >>> class I(CartesianIndex): ...
        >>> class K(CartesianIndex, kind=DimensionKind.VERTICAL): ...
        >>> str(I), K.kind
        ('I[horizontal]', <DimensionKind.VERTICAL: 'vertical'>)

        `repr` spells the full tag, `module:qualname`, then the kind. In a doctest the module is
        the one the docstring belongs to:

        >>> I
        gt4py.next.common.dimensions:I[horizontal]

        >>> I(0)
        I=0
        >>> I(0).dim is I, I(0).value
        (True, 0)

        A dimension class is its definition: the qualified name, the kind and whether it is a
        Cartesian axis. Declaring it again, e.g. in a re-run notebook
        cell, gives a new class equal to the old one:

        >>> class I2(CartesianIndex): ...
        >>> I == I, I == I2
        (True, False)
        >>> old_I = I
        >>> class I(CartesianIndex): ...
        >>> old_I is I, old_I == I
        (False, True)
    """

    kind: ClassVar[DimensionKind] = DimensionKind.HORIZONTAL

    __slots__ = ("value",)

    #: Index position along the dimension. The dimension's *name* is `tag`, on the class.
    value: int

    def __init_subclass__(cls, /, kind: Optional[DimensionKind] = None, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "tag" in cls.__dict__:
            raise TypeError(
                f"'{cls.__qualname__}' sets 'tag' in its class body, which has no effect:"
                " a dimension's tag is its qualified Python name. Rename the class instead."
            )
        if "at" in cls.__dict__:
            raise TypeError(
                f"'{cls.__qualname__}' defines 'at', which would shadow 'Dimension.at', the"
                " selection of a point or a range on the dimension."
            )
        # TODO(egparedes): reconsider this rule. Neither compile workers nor pickling need
        # importable classes (a class pickles to its plain definition): only unique tags rely on it.
        if "<locals>" in cls.__qualname__:
            raise TypeError(
                f"'{cls.__qualname__}' must be declared at module level: a dimension's tag is"
                " its qualified name, which must name one declaration."
            )
        if cls.__module__ == "__mp_main__":
            # The name of a script's `__main__` in a `multiprocessing` spawn worker: the tag and
            # fingerprint must be the same as in the parent process.
            type.__setattr__(cls, "__module__", "__main__")
        if is_declaration_base(cls):
            return
        if len(cls.__bases__) != 1 or cls.__bases__[0] not in (
            Index,
            CartesianIndex,
            StaggeredIndex,
        ):
            # A dimension is what its definition holds: other bases would add to it.
            raise TypeError(
                f"'{cls.__qualname__}' must subclass exactly one of 'Index', 'CartesianIndex'"
                " and 'StaggeredIndex': a dimension cannot derive from another dimension or"
                " from other classes."
            )
        if cls.__bases__[0] is StaggeredIndex:
            # the kind is the axis's, set by `CartesianIndex.__init_subclass__`
            if kind is not None or "kind" in cls.__dict__:
                raise TypeError(
                    f"'{cls.__qualname__}' cannot declare a kind: a staggered dimension has"
                    " the kind of its axis."
                )
            outer, _, name = cls.__qualname__.rpartition(".")
            if name != _STAGGERED_NAME or not outer:
                raise TypeError(
                    f"'{cls.__qualname__}' must be declared as the nested 'Staggered' class of a"
                    " 'CartesianIndex': 'class K(CartesianIndex):\\n    class"
                    " Staggered(StaggeredIndex): ...'."
                )
            return
        if cls.__name__ == _STAGGERED_NAME:
            # a tag `...Staggered` names the partner of an axis, see `DimensionDefinition.from_tag`
            raise TypeError(
                f"'{cls.__qualname__}': the name 'Staggered' is reserved for the nested staggered"
                " partner of a 'CartesianIndex'."
            )
        type.__setattr__(cls, "kind", DimensionKind(cls.kind if kind is None else kind))
        if cls.kind is DimensionKind.LOCAL and isinstance(cls, CartesianDimensionDefinition):
            raise TypeError(
                f"'{cls.__qualname__}' is a Cartesian axis and cannot have kind 'local'."
            )
        if _STAGGERED_NAME in cls.__dict__:
            # linked by `IndexType.__set_name__`, which runs first, unless it is no nested class
            staggered = cls.__dict__[_STAGGERED_NAME]
            if getattr(staggered, "__dict__", {}).get(_AXIS_ATTR) is not cls:
                raise TypeError(
                    f"'{cls.__qualname__}.Staggered' must be a class declared in its body,"
                    " subclassing 'StaggeredIndex' only."
                )
            # the kind is known only now (it may be a class keyword)
            type.__setattr__(staggered, "kind", cls.kind)

    def __init__(self, value: int) -> None:
        self.value = value

    def __repr__(self) -> str:
        return f"{type(self).__qualname__}={self.value}"

    __str__ = __repr__

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Index):
            return type(self) is type(other) and self.value == other.value
        return NotImplemented

    def __hash__(self) -> int:
        return hash((type(self), self.value))

    @property
    def dim(self) -> Dimension:
        """The dimension this index runs along, i.e. its own class."""
        return type(self)


#: A concrete dimension.
#:
#: NOTE: a `type` statement, not a plain `TypeAlias`, so that `Dimension("I")` raises: calling a
#: plain alias of `type[X]` would return `type("I")`, i.e. `str`. Code that inspects annotations
#: must resolve the alias first, see `xtyping.resolve_annotation`.
type Dimension = type[Index]


class CartesianIndex(Index, metaclass=CartesianIndexType):
    """
    A declared dimension on a Cartesian axis: integer index arithmetic, and optionally a staggered
    partner, declared as a nested class.

    Mesh locations (vertices, edges, cells) and index spaces without geometry subclass
    `Index` directly. Only a `CartesianIndex` can be staggered.

    Examples:
        >>> class K(CartesianIndex):
        ...     kind = DimensionKind.VERTICAL
        ...
        ...     class Staggered(StaggeredIndex): ...
        >>> K.Staggered.flip_staggered() is K, K.Staggered.kind
        (True, <DimensionKind.VERTICAL: 'vertical'>)
        >>> (K + 1).codomain is K, (K + 0.5).codomain is K.Staggered
        (True, True)

        A mesh location is not an axis:

        >>> class Cell(Index): ...
        >>> Cell + 1  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        TypeError: 'Cell' is not a Cartesian axis: ...
    """

    __slots__ = ()


class StaggeredIndex(Index, metaclass=CartesianIndexType):
    """
    The base of the nested `Staggered` class of a `CartesianIndex`: the dimension sitting at the
    half-integer positions of the enclosing axis (ADR 0026).

    Not a `CartesianIndex`: a staggered dimension cannot be staggered again.
    """

    __slots__ = ()


def codegen_name(tag: Tag) -> str:
    """
    Mangle a dimension or offset tag into a valid generated identifier.

    Dots, colons and brackets are escaped, and so is the underscore: every `_` in the result
    starts a two-character escape, which keeps the mapping injective.

    Args:
        tag: A dimension or offset tag, i.e. a qualified Python name.

    Returns:
        A valid identifier, unique for each distinct `tag`.

    Examples:
        >>> codegen_name("mod:V2E.Local")
        'mod_cV2E_dLocal'
        >>> codegen_name("a_b.c")
        'a_ub_dc'
    """
    # `_` first, so the underscores introduced by the other escapes are not re-escaped
    return (
        tag.replace("_", "_u")
        .replace(".", "_d")
        .replace(":", "_c")
        .replace("[", "_l")
        .replace("]", "_r")
    )


_CODEGEN_NAME_ESCAPES: Final = {"u": "_", "d": ".", "c": ":", "l": "[", "r": "]"}


def tag_from_codegen_name(name: str) -> Tag:
    """
    Recover the tag mangled by `codegen_name`.

    Examples:
        >>> tag_from_codegen_name("mod_cV2E_dLocal")
        'mod:V2E.Local'
        >>> tag_from_codegen_name(codegen_name("a_b.c"))
        'a_b.c'
    """
    try:
        return re.sub("_(.?)", lambda match: _CODEGEN_NAME_ESCAPES[match[1]], name)
    except KeyError:
        raise ValueError(f"'{name}' is not a mangled dimension or offset tag.") from None


#: The range of an `IndexRange`: any `UnitRange` (a `Domain` narrows it to an `_Rng`).
_RangeT_co = TypeVar("_RangeT_co", bound="ranges.UnitRange", covariant=True)


_SelectionValueT_co = TypeVar("_SelectionValueT_co", covariant=True)


class IndexSelection(Protocol[_SelectionValueT_co]):
    """
    A point or a range on one dimension, in absolute coordinates.

    `dim` is the dimension and `value` the selection on it: an `int` for a point (a
    `Index` instance, e.g. `IDim(3)`) or a `UnitRange` for a range (a
    `IndexRange`, e.g. `IDim.at(0, 10)`).

    This unifies *access*, not semantics: indexing a field with a point removes the
    dimension, while indexing it with a range keeps it.
    """

    @property
    def dim(self) -> Dimension: ...

    @property
    def value(self) -> _SelectionValueT_co: ...


class IndexRange(NamedTuple, Generic[_RangeT_co]):
    """
    A range on one dimension, in absolute coordinates.

    The range counterpart of an `Index` instance, which is a point on its dimension:
    both are an `IndexSelection`. `Dimension.at(start, stop)` builds one.
    """

    dim: Dimension
    value: _RangeT_co

    def __str__(self) -> str:
        # the same short form as a point (`I=3`)
        return f"{self.dim.__qualname__}={self.value}"


def plain_definition(dim: DimensionDefinition) -> DimensionDefinition:
    """Return the plain definition equal to `dim` (a class or already plain)."""
    if is_declaration_base(dim):
        raise TypeError(f"'{dim.qualname}' is a base class for declaring dimensions.")
    plain_type = (
        CartesianDimensionDefinition
        if isinstance(dim, CartesianDimensionDefinition)
        else DimensionDefinition
    )
    return plain_type(*dim._fields())


class PlainDefinitionPickler(pickle.Pickler):
    """
    A pickler that writes each dimension class as its plain definition, which compares equal to it.

    Dimension classes otherwise pickle by reference, like other classes. This pickler is for
    boundaries where the loading side must not import the modules declaring the dimensions (e.g.
    a compile worker, where a dimension declared in `__main__` or a notebook does not exist) or
    where a class and its plain value must give the same bytes (`content_hash`). The base classes
    declared in this module are still pickled by reference.
    """

    def reducer_override(self, obj: Any) -> Any:
        # a plain definition too, so that it gives the same bytes as an equal class
        if isinstance(obj, DimensionDefinition) and not is_declaration_base(obj):
            plain = plain_definition(obj)
            return (type(plain), plain._fields())
        return NotImplemented


_AnyDimT = TypeVar("_AnyDimT", bound="DimensionDefinition")


@overload
def cartesian_shift(dim: Dimension, offset: int | float) -> tuple[int, Dimension]: ...
@overload
def cartesian_shift(
    dim: DimensionDefinition, offset: int | float
) -> tuple[int, DimensionDefinition]: ...
def cartesian_shift(
    dim: DimensionDefinition, offset: int | float
) -> tuple[int, DimensionDefinition]:
    """
    Return the integral index offset and the codomain of shifting `dim` by `offset`.

    An integer `offset` shifts within `dim` (the codomain stays `dim`). A half-integer `offset`
    (fractional part `0.5`) shifts to the staggered counterpart of `dim` (the codomain becomes
    `dim.flip_staggered()`). Works on a class or a definition alike (answered in kind).

    The half-integer case encodes the convention that a staggered index sits half a cell *below*
    its base index (see ADR 0026): `IHalf(0)` is the edge below `I(0)`. Because of this asymmetry,
    shifting out of a non-staggered dimension needs a `+1` index correction that shifting out of a
    staggered dimension does not, e.g. `I + 0.5` maps `I(i)` to `IHalf(i+1)` (position `i+½`) while
    `IHalf + 0.5` maps `IHalf(i)` to `I(i)`.

    Examples:
        >>> class I(CartesianIndex):
        ...     class Staggered(StaggeredIndex): ...
        >>> cartesian_shift(I, 2) == (2, I)
        True
        >>> cartesian_shift(I, 0.5) == (1, I.Staggered)
        True
        >>> cartesian_shift(I.Staggered, 0.5) == (0, I)
        True
    """
    integral_offset, staggered_offset = divmod(offset, 1)
    if staggered_offset == 0.5:
        if not dim.is_staggered():
            integral_offset += 1
        return int(integral_offset), dim.flip_staggered()
    else:
        assert staggered_offset == 0
        return int(integral_offset), dim


def _dimension_order_key(dim: DimensionDefinition) -> tuple[int, str, str]:
    # NOTE: `qualname` first, not `tag`: moving a declaration to another module must not reorder a
    # field's dimensions. `tag` only breaks ties between same-named dimensions.
    axis = _axis_of(dim)
    return (_DIM_KIND_ORDER[axis.kind], axis.qualname, axis.tag)


def order_dimensions(dims: Iterable[_AnyDimT]) -> list[_AnyDimT]:
    """Find the canonical ordering of the dimensions in `dims` (classes or definitions)."""
    if sum(1 for dim in dims if dim.kind == DimensionKind.LOCAL) > 1:
        raise ValueError("There are more than one dimension with DimensionKind 'LOCAL'.")
    return sorted(dims, key=_dimension_order_key)


def check_dims(dims: Sequence[DimensionDefinition]) -> None:
    _check_dims(tuple(dims))


@functools.cache
def _check_dims(dims: tuple[DimensionDefinition, ...]) -> None:
    # A dimension and its staggered counterpart (i.e. sharing the same axis)
    # denote different grid locations and must not appear together in the same field/domain: mixing
    # them is ambiguous (it makes `order_dimensions` non-total and produces duplicate backend tags).
    seen: dict[DimensionDefinition, DimensionDefinition] = {}
    for dim in dims:
        axis = _axis_of(dim)
        if axis in seen:
            raise ValueError(
                f"Dimensions '{seen[axis]}' and '{dim}' cannot be combined: a dimension and its "
                f"staggered counterpart must not appear together in the same field or domain."
            )
        seen[axis] = dim
    if list(dims) != order_dimensions(dims):
        raise ValueError(
            f"Dimensions '{', '.join(map(str, dims))}' are not ordered correctly, expected '{', '.join(map(str, order_dimensions(dims)))}'."
        )


def promote_dims(*dims_list: Sequence[_AnyDimT]) -> list[_AnyDimT]:
    """
    Find an ordering of multiple lists of dimensions.

    The resulting list contains all unique dimensions from the input lists,
    sorted first by dims_kind_order, i.e., `Dimension.kind` (`HORIZONTAL` < `LOCAL` < `VERTICAL`) and then
    lexicographically by their unqualified name.

    Examples:
        >>> from gt4py.next.common import Dimension
        >>> class I(CartesianIndex, kind=DimensionKind.HORIZONTAL): ...
        >>> class J(CartesianIndex, kind=DimensionKind.HORIZONTAL): ...
        >>> class K(CartesianIndex, kind=DimensionKind.VERTICAL): ...
        >>> class E2V(Index, kind=DimensionKind.LOCAL): ...
        >>> class E2C(Index, kind=DimensionKind.LOCAL): ...
        >>> promote_dims([J, K], [I, K]) == [I, J, K]
        True
        >>> promote_dims([K, J], [I, K])
        Traceback (most recent call last):
        ...
        ValueError: Dimensions 'K[vertical], J[horizontal]' are not ordered correctly, expected 'J[horizontal], K[vertical]'.
        >>> promote_dims([I, K], [J, E2V]) == [I, J, E2V, K]
        True
        >>> promote_dims([I, E2C], [E2V, K])
        Traceback (most recent call last):
        ...
        ValueError: There are more than one dimension with DimensionKind 'LOCAL'.
    """
    return list(_promote_dims(tuple(tuple(dims) for dims in dims_list)))


@functools.cache
def _promote_dims(dims_list: tuple[tuple[_AnyDimT, ...], ...]) -> tuple[_AnyDimT, ...]:
    for dims in dims_list:
        check_dims(dims)
    unique_dims = {dim for dims in dims_list for dim in dims}

    promoted_dims = order_dimensions(unique_dims)
    check_dims(promoted_dims)
    return tuple(promoted_dims)


IntIndex: TypeAlias = int | core_defs.IntegralScalar


FiniteIndexRange: TypeAlias = IndexRange[ranges.FiniteUnitRange]


RelativeIndexElement: TypeAlias = IntIndex | slice | types.EllipsisType


#: Slice syntax for a range on a dimension, `field[I(5):I(10)]`; a missing bound is open, and
#: the only step is 1. Evaluated lazily, because `slice` is not subscriptable at runtime.
type IndexSlice[D: Index] = (
    slice[D, D, Literal[1] | None]
    | slice[D, None, Literal[1] | None]
    | slice[None, D, Literal[1] | None]
)


AbsoluteIndexElement: TypeAlias = IndexSelection | IndexSlice


AnyIndexElement: TypeAlias = RelativeIndexElement | AbsoluteIndexElement


AbsoluteIndexSequence: TypeAlias = Sequence[IndexRange | Index | IndexSlice]


#: An absolute index after `embedded.common.canonicalize_any_index_sequence`: no slices.
CanonicalAbsoluteIndexSequence: TypeAlias = Sequence[IndexRange | Index]


RelativeIndexSequence: TypeAlias = tuple[
    slice | IntIndex | types.EllipsisType, ...
]  # is a tuple but called Sequence for symmetry


AnyIndexSequence: TypeAlias = RelativeIndexSequence | AbsoluteIndexSequence


AnyIndexSpec: TypeAlias = AnyIndexElement | AnyIndexSequence


def is_int_index(p: Any) -> TypeGuard[IntIndex]:
    # should be replaced by isinstance(p, IntIndex), but mypy complains with
    # `Argument 2 to "isinstance" has incompatible type "<typing special form>"; expected "_ClassInfo"  [arg-type]`
    return isinstance(p, (int, core_defs.INTEGRAL_TYPES))


def is_finite_index_range(v: IndexRange) -> TypeGuard[FiniteIndexRange]:
    return ranges.UnitRange.is_finite(v.value)


def is_index_slice(obj: object) -> TypeIs[IndexSlice[Index]]:
    """
    Check whether `obj` is an `IndexSlice`.

    That is a slice whose bounds are indices (or `None` for an open bound, but not
    both) and whose step is `None` or 1.
    """
    if not isinstance(obj, slice) or obj.step not in (None, 1):
        return False
    bounds = (obj.start, obj.stop)
    return any(isinstance(b, Index) for b in bounds) and all(
        b is None or isinstance(b, Index) for b in bounds
    )


def is_any_index_element(v: AnyIndexSpec) -> TypeGuard[AnyIndexElement]:
    return is_int_index(v) or isinstance(v, (IndexRange, Index, slice)) or v is Ellipsis


def is_absolute_index_sequence(v: AnyIndexSequence) -> TypeGuard[CanonicalAbsoluteIndexSequence]:
    return isinstance(v, Sequence) and all(isinstance(e, (IndexRange, Index)) for e in v)


def is_relative_index_sequence(v: AnyIndexSequence) -> TypeGuard[RelativeIndexSequence]:
    return isinstance(v, tuple) and all(
        isinstance(e, slice) or is_int_index(e) or e is Ellipsis for e in v
    )


def as_any_index_sequence(index: AnyIndexSpec) -> AnyIndexSequence:
    # `cast` because mypy/typing doesn't special case 1-element tuples, i.e. `tuple[A|B] != tuple[A]|tuple[B]`
    return cast(AnyIndexSequence, (index,) if is_any_index_element(index) else index)


def index_range(v: tuple[Dimension, ranges.RangeLike]) -> IndexRange:
    if isinstance(v, IndexRange):
        return v
    return IndexRange(v[0], ranges.unit_range(v[1]))
