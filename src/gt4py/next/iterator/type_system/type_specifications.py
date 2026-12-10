# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Literal

from gt4py.eve import datamodels as eve_datamodels
from gt4py.next import common
from gt4py.next.type_system import type_specifications as ts


class NamedRangeType(ts.TypeSpec):
    dim: common.DimensionDefinition


class OffsetLiteralType(ts.TypeSpec):
    value: ts.ScalarType | str


class CartesianOffsetType(ts.TypeSpec):
    domain: common.DimensionDefinition
    codomain: common.DimensionDefinition


class IteratorType(ts.DataType, ts.CallableType):
    position_dims: list[common.DimensionDefinition] | Literal["unknown"] = eve_datamodels.field(
        converter=lambda dims: dims if dims == "unknown" else list(dims)
    )
    defined_dims: list[common.DimensionDefinition] = eve_datamodels.field(converter=list)
    element_type: ts.DataType


class ProgramType(ts.TypeSpec):
    params: dict[str, ts.DataType]
