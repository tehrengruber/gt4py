# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Compilation tasks over dimensions that a worker cannot import.

The `ProcessRunner` compiles in a spawn worker, which cannot import classes declared in an
interactive `__main__` (a notebook). Dimension classes pickle by reference everywhere, except at
this boundary: the runner pickles the task with `common.PlainDefinitionPickler`, which writes each
class (in the IR, the argument types and the offset provider's connectivities alike) as its plain
`DimensionDefinition`. That compares equal to the class, so the artifact the worker returns works
in the parent.
"""

import pickletools
import os
import pickle
import subprocess
import sys
import types
import warnings

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py.next import common
from gt4py.next.otf import arguments, compilation_tasks, runners


def _notebook_dim(
    name: str, base: type, *, staggered: bool = False, **kwargs
) -> gtx.DimensionDefinition:
    # As if declared in a notebook cell: module `__main__`, which a spawn worker cannot import.
    namespace = {"__module__": "__main__", "__qualname__": name, "__slots__": ()}
    if staggered:
        namespace["Staggered"] = common.DimensionMeta(
            "Staggered",
            (gtx.StaggeredDimension,),
            {"__module__": "__main__", "__qualname__": f"{name}.Staggered", "__slots__": ()},
        )
    return common.DimensionMeta(name, (base,), namespace, **kwargs)


NbIDim = _notebook_dim("NbIDim", gtx.CartesianDimension)
NbKDim = _notebook_dim(
    "NbKDim", gtx.CartesianDimension, staggered=True, kind=gtx.DimensionKind.VERTICAL
)
NbVertex = _notebook_dim("NbVertex", gtx.Dimension)
NbEdge = _notebook_dim("NbEdge", gtx.Dimension)
NbV2EDim = _notebook_dim("NbV2EDim", gtx.Dimension, kind=gtx.DimensionKind.LOCAL)
NbKHalfDim = NbKDim.Staggered

NbV2E = gtx.FieldOffset("NbV2E", source=NbEdge, target=(NbVertex, NbV2EDim))


@gtx.field_operator
def _cartesian_shift(
    a: gtx.Field[gtx.Dims[NbIDim, NbKDim], gtx.float64],
) -> gtx.Field[gtx.Dims[NbIDim, NbKDim], gtx.float64]:
    return a(NbIDim + 1) + a(NbKHalfDim + 0.5)(NbKDim - 0.5)


@gtx.program
def cartesian_program(
    a: gtx.Field[gtx.Dims[NbIDim, NbKDim], gtx.float64],
    out: gtx.Field[gtx.Dims[NbIDim, NbKDim], gtx.float64],
):
    _cartesian_shift(a, out=out, domain={NbIDim: (0, 4), NbKDim: (0, 3)})


@gtx.field_operator
def _neighbor_shift(
    e: gtx.Field[gtx.Dims[NbEdge], gtx.float64],
) -> gtx.Field[gtx.Dims[NbVertex], gtx.float64]:
    return e(NbV2E[0])


@gtx.program
def unstructured_program(
    e: gtx.Field[gtx.Dims[NbEdge], gtx.float64],
    out: gtx.Field[gtx.Dims[NbVertex], gtx.float64],
):
    _neighbor_shift(e, out=out)


@pytest.fixture
def interactive_main(monkeypatch):
    main = types.ModuleType("__main__")  # no `__file__`: a notebook / REPL `__main__`
    for dim in (NbIDim, NbKDim, NbVertex, NbEdge, NbV2EDim):
        setattr(main, dim.__qualname__, dim)
    monkeypatch.setitem(sys.modules, "__main__", main)
    return main


def _main_dimensions_referenced(blob: bytes) -> list[str]:
    """The names a pickle loads from `__main__`."""
    found = []
    strings: list[str] = []
    for opcode, arg, _ in pickletools.genops(blob):
        if isinstance(arg, str):
            strings.append(arg)
        if opcode.name == "STACK_GLOBAL" and strings[-2:-1] == ["__main__"]:
            found.append(strings[-1])
        elif opcode.name == "GLOBAL" and arg.startswith("__main__ "):
            found.append(arg.partition(" ")[2])
    return found


def _shipped(program, *args, offset_provider):
    task = compilation_tasks.make_compilation_task(
        gtx.gtfn_cpu,
        program.definition_stage,
        arguments.CompileTimeArgs.from_concrete(*args, offset_provider=offset_provider),
    )
    return task.executor, task.compilable


def _load_without_main(blob: bytes):
    # unpickled where `__main__` does not have the classes, as in a spawn worker
    sys.modules["__main__"], saved = types.ModuleType("__main__"), sys.modules["__main__"]
    try:
        return pickle.loads(blob)
    finally:
        sys.modules["__main__"] = saved


def test_cartesian_task_references_no_dimension_class(interactive_main):
    a = gtx.zeros({NbIDim: 4, NbKDim: 3})
    shipped = _shipped(cartesian_program, a, a, offset_provider={})

    # by default, the classes in the task pickle by reference
    assert "NbIDim" in _main_dimensions_referenced(pickle.dumps(shipped))
    blob = runners._dumps_for_worker(shipped)
    assert _main_dimensions_referenced(blob) == []
    _load_without_main(blob)


def _unstructured_args():
    e = gtx.zeros({NbEdge: 3})
    v = gtx.zeros({NbVertex: 2})
    v2e = gtx.as_connectivity(
        domain={NbVertex: 2, NbV2EDim: 1}, codomain=NbEdge, data=np.array([[0], [2]], np.int32)
    )
    return (e, v), {"NbV2E": v2e}


def test_unstructured_task_ships_connectivity_dimensions_as_definitions(interactive_main):
    """
    The runtime offset provider is still shipped (`CompileTimeArgs.offset_provider`, needed by
    the worker-side ITIR passes for domain sizes and `prune_empty_concat_where`), and a
    connectivity's `domain` and `codomain` are dimension classes: they go as plain definitions.
    """
    args, offset_provider = _unstructured_args()
    blob = runners._dumps_for_worker(
        _shipped(unstructured_program, *args, offset_provider=offset_provider)
    )
    assert _main_dimensions_referenced(blob) == []

    _, shipped_compilable = _load_without_main(blob)
    connectivity = shipped_compilable.args.offset_provider["NbV2E"]
    assert connectivity.domain.dims == (NbVertex, NbV2EDim)  # equal by fields
    assert type(connectivity.codomain) is common.DimensionDefinition
    assert connectivity.codomain == NbEdge


def test_cartesian_task_compiles_in_a_spawn_worker(interactive_main, tmp_path):
    """The real thing: a spawn worker, which cannot import `__main__`, unpickles and compiles."""
    a = gtx.zeros({NbIDim: 4, NbKDim: 3})
    task = compilation_tasks.make_compilation_task(
        gtx.gtfn_cpu,
        cartesian_program.definition_stage,
        arguments.CompileTimeArgs.from_concrete(a, a, offset_provider={}),
    )
    runner = runners.ProcessRunner(max_workers=1, shared_session_cache_dir=str(tmp_path))
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*in the calling thread.*")
            future = runner.submit(task)  # no fallback to the calling thread
        artifact = future.result(timeout=600)
    finally:
        runner.shutdown(wait=True)
    assert artifact is not None
    assert callable(gtx.gtfn_cpu.load_artifact(artifact))


def test_unstructured_task_compiles_in_a_spawn_worker(interactive_main, tmp_path):
    """A connectivity over notebook dimensions no longer keeps the task in the calling thread."""
    args, offset_provider = _unstructured_args()
    task = compilation_tasks.make_compilation_task(
        gtx.gtfn_cpu,
        unstructured_program.definition_stage,
        arguments.CompileTimeArgs.from_concrete(*args, offset_provider=offset_provider),
    )
    runner = runners.ProcessRunner(max_workers=1, shared_session_cache_dir=str(tmp_path))
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*in the calling thread.*")
            future = runner.submit(task)  # no fallback to the calling thread
        artifact = future.result(timeout=600)
    finally:
        runner.shutdown(wait=True)
    assert callable(gtx.gtfn_cpu.load_artifact(artifact))


_GUARDED_SCRIPT = """
import concurrent.futures
import multiprocessing
import warnings

import numpy as np

import gt4py.next as gtx
from gt4py.next import common, fingerprinting


class Vertex(gtx.Dimension): ...
class Edge(gtx.Dimension): ...
class E2VDim(gtx.Dimension, kind=gtx.DimensionKind.LOCAL): ...
class KDim(gtx.CartesianDimension, kind=gtx.DimensionKind.VERTICAL):
    class Staggered(gtx.StaggeredDimension): ...


E2V = gtx.FieldOffset(E2VDim.tag, source=Vertex, target=(Edge, E2VDim))


@gtx.field_operator(backend=gtx.gtfn_cpu)
def first_vertex(v: gtx.Field[gtx.Dims[Vertex], gtx.float64]) -> gtx.Field[gtx.Dims[Edge], gtx.float64]:
    return v(E2V[0])


def describe():
    dims = (Vertex, E2VDim, KDim.Staggered)
    return [(common.plain_definition(d), fingerprinting.strict_fingerprinter(d)) for d in dims]


if __name__ == "__main__":
    warnings.filterwarnings("error", message=".*in the calling thread.*")
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=context) as pool:
        assert pool.submit(describe).result() == describe()
        assert pool.submit(common.plain_definition, Vertex).result() == Vertex

    e2v = gtx.as_connectivity([Edge, E2VDim], Vertex, np.array([[1, 0], [2, 1]], np.int32))
    out = gtx.zeros({Edge: 2})
    first_vertex(gtx.as_field([Vertex], np.arange(3.0)), out=out, offset_provider={E2VDim.tag: e2v})
    assert out.asnumpy().tolist() == [1.0, 2.0]
"""


def test_dimensions_declared_in_a_script_compile_in_a_spawn_worker(tmp_path):
    """
    A spawn worker re-imports a script's `__main__` as `__mp_main__`: its dimensions are the same.

    The pool pickles by reference here (not through the runner): `__mp_main__` has the classes.
    """
    script = tmp_path / "script.py"
    script.write_text(_GUARDED_SCRIPT)
    result = subprocess.run(
        [sys.executable, str(script)],
        env=os.environ
        | {"GT4PY_BUILD_JOBS_MODE": "process", "GT4PY_BUILD_CACHE_DIR": str(tmp_path / "cache")},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
