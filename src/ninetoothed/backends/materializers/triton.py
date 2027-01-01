"""Triton artifact materialization."""

import ctypes
import functools
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from dataclasses import dataclass, replace
from pathlib import Path

from ninetoothed.backends.core import BuiltArtifact, Target
from ninetoothed.backends.emitters.expressions import replace_symbols
from ninetoothed.backends.materializers.base import Materializer
from ninetoothed.backends.toolchain import find_nvcc
from ninetoothed.compiler.cache import (
    TRITON_CACHE_DIR,
    artifact_directory,
    atomic_write_bytes,
    cache_lock,
    compilation_cache_key,
    read_manifest,
    write_manifest,
    write_source,
)
from ninetoothed.compiler.layout_runtime import (
    build_layout_transfer_validator,
    memory_spans_overlap,
    tensor_memory_span,
)
from ninetoothed.dtype import normalize_dtype
from ninetoothed.targets import runtime_device_types

from .gpu_driver import MACA, MUSA, triton_backend

_TRITON_AOT_LAUNCHER_SCHEMA = 2
_TRITON_MODULE_PATTERN = re.compile(
    r"^CUmodule ([A-Za-z_][A-Za-z0-9_]*)_mod = NULL;$", re.MULTILINE
)
_TRITON_FUNCTION_PATTERN = re.compile(
    r"^CUfunction ([A-Za-z_][A-Za-z0-9_]*)_func = NULL;$", re.MULTILINE
)
_TRITON_LOADER_PATTERN = re.compile(
    r"^void load_([A-Za-z_][A-Za-z0-9_]*)\(\) \{$", re.MULTILINE
)


class TritonMaterializer(Materializer):
    target = Target.TRITON

    def jit_materialize(self, compilation, *, output_dir=None):
        del output_dir

        return _materialize(compilation)

    def aot_build(self, compilation, *, output_dir: str | Path):
        return _aot_materialize(compilation, output_dir=output_dir)

    def load_built_artifact(self, built: BuiltArtifact):
        if built.binary_path is None and built.abi.get("named_layout") is not None:
            from ninetoothed.compiler.runtime import (
                _launch_abi_from_dict,
                _runtime_specs,
                _runtime_wrapper,
                _verified_runtime_launch,
                import_python_module,
            )

            source = write_source(
                built.source.kernel_name,
                built.source.primary_source,
                "triton.py",
                cache_key=built.cache_key,
            )
            module = import_python_module(source)

            return _verified_runtime_launch(
                _runtime_wrapper(
                    getattr(module, built.source.entrypoint),
                    _launch_abi_from_dict(built.abi),
                    specs=_runtime_specs(built.source),
                )
            )

        if built.binary_path is None:
            raise ValueError("Triton built artifact does not contain an AOT binary.")

        from ninetoothed.compiler.runtime import (
            _launch_abi_from_dict,
            _runtime_specs,
        )

        _, function, enter, leave = _load_aot_exports(
            built.binary_path,
            built.source.kernel_name,
        )
        specs = _runtime_specs(built.source)

        abi = _launch_abi_from_dict(built.abi)

        return _aot_wrapper(
            function,
            enter,
            leave,
            abi,
            specs,
            validate_bindings=build_layout_transfer_validator(
                built.source.metadata,
                abi,
            ),
        )


def _ensure_c_compiler() -> None:
    if os.environ.get("CC"):
        return

    candidates = (
        shutil.which("cc"),
        shutil.which("gcc"),
        "/usr/bin/cc",
        "/usr/bin/gcc",
    )

    for candidate in candidates:
        if candidate is not None and Path(candidate).is_file():
            os.environ["CC"] = candidate

            return


def _materialize(compilation):
    from ninetoothed.compiler.runtime import (
        Handle,
        _runtime_wrapper,
        _verified_runtime_launch,
        import_python_module,
    )

    _ensure_c_compiler()
    artifact = compilation.artifact
    cache_key = compilation_cache_key(compilation)
    source = write_source(
        artifact.kernel_name,
        artifact.primary_source,
        "triton.py",
        cache_key=cache_key,
    )
    TRITON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TRITON_CACHE_DIR", str(TRITON_CACHE_DIR))
    module = import_python_module(source)
    launch = getattr(module, artifact.entrypoint)
    kernel = getattr(module, f"{artifact.kernel_name}_kernel", None)
    candidates = tuple(compilation.launch_plan.tuning_candidates)
    validate_bindings = _runtime_binding_validator(compilation)
    candidate_launches = tuple(
        _candidate_launch(compilation, launch, kernel, candidate, validate_bindings)
        for candidate in candidates
    )
    tuner = None

    if len(candidate_launches) > 1:
        from ninetoothed.auto_tuner import AutoTuner

        class TritonAutoTuner(AutoTuner):
            @staticmethod
            def _make_arg_key(args, kwargs):
                return _triton_specialization_key(compilation, args, kwargs)

        tuner = TritonAutoTuner(
            candidate_launches,
            tuple((cache_key, candidate["id"]) for candidate in candidates),
            cache_namespace=f"jit_{cache_key}",
            validator=_runtime_validator(compilation, validate_bindings),
        )
        wrapped = tuner
    elif candidate_launches:
        wrapped = _verified_runtime_launch(candidate_launches[0])
    else:
        wrapped = _verified_runtime_launch(
            _runtime_wrapper(
                launch,
                compilation.launch_abi,
                specs=compilation.kernel.tensors,
                device_types=runtime_device_types(compilation),
                prepare_invocation=_triton_prepare_invocation(launch, kernel),
                validate_bindings=validate_bindings,
            )
        )

    handle = Handle(compilation, kernel, wrapped, source)
    handle._tuner = tuner
    handle._selected_tuning_candidate = candidates[0] if len(candidates) == 1 else None

    if tuner is not None:
        by_launch = dict(zip(candidate_launches, candidates))
        handle._launch = _tuned_runtime_launch(
            tuner,
            by_launch,
            handle,
            compilation,
            validate_bindings,
        )

    return handle


def _candidate_launch(compilation, launch, kernel, candidate, validate_bindings):
    from ninetoothed.compiler.runtime import _runtime_wrapper

    bindings = {binding.name: binding for binding in compilation.launch_abi.kernel_args}
    meta_values = {
        str(bindings[name].source): value
        for name, value in dict(candidate.get("meta_parameters", {})).items()
    }
    private_meta = {
        f"_ninetoothed_{name.lower()}": value
        for name, value in dict(candidate.get("private_meta_parameters", {})).items()
    }
    function = functools.partial(
        launch,
        **private_meta,
        _ninetoothed_num_warps=int(candidate["num_warps"]),
        _ninetoothed_num_stages=int(candidate["num_stages"]),
    )

    return _runtime_wrapper(
        function,
        compilation.launch_abi,
        specs=compilation.kernel.tensors,
        device_types=runtime_device_types(compilation),
        binding_overrides=meta_values,
        prepare_invocation=_triton_prepare_invocation(function, kernel),
        validate_bindings=validate_bindings,
    )


def _triton_prepare_invocation(function, kernel):
    from ninetoothed.compiler.runtime import _is_cacheable_runtime_literal

    if kernel is None:
        return None

    target = getattr(function, "func", function)

    if not isinstance(target, types.FunctionType):
        return None

    kernel_names = tuple(
        name
        for name in target.__code__.co_names
        if target.__globals__.get(name) is kernel
    )

    if len(kernel_names) != 1:
        return None

    kernel_name = kernel_names[0]
    partial_args = getattr(function, "args", ())
    partial_keywords = getattr(function, "keywords", None) or {}

    @dataclass(frozen=True)
    class ValueRef:
        index: int

        def resolve(self, values, _args, _kwargs):
            return values[self.index]

    @dataclass(frozen=True)
    class CallRef:
        kind: str
        key: object

        def resolve(self, _values, args, kwargs):
            return args[self.key] if self.kind == "positional" else kwargs[self.key]

    @dataclass(frozen=True)
    class Literal:
        value: object

        def resolve(self, _values, _args, _kwargs):
            return self.value

    @dataclass(frozen=True)
    class BoundCall:
        function: object
        args: tuple
        kwargs: tuple

        def invoke(self, values, args, kwargs):
            self.function(
                *(value.resolve(values, args, kwargs) for value in self.args),
                **{
                    name: value.resolve(values, args, kwargs)
                    for name, value in self.kwargs
                },
            )

    @dataclass(frozen=True)
    class InvocationPlan:
        call: object
        requires_values: bool

        def __call__(self, values, args, kwargs):
            if self.requires_values:
                self.call.invoke(values, args, kwargs)
            else:
                self.call(args, kwargs)

    def plan_value(value, values, static_values, call_sources):
        for index, candidate in enumerate(values):
            if value is candidate:
                if call_sources is not None and call_sources[index] is not None:
                    return CallRef(*call_sources[index])

                return (
                    Literal(static_values[index])
                    if static_values is not None
                    else ValueRef(index)
                )

        if hasattr(value, "data_ptr") or (
            hasattr(value, "shape") and hasattr(value, "dtype")
        ):
            return None

        if _is_cacheable_runtime_literal(value):
            return Literal(value)

        return None

    def build_direct_invocation(function, args, kwargs):
        namespace = {"_function": function}
        expressions = []

        def expression(value):
            if isinstance(value, CallRef):
                container = "_args" if value.kind == "positional" else "_kwargs"

                return f"{container}[{value.key!r}]"

            name = f"_value_{len(namespace)}"
            namespace[name] = value.value

            return name

        expressions.extend(expression(value) for value in args)
        expressions.extend(f"{name}={expression(value)}" for name, value in kwargs)
        source = (
            "def invoke(_args, _kwargs):\n    _function(" + ", ".join(expressions) + ")"
        )
        exec(compile(source, "<ninetoothed-triton-invocation>", "exec"), namespace)

        return namespace["invoke"]

    def prepare(values, static_values=None, call_sources=None):
        calls = []

        class KernelProxy:
            def __getitem__(self, grid):
                bound_kernel = kernel[grid]

                def capture(*args, **kwargs):
                    calls.append((bound_kernel, args, kwargs))

                return capture

        globals_copy = dict(target.__globals__)
        globals_copy[kernel_name] = KernelProxy()
        dry_launch = types.FunctionType(
            target.__code__,
            globals_copy,
            target.__name__,
            target.__defaults__,
            target.__closure__,
        )
        dry_launch.__kwdefaults__ = target.__kwdefaults__
        functools.partial(
            dry_launch,
            *partial_args,
            **partial_keywords,
        )(*values)

        if len(calls) != 1:
            return None

        bound_kernel, args, kwargs = calls[0]
        planned_args = tuple(
            plan_value(value, values, static_values, call_sources) for value in args
        )
        planned_kwargs = tuple(
            (
                name,
                plan_value(value, values, static_values, call_sources),
            )
            for name, value in kwargs.items()
        )

        if any(value is None for value in planned_args) or any(
            value is None for _name, value in planned_kwargs
        ):
            return None

        planned_call = BoundCall(bound_kernel, planned_args, planned_kwargs)

        requires_values = any(
            isinstance(value, ValueRef) for value in planned_args
        ) or any(isinstance(value, ValueRef) for _name, value in planned_kwargs)

        if requires_values:
            return InvocationPlan(planned_call, True)

        direct_call = build_direct_invocation(
            planned_call.function,
            planned_call.args,
            planned_call.kwargs,
        )

        return InvocationPlan(direct_call, False)

    return prepare


def _runtime_alias_signature(abi, public):
    from ninetoothed.compiler.runtime import _binding_value

    output_names = set(abi.outputs)
    physical_tensors = {}
    aliases = []

    for binding in abi.kernel_args:
        if binding.source not in public or binding.kind not in {
            "tensor",
            "scalar",
            "constexpr",
            "jagged_values",
            "jagged_offsets",
        }:
            continue

        value = _binding_value(binding, public)

        if binding.kind in {"scalar", "constexpr"} and not all(
            hasattr(value, attribute) for attribute in ("data_ptr", "shape", "stride")
        ):
            continue

        identity = (binding.source, binding.kind)
        access = binding.access or (
            "read"
            if binding.kind in {"scalar", "constexpr", "jagged_offsets"}
            else "read_write"
            if binding.source in output_names
            else "read"
        )
        previous = physical_tensors.get(identity)

        if previous is not None and previous[2] != access:
            access = "read_write"

        physical_tensors[identity] = (
            *identity,
            access,
            value,
            tensor_memory_span(value),
        )

    writers = tuple(
        tensor
        for tensor in physical_tensors.values()
        if tensor[2] in {"write", "read_write"}
    )
    readers = tuple(
        tensor
        for tensor in physical_tensors.values()
        if tensor[2] in {"read", "read_write"}
    )

    for writer_name, writer_kind, _access, writer, writer_span in writers:
        for reader_name, reader_kind, _access, reader, reader_span in readers:
            overlaps = writer is reader

            if not overlaps:
                overlaps = memory_spans_overlap(writer_span, reader_span)

            if overlaps:
                aliases.append((writer_name, writer_kind, reader_name, reader_kind))

    return tuple(aliases)


def _tuned_runtime_launch(
    tuner,
    candidates_by_launch,
    handle,
    compilation,
    validate_bindings=None,
):
    from ninetoothed.compiler.runtime import (
        _arm_prepared_runtime_launch,
        _empty_launch,
        _first_output,
        _public_values,
        _remember_verified_runtime_call,
        _runtime_call_identity,
    )

    active_identity = None
    active = None
    prepared_calls = {}

    def evict(identity, token):
        nonlocal active, active_identity
        cached = prepared_calls.get(identity)

        if cached is not None and cached[2].cache_token is token:
            prepared_calls.pop(identity, None)

        if active is not None and active[2].cache_token is token:
            active = None
            active_identity = None

    def activate(identity, entry):
        nonlocal active, active_identity
        active_identity = identity
        active = entry
        record(entry[1])

    def record(selected):
        handle._selected_tuning_candidate = candidates_by_launch[selected]

    def remember(identity, selection_key, selected, prepared):
        token = object()

        def collected(_reference):
            evict(identity, token)

        prepared = _arm_prepared_runtime_launch(prepared, collected, token)

        if prepared is None:
            return None

        entry = (selection_key, selected, prepared)
        _remember_verified_runtime_call(prepared_calls, identity, entry)
        activate(identity, entry)

        return prepared

    def remember_best_effort(identity, selection_key, selected, prepared):
        try:
            return remember(identity, selection_key, selected, prepared)
        except TypeError:
            return None

    def launch(*args, **kwargs):
        active_snapshot = active
        active_identity_snapshot = active_identity
        identity = _runtime_call_identity(args, kwargs)

        if (
            active_snapshot is not None
            and identity == active_identity_snapshot
            and active_snapshot[2].matches(
                args,
                kwargs,
                identity_verified=True,
            )
        ):
            return active_snapshot[1]._ninetoothed_invoke_prepared(
                active_snapshot[2],
                args,
                kwargs,
            )

        cached = prepared_calls.pop(identity, None)

        if cached is not None and cached[2].matches(
            args,
            kwargs,
            identity_verified=True,
        ):
            prepared_calls[identity] = cached
            activate(identity, cached)

            return cached[1]._ninetoothed_invoke_prepared(cached[2], args, kwargs)

        public = _public_values(
            compilation.launch_abi,
            args,
            kwargs,
            specs=compilation.kernel.tensors,
            device_types=runtime_device_types(compilation),
        )

        if _empty_launch(compilation.launch_abi, public):
            if validate_bindings is not None:
                validate_bindings(public)

            return _first_output(compilation.launch_abi, public)

        key = tuner._make_arg_key(args, kwargs)
        alias_signature = _runtime_alias_signature(compilation.launch_abi, public)
        selection_key = (key, alias_signature)
        selected = next(
            (
                entry[1]
                for entry in reversed(tuple(prepared_calls.values()))
                if entry[0] == selection_key
            ),
            None,
        )

        if selected is None and cached is not None and cached[0] == selection_key:
            selected = cached[1]

        if selected is None and alias_signature:
            selected = tuner._funcs[0]

            try:
                prepared = selected._ninetoothed_prepare(
                    args,
                    kwargs,
                    public=public,
                )
            except Exception:  # noqa: BLE001
                result = selected(*args, **kwargs)
            else:
                result = selected._ninetoothed_invoke_prepared(
                    prepared,
                    args,
                    kwargs,
                )
                remember_best_effort(
                    identity,
                    selection_key,
                    selected,
                    prepared,
                )

            record(selected)

            return result

        if selected is None:
            result = tuner(*args, **kwargs)
            selected = tuner._best_func[key]
            record(selected)

            try:
                prepared = selected._ninetoothed_prepare(args, kwargs, public=public)
            except Exception:  # noqa: BLE001
                return result

            remember_best_effort(identity, selection_key, selected, prepared)

            return result

        try:
            prepared = selected._ninetoothed_prepare(args, kwargs, public=public)
        except Exception:  # noqa: BLE001
            result = selected(*args, **kwargs)
            record(selected)

            return result

        result = selected._ninetoothed_invoke_prepared(
            prepared,
            args,
            kwargs,
        )
        record(selected)
        remember_best_effort(identity, selection_key, selected, prepared)

        return result

    return launch


def _triton_specialization_key(compilation, args, kwargs):
    from ninetoothed.auto_tuner import AutoTuner

    public = dict(zip(compilation.launch_abi.public_args, args))
    public.update(kwargs)
    scalar_values = []

    for binding in compilation.launch_abi.kernel_args:
        if (
            binding.kind not in {"scalar", "constexpr", "meta"}
            or binding.source not in public
        ):
            continue

        value = public[binding.source]
        shape = getattr(value, "shape", None)

        if shape is not None and not tuple(shape) and hasattr(value, "item"):
            value = value.item()

        scalar_values.append((binding.source, type(value).__name__, repr(value)))

    base = AutoTuner._make_arg_key(args, kwargs)

    return f"{base}, specialization={tuple(scalar_values)!r}"


def _runtime_validator(compilation, validate_bindings):
    from ninetoothed.compiler.runtime import _public_values

    def validate(args, kwargs):
        public = _public_values(
            compilation.launch_abi,
            args,
            kwargs,
            specs=compilation.kernel.tensors,
            device_types=runtime_device_types(compilation),
        )

        if validate_bindings is not None:
            validate_bindings(public)

    return validate


def _runtime_binding_validator(compilation):
    validators = tuple(
        validator
        for validator in (
            _runtime_vector_validator(compilation),
            build_layout_transfer_validator(
                getattr(compilation.artifact, "metadata", {}),
                compilation.launch_abi,
            ),
        )
        if validator is not None
    )

    if not validators:
        return None

    def validate(public):
        for validator in validators:
            validator(public)

    return validate


def _runtime_vector_validator(compilation):
    metadata = getattr(compilation.artifact, "metadata", {})
    limit = metadata.get("vector_numel_limit")
    schedule = metadata.get("ssa_schedule", {})
    reduction = schedule.get("reduction", {})

    if reduction.get("mode") != "row-vector":
        return None

    import sympy

    extent_expression = sympy.sympify(str(reduction["extent"]))
    program_constraints = tuple(
        (
            tuple(sympy.sympify(str(value)) for value in actual),
            tuple(sympy.sympify(str(value)) for value in expected),
        )
        for actual, expected in reduction.get("program_constraints", ())
    )
    expressions = (
        extent_expression,
        *(
            expression
            for constraint in program_constraints
            for shape in constraint
            for expression in shape
        ),
    )
    bindings = {binding.name: binding for binding in compilation.launch_abi.kernel_args}

    try:
        symbols = tuple(
            (symbol, bindings[str(symbol)])
            for symbol in sorted(
                set().union(*(expression.free_symbols for expression in expressions)),
                key=str,
            )
        )
    except KeyError as exc:
        raise ValueError(
            f"Triton reduction extent references unknown symbol `{exc.args[0]}`."
        ) from exc

    from ninetoothed.compiler.runtime import _binding_value

    last_values = None

    def validate(public):
        nonlocal last_values
        values = tuple(_binding_value(binding, public) for _symbol, binding in symbols)

        if values == last_values:
            return

        substitutions = {
            symbol: value for (symbol, _binding), value in zip(symbols, values)
        }

        def resolve(expression):
            resolved = expression.subs(substitutions)

            if resolved.free_symbols:
                names = ", ".join(sorted(map(str, resolved.free_symbols)))
                raise ValueError(f"Unresolved Triton row-vector symbols: {names}.")
            return int(resolved)

        extent = resolve(extent_expression)

        if limit is not None and extent > limit:
            block = 1 << (extent - 1).bit_length()
            raise ValueError(
                f"Triton row-vector reduction extent {extent} requires "
                f"BLOCK={block}, exceeding the backend tensor numel limit "
                f"{limit}; hierarchical reduction is not implemented."
            )

        for actual, expected in program_constraints:
            actual_total = 1
            expected_total = 1

            for expression in actual:
                actual_total *= resolve(expression)

            for expression in expected:
                expected_total *= resolve(expression)

            if actual_total != expected_total:
                raise ValueError(
                    "Triton row-vector reduction operand and output program "
                    "domains do not match; separate kernels are required."
                )

        last_values = values

    return validate


def _aot_materialize(compilation, *, output_dir):
    from ninetoothed.compiler.runtime import Handle, _publish_library

    compilation = _select_aot_candidate(compilation)
    artifact = compilation.artifact
    cache_key = compilation_cache_key(compilation)
    source = write_source(
        artifact.kernel_name,
        artifact.primary_source,
        "triton.py",
        cache_key=cache_key,
    )
    cache_library = artifact_directory(cache_key) / f"{artifact.kernel_name}.triton.so"

    with cache_lock(cache_library):
        _ensure_aot_library(compilation, source, cache_library)

        write_manifest(
            cache_library.with_suffix(".manifest.json"),
            _triton_aot_manifest(compilation, cache_key, source, cache_library),
        )

    library_path = _publish_library(
        cache_library,
        output_dir,
        f"{artifact.kernel_name}.triton.so",
    )
    _, function, enter, leave = _load_aot_exports(
        library_path,
        artifact.kernel_name,
    )
    wrapped = _aot_wrapper(
        function,
        enter,
        leave,
        compilation.launch_abi,
        compilation.kernel.tensors,
        validate_bindings=build_layout_transfer_validator(
            getattr(artifact, "metadata", {}),
            compilation.launch_abi,
        ),
    )
    handle = Handle(compilation, function, wrapped, source, library_path)
    write_manifest(
        handle._built_artifact.manifest_path,
        _triton_aot_manifest(compilation, cache_key, source, library_path),
    )

    return handle


def _select_aot_candidate(compilation):
    launch_plan = getattr(compilation, "launch_plan", None)

    if launch_plan is None:
        return compilation

    candidates = tuple(launch_plan.tuning_candidates)

    if len(candidates) <= 1:
        return compilation

    metadata = getattr(compilation.artifact, "metadata", {})

    if not metadata.get("layout_transfer"):
        raise ValueError(
            "Triton AOT accepts one launch configuration; use build() to "
            "benchmark and package multiple explicit configurations."
        )

    return replace(
        compilation,
        launch_plan=replace(
            compilation.launch_plan,
            tuning_candidates=(candidates[0],),
        ),
    )


def _ensure_aot_library(compilation, source: Path, library: Path) -> None:
    manifest = read_manifest(library.with_suffix(".manifest.json"))
    schema = None if manifest is None else manifest.get("triton_aot_launcher_schema")

    if (
        not library.is_file()
        or schema != _TRITON_AOT_LAUNCHER_SCHEMA
        or _cpp_source_bundle(library) is None
    ):
        _compile_aot_library(compilation, source, library)


def _triton_aot_manifest(compilation, cache_key, source, library):
    from ninetoothed.compiler.runtime import _built_manifest

    return dict(_built_manifest(compilation, cache_key, source, library)) | {
        "triton_aot_launcher_schema": _TRITON_AOT_LAUNCHER_SCHEMA,
    }


def _load_aot_exports(library_path, kernel_name):
    library = ctypes.CDLL(str(library_path))
    function = getattr(library, f"{kernel_name}_kernel_default")

    try:
        enter = library.ninetoothed_triton_enter
        leave = library.ninetoothed_triton_leave
    except AttributeError as exc:
        raise RuntimeError(
            "Triton AOT artifact is missing the CUDA context guard exports; "
            "rebuild the artifact with the current NineToothed version."
        ) from exc

    function.restype = ctypes.c_int
    enter.argtypes = []
    enter.restype = ctypes.c_int
    leave.argtypes = []
    leave.restype = None

    return library, function, enter, leave


def _gpu_aot_backend():
    backend = triton_backend()

    if backend in ("metax", "maca"):
        return "metax"
    return backend if backend in ("musa", "cuda") else None


def _is_ascend_triton_backend() -> bool:
    return triton_backend() == "npu"


def _launch_warps(target, requested):
    # Keep wave128 schedules within the tested 512-thread launch budget.
    if target.backend == "musa":
        return min(requested, 512 // target.warp_size)
    return requested


def _resolve_gpu_triton_target():
    env_spec = os.environ.get("NINETOOTHED_TRITON_TARGET", "").strip()

    if env_spec:
        from triton.backends.compiler import GPUTarget

        parts = env_spec.split(":")
        backend = parts[0]

        if backend == "musa" and (
            len(parts) != 3
            or not parts[1]
            or not parts[2].isdigit()
            or int(parts[2]) not in (32, 128)
        ):
            raise ValueError(
                "MUSA targets require musa:<arch>:<warp_size> (32 or 128)."
            )

        arch = int(parts[1]) if parts[1].isdigit() else parts[1]
        warp_size = (
            int(parts[2])
            if len(parts) > 2
            else (64 if backend in ("maca", "metax") else 32)
        )

        return GPUTarget(backend, arch, warp_size)

    from triton.runtime.driver import driver

    return driver.active.get_current_target()


def _ascend_ty_to_cpp(ty: str) -> tuple[str, int]:
    """Map Triton type string to (C++ type, alignment in packed Args struct)."""
    if ty.startswith("*"):
        return "void*", 8

    mapping = {
        "i1": ("int8_t", 1),
        "i8": ("int8_t", 1),
        "u8": ("uint8_t", 1),
        "i16": ("int16_t", 2),
        "u16": ("uint16_t", 2),
        "i32": ("int32_t", 4),
        "u32": ("uint32_t", 4),
        "i64": ("int64_t", 8),
        "u64": ("uint64_t", 8),
        "fp32": ("float", 4),
        "fp64": ("double", 8),
    }

    if ty not in mapping:
        raise ValueError(f"Unsupported Ascend Triton AOT scalar type: {ty!r}.")
    return mapping[ty]


_ASCEND_RT_EXTERN_DECL = """extern "C" {
typedef int32_t rtError_t;
typedef void* rtStream_t;
typedef struct {
  uint32_t magic;
  uint32_t version;
  const void* data;
  uint64_t length;
} rtDevBinary_t;
constexpr uint32_t RT_DEV_BINARY_MAGIC_ELF = 0x43554245U;
constexpr uint32_t RT_DEV_BINARY_MAGIC_ELF_AIVEC = 0x41415246U;
rtError_t rtDevBinaryRegister(const rtDevBinary_t* bin, void** handle);
rtError_t rtFunctionRegister(void* binHandle, const void* stubFunc,
                             const char* stubName, const void* devFunc,
                             uint32_t funcMode);
rtError_t rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);
rtError_t rtKernelLaunch(const void* stubFunc, uint32_t blockDim, void* args,
                         uint32_t argsSize, void* smDesc, rtStream_t stm);
}"""


def _format_ascend_c_bytes(data: bytes) -> str:
    hex_bytes = [f"0x{b:02x}" for b in data]

    return "\n".join(
        "    " + ", ".join(hex_bytes[i : i + 16]) + ","
        for i in range(0, len(hex_bytes), 16)
    )


def compile_ascend_triton_variant(fn, *, signature: dict, constants: dict) -> dict:
    """Compile one Triton kernel variant to Ascend npubin bytes + runtime metadata."""
    import inspect

    import triton

    ast_params = inspect.signature(triton.compiler.ASTSource.__init__).parameters

    if "constexprs" in ast_params:
        sig_clean = {k: v for k, v in signature.items() if v != "constexpr"}
        src = triton.compiler.ASTSource(
            fn=fn, signature=sig_clean, constexprs=constants
        )
    else:
        src = triton.compiler.ASTSource(fn=fn, signature=signature, constants=constants)

    cc = triton.compile(src)
    md = (
        cc.metadata._asdict()
        if hasattr(cc.metadata, "_asdict")
        else dict(vars(cc.metadata))
    )

    return {
        "npubin": cc.asm["npubin"],
        "kernel_name": md["kernel_name"],
        "mix_mode": md.get("mix_mode", "aiv"),
        "workspace_size": int(md.get("workspace_size", 0) or 0),
    }


def build_ascend_aot_module(
    *,
    output_dir: str | Path,
    op_name: str,
    header_code: str,
    stub_cpp_code: str,
    kernel_fn,
    variants: list[dict],
    extra_cpp_preamble: str,
    workspace_fn_code: str,
    launch_fn_code: str,
) -> tuple[Path, Path]:
    """Emit AOT Ascend npubin C++ header/source for a NineToothed operator.

    Each entry in `variants` must provide:
      - `signature`: dict of param_name -> Triton type string
      - `constants`: dict of constexpr_name -> value
      - `dispatch_cond`: C++ boolean expression selecting this variant
    """
    out_dir = Path(output_dir) / op_name
    out_dir.mkdir(parents=True, exist_ok=True)
    header_path = out_dir / f"infini_ops_ninetoothed_{op_name}.h"
    cpp_path = out_dir / f"infini_ops_ninetoothed_{op_name}.cpp"
    header_path.write_text(header_code, encoding="utf-8")

    if not _is_ascend_triton_backend():
        cpp_path.write_text(stub_cpp_code, encoding="utf-8")

        return header_path, cpp_path

    bin_decls = []
    reg_entries = []
    ws_cases = []
    dispatch_cases = []

    for idx, var in enumerate(variants):
        compiled = compile_ascend_triton_variant(
            kernel_fn, signature=var["signature"], constants=var["constants"]
        )
        npubin = compiled["npubin"]
        kname = compiled["kernel_name"]
        ws_per_block = compiled["workspace_size"]
        magic = (
            "RT_DEV_BINARY_MAGIC_ELF_AIVEC"
            if compiled["mix_mode"] == "aiv"
            else "RT_DEV_BINARY_MAGIC_ELF"
        )
        cond = var["dispatch_cond"]
        bin_decls.append(
            f"static const unsigned char kBin_{idx}[] = {{\n"
            f"{_format_ascend_c_bytes(npubin)}\n}};\n"
            f"static size_t kStub_{idx} = 0;\n"
            f"static constexpr uint64_t kWsPerBlock_{idx} = {ws_per_block}ULL;\n"
        )
        reg_entries.append(
            f"  RegisterVariant({idx}, kBin_{idx}, sizeof(kBin_{idx}), {magic}, "
            f'"{kname}", "nt_{op_name}_stub_{idx}", &kStub_{idx});'
        )
        ws_cases.append(f"  if ({cond}) ws_per_block = kWsPerBlock_{idx};")
        dispatch_cases.append(f"  if ({cond}) stub = &kStub_{idx};")

    n_var = len(variants)
    handles_init = ", ".join(["nullptr"] * n_var)
    cpp_src = (
        f'#include "{op_name}/infini_ops_ninetoothed_{op_name}.h"\n\n'
        f"#include <cstddef>\n#include <cstdint>\n#include <mutex>\n\n"
        f"{_ASCEND_RT_EXTERN_DECL}\n\n"
        f"{extra_cpp_preamble}\n"
        f"namespace {{\n\n"
        f"{''.join(bin_decls)}\n"
        f"static void* kDevBinHandles[{n_var}] = {{{handles_init}}};\n"
        f"static std::once_flag kInitOnce;\n\n"
        f"static void RegisterVariant(int idx, const unsigned char* data, size_t len,\n"
        f"                            uint32_t magic, const char* kname,\n"
        f"                            const char* stub_name, void* stub_ptr) {{\n"
        f"  rtDevBinary_t devbin{{magic, 0, data, len}};\n"
        f"  if (rtDevBinaryRegister(&devbin, &kDevBinHandles[idx]) == 0) {{\n"
        f"    rtFunctionRegister(kDevBinHandles[idx], stub_ptr, stub_name,\n"
        f"                       const_cast<char*>(kname), 0);\n"
        f"  }}\n"
        f"}}\n\n"
        f"static void EnsureRegistered() {{\n"
        f"  std::call_once(kInitOnce, []() {{\n"
        f"{chr(10).join(reg_entries)}\n"
        f"  }});\n"
        f"}}\n\n"
        f"}}  // namespace\n\n"
        f"{workspace_fn_code.format(ws_cases=chr(10).join(ws_cases))}\n\n"
        f"{launch_fn_code.format(dispatch_cases=chr(10).join(dispatch_cases))}\n"
    )
    cpp_path.write_text(cpp_src, encoding="utf-8")

    return header_path, cpp_path


def _gpu_compile_options(target, num_warps, num_stages, enable_musa_mma):
    options = {"num_warps": int(num_warps), "num_stages": int(num_stages)}

    # Keep the MUSA matrix instruction switch local to the requesting kernel.
    if (
        enable_musa_mma
        and target.backend == "musa"
        and target.arch == 22
        and target.warp_size == 128
    ):
        options["en_wmma"] = True

    return options


def compile_gpu_triton_variant(
    fn,
    *,
    signature: dict,
    constants: dict,
    divisible_by_16: tuple[str, ...] | list[str] = (),
    equal_to_1: tuple[str, ...] | list[str] = (),
    num_warps: int = 4,
    num_stages: int = 2,
    enable_musa_mma: bool = False,
) -> dict:
    """Compile one Triton kernel variant to MetaX, MUSA or CUDA."""
    import triton

    backend = _gpu_aot_backend()

    if backend is None:
        raise RuntimeError("No active MetaX, MUSA or CUDA Triton backend found.")

    div16_names = set(divisible_by_16)
    eq1_names = set(equal_to_1)
    div16_indices = [i for i, name in enumerate(fn.arg_names) if name in div16_names]
    eq1_indices = [i for i, name in enumerate(fn.arg_names) if name in eq1_names]

    import inspect as _inspect

    has_attrs_descriptor = hasattr(triton.compiler, "AttrsDescriptor")
    ast_params = _inspect.signature(triton.compiler.ASTSource.__init__).parameters

    if has_attrs_descriptor:
        idx_sig = {}
        idx_const = {}

        for i, name in enumerate(fn.arg_names):
            if name in constants:
                idx_const[i] = constants[name]
            elif name in eq1_names:
                idx_const[i] = 1
            else:
                idx_sig[i] = signature[name]

        attrs = triton.compiler.AttrsDescriptor(
            divisible_by_16=div16_indices, equal_to_1=eq1_indices
        )
        src = triton.compiler.ASTSource(
            fn=fn, signature=idx_sig, constants=idx_const, attrs=attrs
        )
    elif "constexprs" in ast_params:
        named_sig = {}
        idx_const = {}

        for i, name in enumerate(fn.arg_names):
            if name in constants:
                named_sig[name] = "constexpr"
                idx_const[(i,)] = constants[name]
            elif name in eq1_names:
                named_sig[name] = "constexpr"
                idx_const[(i,)] = 1
            else:
                named_sig[name] = signature[name]

        attrs_36 = {(i,): [["tt.divisibility", 16]] for i in div16_indices}
        src = triton.compiler.ASTSource(
            fn=fn, signature=named_sig, constexprs=idx_const, attrs=attrs_36
        )
    else:
        named_sig = {}
        named_const = {}

        for i, name in enumerate(fn.arg_names):
            if name in constants:
                named_sig[name] = "constexpr"
                named_const[name] = constants[name]
            elif name in eq1_names:
                named_sig[name] = "constexpr"
                named_const[name] = 1
            else:
                named_sig[name] = signature[name]

        from triton.backends.compiler import AttrsDescriptor as _BackendAttrs

        attrs_32 = _BackendAttrs.from_dict(
            {
                "arg_properties": {
                    "tt.divisibility": div16_indices,
                    "tt.equal_to": eq1_indices,
                },
                "cls": "AttrsDescriptor",
            }
        )
        src = triton.compiler.ASTSource(
            fn=fn, signature=named_sig, constants=named_const, attrs=attrs_32
        )

    target = _resolve_gpu_triton_target()
    num_warps = _launch_warps(target, num_warps)
    cc = triton.compile(
        src,
        target=target,
        options=_gpu_compile_options(target, num_warps, num_stages, enable_musa_mma),
    )
    asm_key = {"metax": MACA.binary, "musa": MUSA.binary, "cuda": "cubin"}[backend]
    warp_size = int(getattr(target, "warp_size", 64 if backend == "metax" else 32))

    return {
        "backend": backend,
        "binary": cc.asm[asm_key],
        "kernel_name": getattr(cc.metadata, "name", fn.__name__),
        "shared": int(getattr(cc.metadata, "shared", 0) or 0),
        "block_x": int(num_warps) * warp_size,
        "needs_scratch": ("constexprs" in ast_params)
        or hasattr(cc.metadata, "global_scratch_size"),
    }


def build_gpu_aot_module(
    *,
    output_dir: str | Path,
    op_name: str,
    header_code: str,
    stub_cpp_code: str,
    kernel_fn=None,
    variants: list[dict],
    extra_cpp_preamble: str = "",
    launch_fn_code: str,
) -> tuple[Path, Path]:
    """Emit AOT MetaX, MUSA or NVIDIA C++ header/source for a NineToothed op.

    Each entry in `variants` must provide:
      - `signature`: dict of param_name -> Triton type string
      - `constants`: dict of constexpr_name -> value
      - `dispatch_cond`: C++ boolean expression selecting this variant
      - optional `kernel_fn` (defaults to module-level `kernel_fn`)
      - optional `dispatch_var` (defaults to `"variant_idx"`)
      - optional `divisible_by_16`, `equal_to_1`, `num_warps` (default 4), `num_stages` (default 2)
    """
    out_dir = Path(output_dir) / op_name
    out_dir.mkdir(parents=True, exist_ok=True)
    header_path = out_dir / f"infini_ops_ninetoothed_{op_name}.h"
    cpp_path = out_dir / f"infini_ops_ninetoothed_{op_name}.cpp"
    header_path.write_text(header_code, encoding="utf-8")

    backend = _gpu_aot_backend()

    if backend is None:
        cpp_path.write_text(stub_cpp_code, encoding="utf-8")

        return header_path, cpp_path

    bin_decls = []
    bin_ptrs = []
    kernel_names = []
    shared_sizes = []
    block_xs = []
    needs_scratch_flags = []
    dispatch_cases = []

    for idx, var in enumerate(variants):
        v_fn = var.get("kernel_fn", kernel_fn)
        assert v_fn is not None, (
            "Each variant must specify `kernel_fn` or pass module `kernel_fn`."
        )
        compiled = compile_gpu_triton_variant(
            v_fn,
            signature=var["signature"],
            constants=var["constants"],
            divisible_by_16=var.get("divisible_by_16", ()),
            equal_to_1=var.get("equal_to_1", ()),
            num_warps=var.get("num_warps", 4),
            num_stages=var.get("num_stages", 2),
            enable_musa_mma=var.get("enable_musa_mma", False),
        )
        bin_bytes = compiled["binary"]
        bin_decls.append(
            f"static const unsigned char kBin_{idx}[] = {{\n"
            f"{_format_ascend_c_bytes(bin_bytes)}\n}};\n"
        )
        bin_ptrs.append(f"kBin_{idx}")
        kernel_names.append(f'"{compiled["kernel_name"]}"')
        shared_sizes.append(str(compiled["shared"]))
        block_xs.append(str(compiled["block_x"]))
        needs_scratch_flags.append("true" if compiled["needs_scratch"] else "false")
        dvar = var.get("dispatch_var", "variant_idx")
        dispatch_cases.append(f"  if ({var['dispatch_cond']}) {dvar} = {idx};")

    n_var = len(variants)
    nulls = ", ".join(["nullptr"] * n_var)

    if backend in ("metax", "musa"):
        drv = MUSA if backend == "musa" else MACA
        runtime_inc = f"#include {drv.header}"
        runtime_body = f"""static {drv.module} kMods[{n_var}] = {{{nulls}}};
static {drv.function} kFuncs[{n_var}] = {{{nulls}}};
static std::once_flag kInitOnce;

static void EnsureLoaded() {{
  std::call_once(kInitOnce, []() {{
    {drv.context} ctx = nullptr;
    if ({drv.prefix}CtxGetCurrent(&ctx) == {drv.success} && ctx == nullptr) {{
      int dev = 0;
      {drv.get_device};
      if ({drv.prefix}DevicePrimaryCtxRetain(&ctx, dev) == {drv.success}) {{
        {drv.prefix}CtxSetCurrent(ctx);
      }}
    }}
    for (int i = 0; i < {n_var}; ++i) {{
      if ({drv.prefix}ModuleLoadData(&kMods[i], kBins[i]) == {drv.success}) {{
        {drv.prefix}ModuleGetFunction(&kFuncs[i], kMods[i], kKernelNames[i]);
      }}
    }}
  }});
}}

static int LaunchVariant(int idx, void* stream,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         void** user_args, size_t num_user_args) {{
  EnsureLoaded();
  if (idx < 0 || idx >= {n_var} || kFuncs[idx] == nullptr) return -1;
  if (gx == 0 || gy == 0 || gz == 0) return 0;
  if (num_user_args > 60) return -2;
  void* full_args[64];
  for (size_t i = 0; i < num_user_args; ++i) full_args[i] = user_args[i];
  {drv.devptr} g_scratch = 0;
  {drv.devptr} p_scratch = 0;
  if (kNeedsScratch[idx]) {{
    full_args[num_user_args] = &g_scratch;
    full_args[num_user_args + 1] = &p_scratch;
  }}
  {drv.result} err = {drv.launch}(
      kFuncs[idx], gx, gy, gz, kBlockX[idx], 1, 1, kShared[idx],
      static_cast<{drv.stream}>(stream), full_args, nullptr);
  return err == {drv.success} ? 0 : static_cast<int>(err);
}}"""
    else:
        runtime_inc = "#include <cuda.h>"
        runtime_body = f"""static CUmodule kMods[{n_var}] = {{{nulls}}};
static CUfunction kFuncs[{n_var}] = {{{nulls}}};
static std::once_flag kInitOnce;

static void EnsureLoaded() {{
  std::call_once(kInitOnce, []() {{
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) == CUDA_SUCCESS && ctx == nullptr) {{
      if (cuDevicePrimaryCtxRetain(&ctx, 0) == CUDA_SUCCESS) {{
        cuCtxSetCurrent(ctx);
      }}
    }}
    for (int i = 0; i < {n_var}; ++i) {{
      if (cuModuleLoadData(&kMods[i], kBins[i]) == CUDA_SUCCESS) {{
        if (cuModuleGetFunction(&kFuncs[i], kMods[i], kKernelNames[i]) ==
                CUDA_SUCCESS &&
            kShared[i] > 49152U) {{
          cuFuncSetAttribute(
              kFuncs[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
              static_cast<int>(kShared[i]));
        }}
      }}
    }}
  }});
}}

static int LaunchVariant(int idx, void* stream,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         void** user_args, size_t num_user_args) {{
  EnsureLoaded();
  if (idx < 0 || idx >= {n_var} || kFuncs[idx] == nullptr) return -1;
  if (gx == 0 || gy == 0 || gz == 0) return 0;
  if (num_user_args > 60) return -2;
  void* full_args[64];
  for (size_t i = 0; i < num_user_args; ++i) full_args[i] = user_args[i];
  CUdeviceptr g_scratch = 0;
  CUdeviceptr p_scratch = 0;
  if (kNeedsScratch[idx]) {{
    full_args[num_user_args] = &g_scratch;
    full_args[num_user_args + 1] = &p_scratch;
  }}
  CUresult err = cuLaunchKernel(
      kFuncs[idx], gx, gy, gz, kBlockX[idx], 1, 1, kShared[idx],
      static_cast<CUstream>(stream), full_args, nullptr);
  return err == CUDA_SUCCESS ? 0 : static_cast<int>(err);
}}"""

    cpp_src = (
        f'#include "{op_name}/infini_ops_ninetoothed_{op_name}.h"\n\n'
        f"#include <cstddef>\n#include <cstdint>\n#include <mutex>\n"
        f"{runtime_inc}\n\n"
        f"{extra_cpp_preamble}\n"
        f"namespace {{\n\n"
        f"{''.join(bin_decls)}\n"
        f"static const unsigned char* const kBins[{n_var}] = {{{', '.join(bin_ptrs)}}};\n"
        f"static const char* const kKernelNames[{n_var}] = {{{', '.join(kernel_names)}}};\n"
        f"static constexpr uint32_t kShared[{n_var}] = {{{', '.join(shared_sizes)}}};\n"
        f"static constexpr uint32_t kBlockX[{n_var}] = {{{', '.join(block_xs)}}};\n"
        f"static constexpr bool kNeedsScratch[{n_var}] = {{{', '.join(needs_scratch_flags)}}};\n\n"
        f"{runtime_body}\n\n"
        f"}}  // namespace\n\n"
        f"{launch_fn_code.format(dispatch_cases=chr(10).join(dispatch_cases))}\n"
    )
    cpp_path.write_text(cpp_src, encoding="utf-8")

    return header_path, cpp_path


def _compile_ascend_aot_sources(
    source: Path,
    kernel_name: str,
    signatures: tuple[str, ...],
    grid_str: str,
    num_warps: int,
    num_stages: int,
    out_path: Path,
    linked_path: Path,
) -> tuple[tuple[Path, ...], tuple[Path, ...], tuple[str, ...]]:
    import hashlib
    import importlib.util

    spec = importlib.util.spec_from_file_location(source.stem, source)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    kernel = getattr(mod, kernel_name)

    grid = [g.strip() for g in grid_str.split(",")]
    assert len(grid) == 3

    def _parse_const(s):
        try:
            return int(s)
        except ValueError:
            pass

        try:
            return float(s)
        except ValueError:
            pass
        return None

    h_files: list[Path] = []
    c_files: list[Path] = []
    func_names: list[str] = []
    variant_decls: list[str] = []
    variant_branches: list[str] = []
    full_sig_c = ""

    for sig_index, signature_str in enumerate(signatures):
        sig_tokens = [s.strip() for s in signature_str.split(",")]
        sig_hash = hashlib.sha256(
            " ".join(sig_tokens + [f"w{num_warps}s{num_stages}"]).encode()
        ).hexdigest()[:8]

        hints = {
            i: _parse_const(s.split(":")[1])
            for i, s in enumerate(sig_tokens)
            if ":" in s
        }
        hints = {k: v for k, v in hints.items() if v is not None}
        constants_idx = {i: _parse_const(s) for i, s in enumerate(sig_tokens)}
        constants_idx = {k: v for k, v in constants_idx.items() if v is not None}
        equal_to_1 = [i for i, h in hints.items() if h == 1]
        divisible_by_16 = [i for i, h in hints.items() if h == 16]

        sig_dict = {}
        const_dict = {}
        arg_names = []
        arg_types = []

        for i, tok in enumerate(sig_tokens):
            name = kernel.arg_names[i]

            if i in constants_idx:
                sig_dict[name] = "constexpr"
                const_dict[name] = constants_idx[i]
            elif i in equal_to_1:
                sig_dict[name] = "constexpr"
                const_dict[name] = 1
            else:
                ty = tok.split(":")[0]
                sig_dict[name] = ty
                arg_names.append(name)
                arg_types.append(ty)

        compiled = compile_ascend_triton_variant(
            kernel, signature=sig_dict, constants=const_dict
        )
        npubin = compiled["npubin"]
        triton_kname = compiled["kernel_name"]
        ws_per_block = compiled["workspace_size"]
        magic = (
            "RT_DEV_BINARY_MAGIC_ELF_AIVEC"
            if compiled["mix_mode"] == "aiv"
            else "RT_DEV_BINARY_MAGIC_ELF"
        )

        func_name = f"{kernel_name}_{sig_hash}_v{sig_index}"
        sig_c = ", ".join(
            f"{_ascend_ty_to_cpp(ty)[0]} {name}"
            for name, ty in zip(arg_names, arg_types)
        )

        if sig_index == 0:
            full_sig_c = ", ".join(
                f"{_ascend_ty_to_cpp(sig_tokens[i].split(':')[0])[0]} {kernel.arg_names[i]}"
                for i in range(len(sig_tokens))
                if i not in constants_idx
            )

        call_args = ", ".join(arg_names)

        args_fields = "\n".join(
            f"        {_ascend_ty_to_cpp(ty)[0]} {name} __attribute__((aligned({_ascend_ty_to_cpp(ty)[1]})));"
            for name, ty in zip(arg_names, arg_types)
        )
        args_init = ", ".join(arg_names)
        args_init_prefix = f"{args_init}, " if args_init else ""

        h_text = (
            f"#include <acl/acl.h>\n#include <stdint.h>\n"
            f'#ifdef __cplusplus\nextern "C" {{\n#endif\n'
            f"aclError {func_name}(aclrtStream stream, {sig_c});\n"
            f"void load_{func_name}(void);\n"
            f"void unload_{func_name}(void);\n"
            f"#ifdef __cplusplus\n}}\n#endif\n"
        )
        c_text = f"""#include <acl/acl.h>
#include <stddef.h>
#include <stdint.h>
#include <mutex>

{_ASCEND_RT_EXTERN_DECL}

static const unsigned char {func_name}_npubin[{len(npubin)}] = {{
{_format_ascend_c_bytes(npubin)}
}};
static void* {func_name}_bin_handle = nullptr;
static size_t {func_name}_stub = 0;
static std::once_flag {func_name}_once;

extern "C" void load_{func_name}(void) {{
    std::call_once({func_name}_once, []() {{
        rtDevBinary_t devbin{{{magic}, 0, {func_name}_npubin, sizeof({func_name}_npubin)}};
        if (rtDevBinaryRegister(&devbin, &{func_name}_bin_handle) == 0) {{
            rtFunctionRegister({func_name}_bin_handle, &{func_name}_stub,
                               "{func_name}_stub", const_cast<char*>("{triton_kname}"), 0);
        }}
    }});
}}

extern "C" void unload_{func_name}(void) {{}}

extern "C" aclError {func_name}(aclrtStream stream, {sig_c}) {{
    load_{func_name}();
    int32_t gX = (int32_t)({grid[0]});
    int32_t gY = (int32_t)({grid[1]});
    int32_t gZ = (int32_t)({grid[2]});
    uint32_t blockNum = (uint32_t)(gX * gY * gZ);
    if (blockNum == 0) return ACL_SUCCESS;
    void* ffts_addr = nullptr;
    uint32_t ffts_len = 0;
    if (rtGetC2cCtrlAddr(reinterpret_cast<uint64_t*>(&ffts_addr), &ffts_len) != 0) {{
        return ACL_ERROR_INTERNAL_ERROR;
    }}
    void* ws_ptr = nullptr;
    if ({ws_per_block}ULL > 0) {{
        thread_local void* tl_ws = nullptr;
        thread_local uint64_t tl_cap = 0;
        uint64_t needed = {ws_per_block}ULL * blockNum;
        if (needed > tl_cap) {{
            if (tl_ws) aclrtFree(tl_ws);
            aclrtMalloc(&tl_ws, needed, ACL_MEM_MALLOC_HUGE_FIRST);
            tl_cap = needed;
        }}
        ws_ptr = tl_ws;
    }}
    struct __attribute__((packed)) Args {{
        void* ffts_addr __attribute__((aligned(8)));
        void* syncBlockLock __attribute__((aligned(8)));
        void* workspace_addr __attribute__((aligned(8)));
{args_fields}
        int32_t gridX __attribute__((aligned(4)));
        int32_t gridY __attribute__((aligned(4)));
        int32_t gridZ __attribute__((aligned(4)));
    }} args = {{ffts_addr, nullptr, ws_ptr, {args_init_prefix}gX, gY, gZ}};
    rtError_t rc = rtKernelLaunch(&{func_name}_stub, blockNum, &args, sizeof(args),
                                  nullptr, static_cast<rtStream_t>(stream));
    return rc == 0 ? ACL_SUCCESS : ACL_ERROR_INTERNAL_ERROR;
}}
"""
        h_file = out_path.with_suffix(f".{sig_hash}_v{sig_index}.h")
        c_file = out_path.with_suffix(f".{sig_hash}_v{sig_index}.cpp")
        h_file.write_text(h_text, encoding="utf-8")
        c_file.write_text(c_text, encoding="utf-8")
        h_files.append(h_file)
        c_files.append(c_file)
        func_names.append(func_name)
        variant_decls.append(f"aclError {func_name}(aclrtStream stream, {sig_c});")

        conditions = [f"({kernel.arg_names[i]} == 1)" for i in equal_to_1]
        conditions.extend(
            f"(((uintptr_t)({kernel.arg_names[i]}) & 15u) == 0u)"
            for i in divisible_by_16
        )

        if conditions:
            variant_branches.append(
                f"    if ({' && '.join(conditions)}) {{\n"
                f"        return {func_name}(stream, {call_args});\n"
                f"    }}"
            )
        else:
            variant_branches.append(f"    return {func_name}(stream, {call_args});")

    conditional_branches = [b for b in variant_branches if b.lstrip().startswith("if ")]
    fallback_branches = [
        b for b in variant_branches if not b.lstrip().startswith("if ")
    ]
    dispatch_body = "\n".join(conditional_branches + fallback_branches)
    decls_text = "\n".join(variant_decls)

    linked_h = linked_path.with_suffix(".h")
    linked_c = linked_path.with_suffix(".cpp")
    linked_h.write_text(
        f"#include <acl/acl.h>\n#include <stdint.h>\n"
        f'#ifdef __cplusplus\nextern "C" {{\n#endif\n'
        f"aclError {kernel_name}_default(aclrtStream stream, {full_sig_c});\n"
        f"#ifdef __cplusplus\n}}\n#endif\n",
        encoding="utf-8",
    )
    linked_c.write_text(
        f"#include <acl/acl.h>\n#include <stdint.h>\n"
        f'#ifdef __cplusplus\nextern "C" {{\n#endif\n'
        f"{decls_text}\n"
        f"aclError {kernel_name}_default(aclrtStream stream, {full_sig_c}) {{\n"
        f"{dispatch_body}\n"
        f"}}\n"
        f"#ifdef __cplusplus\n}}\n#endif\n",
        encoding="utf-8",
    )

    return tuple(h_files), tuple(c_files), tuple(func_names)


def _triton_context_guard_source_ascend(kernel_names: tuple[str, ...]) -> str:
    declarations = "\n".join(
        f'extern "C" void load_{name}(void);' for name in kernel_names
    )
    loads = "\n".join(f"        load_{name}();" for name in kernel_names)

    return (
        "#include <acl/acl.h>\n"
        "#include <mutex>\n"
        f"{declarations}\n"
        'extern "C" int ninetoothed_triton_enter(void) {\n'
        "    static std::once_flag loaded;\n"
        "    std::call_once(loaded, []() {\n"
        f"{loads}\n"
        "    });\n"
        "    return 0;\n"
        "}\n"
        'extern "C" void ninetoothed_triton_leave(void) {}\n'
    )


def _compile_driver_aot_sources(
    source: Path,
    kernel_name: str,
    signatures: tuple[str, ...],
    grid_str: str,
    num_warps: int,
    num_stages: int,
    out_path: Path,
    linked_path: Path,
) -> tuple[tuple[Path, ...], tuple[Path, ...], tuple[str, ...]]:
    import binascii
    import hashlib
    import importlib.util

    import triton

    target = _resolve_gpu_triton_target()

    if target.backend == "musa":
        from triton.backends.mtgpu.driver import ty_to_cpp

        drv = MUSA
    else:
        from triton.backends.metax.driver import ty_to_cpp

        drv = MACA

    try:
        from triton.compiler.code_generator import kernel_suffix
    except ImportError:
        kernel_suffix = None

    has_attrs_descriptor = hasattr(triton.compiler, "AttrsDescriptor")

    warp_size = int(target.warp_size)
    num_warps = _launch_warps(target, num_warps)
    spec = importlib.util.spec_from_file_location(source.stem, source)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    kernel = getattr(mod, kernel_name)

    grid = [g.strip() for g in grid_str.split(",")]
    assert len(grid) == 3

    def _parse_const(s):
        try:
            return int(s)
        except ValueError:
            pass

        try:
            return float(s)
        except ValueError:
            pass
        return None

    h_files: list[Path] = []
    c_files: list[Path] = []
    func_names: list[str] = []
    variant_decls: list[str] = []
    variant_branches: list[str] = []
    full_sig_c = ""

    for sig_index, signature_str in enumerate(signatures):
        sig_tokens = [s.strip() for s in signature_str.split(",")]
        meta_sig = f"warps{num_warps}xstages{num_stages}"
        sig_hash = hashlib.sha256(
            " ".join(sig_tokens + [meta_sig]).encode()
        ).hexdigest()[:8]

        hints = {
            i: _parse_const(s.split(":")[1])
            for i, s in enumerate(sig_tokens)
            if ":" in s
        }
        hints = {k: v for k, v in hints.items() if v is not None}
        constants = {i: _parse_const(s) for i, s in enumerate(sig_tokens)}
        constants = {k: v for k, v in constants.items() if v is not None}
        signature = {
            i: s.split(":")[0] for i, s in enumerate(sig_tokens) if i not in constants
        }

        divisible_by_16 = [i for i, h in hints.items() if h == 16]
        equal_to_1 = [i for i, h in hints.items() if h == 1]

        if drv is MUSA:
            # The MUSA Triton 3.2 fork expects named arguments and constants.
            from triton.backends.compiler import AttrsDescriptor

            attrs = AttrsDescriptor.from_hints(hints)
            names = kernel.arg_names
            named_const = {names[i]: v for i, v in constants.items()}
            named_const.update({names[i]: v for i, v in attrs.get_constants().items()})
            src = triton.compiler.ASTSource(
                fn=kernel,
                constants=named_const,
                signature={names[i]: v for i, v in signature.items()},
                attrs=attrs,
            )
            suffix = f"v{sig_index}"
        elif has_attrs_descriptor:
            attrs = triton.compiler.AttrsDescriptor(
                divisible_by_16=divisible_by_16, equal_to_1=equal_to_1
            )

            for i in equal_to_1:
                constants[i] = 1

            src = triton.compiler.ASTSource(
                fn=kernel, constants=constants, signature=signature, attrs=attrs
            )
            suffix = (
                kernel_suffix(signature.values(), attrs)
                if kernel_suffix is not None
                else f"v{sig_index}"
            )
        else:
            named_sig = {}

            for i in range(len(sig_tokens)):
                arg_name = kernel.arg_names[i]

                if i in constants or i in equal_to_1:
                    named_sig[arg_name] = "constexpr"
                else:
                    named_sig[arg_name] = signature[i]

            named_const = {(i,): v for i, v in constants.items()}

            for i in equal_to_1:
                named_const[(i,)] = 1

            attrs_36 = {(i,): [["tt.divisibility", 16]] for i in divisible_by_16}
            src = triton.compiler.ASTSource(
                fn=kernel, signature=named_sig, constexprs=named_const, attrs=attrs_36
            )
            suffix = f"v{sig_index}"

        ccinfo = triton.compile(
            src,
            target=target,
            options={"num_warps": num_warps, "num_stages": num_stages},
        )

        arg_names = []
        arg_types = []

        for i in signature.keys():
            if i not in equal_to_1:
                arg_names.append(kernel.arg_names[i])
                arg_types.append(signature[i])

        func_name = "_".join([kernel_name, sig_hash, suffix])
        triton_kernel_name = getattr(ccinfo.metadata, "name", kernel_name)
        needs_scratch_args = (drv is MACA and not has_attrs_descriptor) or hasattr(
            ccinfo.metadata, "global_scratch_size"
        )
        bin_bytes = ccinfo.asm[drv.binary]
        hex_str = binascii.hexlify(bin_bytes).decode("ascii")
        bin_data = ", ".join(
            f"0x{hex_str[i : i + 2]}" for i in range(0, len(hex_str), 2)
        )

        sig_c = ", ".join(
            f"{ty_to_cpp(ty)} {name}" for name, ty in zip(arg_names, arg_types)
        )

        if sig_index == 0:
            full_sig_c = ", ".join(
                f"{ty_to_cpp(signature[i])} {kernel.arg_names[i]}"
                for i in signature.keys()
            )

        arg_ptr_items = [f"&{name}" for name in arg_names]

        if needs_scratch_args:
            scratch_decl = (
                f"    {drv.devptr} _nt_global_scratch = 0;\n"
                f"    {drv.devptr} _nt_profile_scratch = 0;\n"
            )
            arg_ptr_items.extend(["&_nt_global_scratch", "&_nt_profile_scratch"])
        else:
            scratch_decl = ""

        arg_ptrs = ", ".join(arg_ptr_items)
        args_len = max(1, len(arg_ptr_items))
        call_args = ", ".join(arg_names)
        shared = int(ccinfo.metadata.shared)
        block_x = int(num_warps) * warp_size

        h_text = f"""#include {drv.header}
#include <stdint.h>
#include <inttypes.h>

{drv.result} {func_name}({drv.stream} stream, {sig_c});
void load_{func_name}(void);
void unload_{func_name}(void);
"""
        c_text = f"""#include <stdio.h>
#include <stdint.h>
#include <inttypes.h>
#include <string.h>
#include <stdlib.h>
#include {drv.header}

static inline void {func_name}_check({drv.result} code, const char *file, int line) {{
  if (code != {drv.success}) {{
    {drv.error_string}
    fprintf(stderr, "Triton Error [{drv.label}] at %s:%d: %s\\n", file, line, str ? str : "unknown");
  }}
}}

#ifdef __cplusplus
extern "C" {{
#endif
{drv.module} {func_name}_mod = NULL;
{drv.function} {func_name}_func = NULL;
static const unsigned char {func_name}_{drv.binary}[{len(bin_bytes)}] = {{ {bin_data} }};

void unload_{func_name}(void) {{
    if ({func_name}_mod != NULL) {{
        {func_name}_check({drv.prefix}ModuleUnload({func_name}_mod), __FILE__, __LINE__);
        {func_name}_mod = NULL;
        {func_name}_func = NULL;
    }}
}}

void load_{func_name}(void) {{
    {drv.result} err = {drv.prefix}ModuleLoadData(&{func_name}_mod, (const void *){func_name}_{drv.binary});
    if (err != {drv.success}) {{
        {func_name}_check(err, __FILE__, __LINE__);
        return;
    }}
    err = {drv.prefix}ModuleGetFunction(&{func_name}_func, {func_name}_mod, "{triton_kernel_name}");
    if (err != {drv.success}) {{
        {func_name}_check(err, __FILE__, __LINE__);
        return;
    }}
}}

{drv.result} {func_name}({drv.stream} stream, {sig_c}) {{
    if ({func_name}_func == NULL) {{
        load_{func_name}();
    }}
    unsigned int gX = (unsigned int)({grid[0]});
    unsigned int gY = (unsigned int)({grid[1]});
    unsigned int gZ = (unsigned int)({grid[2]});
{scratch_decl}    void *args[{args_len}] = {{ {arg_ptrs if arg_ptrs else "NULL"} }};
    if (gX * gY * gZ > 0) {{
        return {drv.launch}({func_name}_func, gX, gY, gZ, {block_x}, 1, 1, {shared}, stream, args, NULL);
    }}
    return {drv.success};
}}
#ifdef __cplusplus
}}
#endif
"""
        h_file = out_path.with_suffix(f".{sig_hash}_{suffix}.h")
        c_file = out_path.with_suffix(f".{sig_hash}_{suffix}.c")
        h_file.write_text(h_text, encoding="utf-8")
        c_file.write_text(c_text, encoding="utf-8")
        h_files.append(h_file)
        c_files.append(c_file)
        func_names.append(func_name)
        variant_decls.append(f"{drv.result} {func_name}({drv.stream} stream, {sig_c});")

        conditions = [f"({kernel.arg_names[i]} == 1)" for i in equal_to_1]
        conditions.extend(
            f"(((uintptr_t)({kernel.arg_names[i]}) & 15u) == 0u)"
            for i in divisible_by_16
        )

        if conditions:
            cond_expr = " && ".join(conditions)
            variant_branches.append(
                f"    if ({cond_expr}) {{\n"
                f"        return {func_name}(stream, {call_args});\n"
                f"    }}"
            )
        else:
            variant_branches.append(f"    return {func_name}(stream, {call_args});")

    # Prefer specialized (conditional) variants before the generic fallback.
    conditional_branches = [b for b in variant_branches if b.lstrip().startswith("if ")]
    fallback_branches = [
        b for b in variant_branches if not b.lstrip().startswith("if ")
    ]
    dispatch_body = "\n".join(conditional_branches + fallback_branches)
    decls_text = "\n".join(variant_decls)

    linked_h = linked_path.with_suffix(".h")
    linked_c = linked_path.with_suffix(".c")
    linked_h.write_text(
        f"#include {drv.header}\n#include <stdint.h>\n"
        f"{drv.result} {kernel_name}_default({drv.stream} stream, {full_sig_c});\n",
        encoding="utf-8",
    )
    linked_c.write_text(
        f"#include {drv.header}\n#include <stdint.h>\n"
        f'#ifdef __cplusplus\nextern "C" {{\n#endif\n'
        f"{decls_text}\n"
        f"{drv.result} {kernel_name}_default({drv.stream} stream, {full_sig_c}) {{\n"
        f"{dispatch_body}\n"
        f"}}\n"
        f"#ifdef __cplusplus\n}}\n#endif\n",
        encoding="utf-8",
    )

    return tuple(h_files), tuple(c_files), tuple(func_names)


def _driver_context_guard_source(kernel_names: tuple[str, ...], drv) -> str:
    declarations = "\n".join(
        (
            f'extern "C" {drv.module} {name}_mod;\n'
            f'extern "C" {drv.function} {name}_func;\n'
            f'extern "C" void load_{name}(void);'
        )
        for name in kernel_names
    )
    resets_and_loads = "\n".join(
        (
            f"        {name}_mod = nullptr;\n"
            f"        {name}_func = nullptr;\n"
            f"        load_{name}();\n"
            f"        if ({name}_mod == nullptr || {name}_func == nullptr) {{\n"
            "            launch_mutex.unlock();\n"
            f"            return {drv.invalid_handle};\n"
            "        }"
        )
        for name in kernel_names
    )
    stores = "\n".join(
        (
            f"        state.modules[{index}] = {name}_mod;\n"
            f"        state.functions[{index}] = {name}_func;"
        )
        for index, name in enumerate(kernel_names)
    )
    restores = "\n".join(
        (
            f"        {name}_mod = found->second.modules[{index}];\n"
            f"        {name}_func = found->second.functions[{index}];"
        )
        for index, name in enumerate(kernel_names)
    )

    return f"""#include <array>
#include {drv.header}
#include <mutex>
#include <unordered_map>

{declarations}

namespace {{
struct State {{
    std::array<{drv.module}, {len(kernel_names)}> modules{{}};
    std::array<{drv.function}, {len(kernel_names)}> functions{{}};
}};

std::mutex launch_mutex;
std::unordered_map<{drv.context}, State> context_states;
}}

extern "C" {drv.result} ninetoothed_triton_enter(void) {{
    launch_mutex.lock();

    {drv.context} context = nullptr;
    {drv.result} result = {drv.prefix}CtxGetCurrent(&context);

    if (result != {drv.success}) {{
        launch_mutex.unlock();
        return result;
    }}

    if (context == nullptr) {{
        int dev = 0;
        {drv.get_device};
        result = {drv.prefix}DevicePrimaryCtxRetain(&context, dev);
        if (result != {drv.success}) {{
            launch_mutex.unlock();
            return result;
        }}
        result = {drv.prefix}CtxSetCurrent(context);
        if (result != {drv.success}) {{
            launch_mutex.unlock();
            return result;
        }}
    }}

    try {{
        auto found = context_states.find(context);

        if (found == context_states.end()) {{
{resets_and_loads}

            State state{{}};
{stores}
            context_states.emplace(context, state);
        }} else {{
{restores}
        }}
    }} catch (...) {{
        launch_mutex.unlock();
        return {drv.out_of_memory};
    }}

    return {drv.success};
}}

extern "C" void ninetoothed_triton_leave(void) {{
    launch_mutex.unlock();
}}
"""


def _compile_aot_library(compilation, source: Path, library: Path) -> None:
    _ensure_c_compiler()
    artifact = compilation.artifact
    kernel_name = f"{artifact.kernel_name}_kernel"
    signature = _compile_signature(compilation)
    contig_signature = _compile_contiguous_signature(compilation)
    signatures = (
        (signature, contig_signature)
        if contig_signature is not None and contig_signature != signature
        else (signature,)
    )
    grid = _compile_grid(compilation)
    num_warps, num_stages = _compile_schedule(compilation)
    library.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    TRITON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    environment["TRITON_CACHE_DIR"] = str(TRITON_CACHE_DIR)

    backend = _gpu_aot_backend()

    if backend in ("metax", "musa"):
        drv = MUSA if backend == "musa" else MACA

        with tempfile.TemporaryDirectory(dir=library.parent) as temporary_dir:
            temporary = Path(temporary_dir)
            compiled = temporary / "compiled"
            linked = temporary / "linked"
            headers, sources, kernel_names = _compile_driver_aot_sources(
                source,
                kernel_name,
                signatures,
                grid,
                num_warps,
                num_stages,
                compiled,
                linked,
            )
            context_guard = temporary / "ninetoothed_triton_context_guard.cpp"
            context_guard.write_text(
                _driver_context_guard_source(kernel_names, drv),
                encoding="utf-8",
            )

            if drv is MUSA:
                sdk = (
                    os.environ.get("MUSA_ROOT")
                    or os.environ.get("MUSA_HOME")
                    or os.environ.get("MUSA_PATH")
                    or "/usr/local/musa"
                )
                runtime = "-lmusa"
            else:
                sdk = os.environ.get("MACA_PATH", "/opt/maca")
                runtime = "-lmcruntime"

            output = temporary / library.name
            subprocess.run(
                [
                    "g++",
                    "-shared",
                    "-std=c++17",
                    "-fPIC",
                    "-pthread",
                    "-O3",
                    f"-I{sdk}/include",
                    *(str(path) for path in sources),
                    str(linked.with_suffix(".c")),
                    str(context_guard),
                    f"-L{sdk}/lib",
                    f"-Wl,-rpath,{sdk}/lib",
                    runtime,
                    "-o",
                    str(output),
                ],
                check=True,
            )
            os.replace(output, library)
            _write_cpp_sources(compilation, sources, linked, context_guard, library)
        return

    if _is_ascend_triton_backend():
        with tempfile.TemporaryDirectory(dir=library.parent) as temporary_dir:
            temporary = Path(temporary_dir)
            compiled = temporary / "compiled"
            linked = temporary / "linked"
            headers, sources, kernel_names = _compile_ascend_aot_sources(
                source,
                kernel_name,
                signatures,
                grid,
                num_warps,
                num_stages,
                compiled,
                linked,
            )
            context_guard = temporary / "ninetoothed_triton_context_guard.cpp"
            context_guard.write_text(
                _triton_context_guard_source_ascend(kernel_names),
                encoding="utf-8",
            )
            ascend_home = os.environ.get(
                "ASCEND_HOME_PATH",
                os.environ.get(
                    "ASCEND_TOOLKIT_HOME", "/usr/local/Ascend/ascend-toolkit/latest"
                ),
            )
            output = temporary / library.name
            subprocess.run(
                [
                    "g++",
                    "-shared",
                    "-std=c++17",
                    "-fPIC",
                    "-pthread",
                    "-O3",
                    f"-I{ascend_home}/include",
                    *(str(path) for path in sources),
                    str(linked.with_suffix(".cpp")),
                    str(context_guard),
                    f"-L{ascend_home}/lib64",
                    f"-Wl,-rpath,{ascend_home}/lib64",
                    "-lascendcl",
                    "-lruntime",
                    "-o",
                    str(output),
                ],
                check=True,
            )
            os.replace(output, library)
            _write_cpp_sources(compilation, sources, linked, context_guard, library)
        return

    with tempfile.TemporaryDirectory(dir=library.parent) as temporary_dir:
        temporary = Path(temporary_dir)
        compiled = temporary / "compiled"
        linked = temporary / "linked"

        for sig in signatures:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "triton.tools.compile",
                    str(source),
                    "--kernel-name",
                    kernel_name,
                    "--signature",
                    sig,
                    "--grid",
                    grid,
                    "--num-warps",
                    str(num_warps),
                    "--num-stages",
                    str(num_stages),
                    "--out-name",
                    kernel_name,
                    "--out-path",
                    str(compiled),
                ],
                check=True,
                env=environment,
            )

        headers = tuple(temporary.glob("compiled.*.h"))
        sources = tuple(temporary.glob("compiled.*.c"))

        if not headers or not sources:
            raise RuntimeError("Triton AOT compiler did not produce C artifacts.")

        kernel_names = _triton_aot_kernel_names(sources)
        context_guard = temporary / "ninetoothed_triton_context_guard.cu"
        context_guard.write_text(
            _triton_context_guard_source(kernel_names),
            encoding="utf-8",
        )

        subprocess.run(
            [
                sys.executable,
                "-m",
                "triton.tools.link",
                *(str(path) for path in headers),
                "--out",
                str(linked),
            ],
            check=True,
            env=environment,
        )
        output = temporary / library.name
        subprocess.run(
            [
                find_nvcc(),
                "-shared",
                "-std=c++17",
                "-Xcompiler",
                "-fPIC",
                "-Xcompiler",
                "-pthread",
                "-O3",
                *(str(path) for path in sources),
                str(linked.with_suffix(".c")),
                str(context_guard),
                "-lcuda",
                "-Xlinker",
                "-z",
                "-Xlinker",
                "defs",
                "-o",
                str(output),
            ],
            check=True,
        )
        os.replace(output, library)
        _write_cpp_sources(compilation, sources, linked, context_guard, library)


def _write_cpp_sources(compilation, sources, linked, context_guard, library):
    name = compilation.artifact.kernel_name
    enter = f"{name}_triton_enter"
    leave = f"{name}_triton_leave"

    if _is_ascend_triton_backend():
        files = {
            f"{name}.triton.{path.stem}.cpp": path.read_text(encoding="utf-8")
            for path in (*sources, linked.with_suffix(".cpp"))
        }
    else:
        header_inc = {"metax": MACA.header, "musa": MUSA.header}.get(
            _gpu_aot_backend(), "<cuda.h>"
        )
        files = {
            f"{name}.triton.{path.stem}.cpp": (
                f'#include <cstdlib>\n#include {header_inc}\nextern "C" {{\n'
                + path.read_text(encoding="utf-8")
                + "\n}\n"
            )
            for path in (*sources, linked.with_suffix(".c"))
        }

    guard = context_guard.read_text(encoding="utf-8")
    guard = guard.replace("ninetoothed_triton_enter", enter)
    guard = guard.replace("ninetoothed_triton_leave", leave)
    files[f"{name}.triton.launch.cpp"] = guard
    write_manifest(library.with_suffix(".sources.json"), files)


def _cpp_source_bundle(library):
    sources = read_manifest(library.with_suffix(".sources.json"))

    if not sources or not all(
        Path(name).name == name and isinstance(source, str)
        for name, source in sources.items()
    ):
        return None

    if not all(
        any(name.endswith(suffix) for name in sources)
        for suffix in (".triton.launch.cpp", ".triton.linked.cpp")
    ):
        return None
    return sources


def publish_cpp_sources(compilation, output_dir):
    """Publish standalone sources for a concrete Triton build variant."""
    from ninetoothed.backends.materializers.cpp import wrapper_source, write_header

    name = compilation.artifact.kernel_name
    library = (
        artifact_directory(compilation_cache_key(compilation)) / f"{name}.triton.so"
    )
    output_dir = Path(output_dir)
    sources = _cpp_source_bundle(library)

    if sources is None:
        raise RuntimeError("Triton AOT artifact is missing its C++ sources.")

    sources = dict(sources)
    sources[f"{name}.triton.launch.cpp"] += wrapper_source(
        compilation, f"{name}_triton_enter", f"{name}_triton_leave"
    )
    write_header(output_dir)

    for filename, source in sources.items():
        atomic_write_bytes(output_dir / filename, source.encode("utf-8"))


def _triton_aot_kernel_names(sources: tuple[Path, ...]) -> tuple[str, ...]:
    """Return low-level kernels with matching module, function, and loader symbols."""
    if not sources:
        raise ValueError("Unsupported Triton AOT source format: no C sources found.")

    kernel_names = []

    for source in sources:
        text = source.read_text(encoding="utf-8")
        modules = _TRITON_MODULE_PATTERN.findall(text)
        functions = _TRITON_FUNCTION_PATTERN.findall(text)
        loaders = _TRITON_LOADER_PATTERN.findall(text)
        module_names = set(modules)

        if (
            not modules
            or len(modules) != len(module_names)
            or len(functions) != len(set(functions))
            or len(loaders) != len(set(loaders))
            or module_names != set(functions)
            or module_names != set(loaders)
        ):
            raise ValueError(
                f"Unsupported Triton AOT source format in `{source}`: expected "
                "one matching `CUmodule`, `CUfunction`, and `load_*` symbol per "
                "low-level kernel."
            )

        kernel_names.extend(modules)

    if len(kernel_names) != len(set(kernel_names)):
        raise ValueError(
            "Unsupported Triton AOT source format: duplicate low-level kernel symbols."
        )
    return tuple(kernel_names)


def _triton_context_guard_source(kernel_names: tuple[str, ...]) -> str:
    """Generate the CUDA-context guard linked beside Triton's AOT launchers."""
    declarations = "\n".join(
        (
            f'extern "C" CUmodule {name}_mod;\n'
            f'extern "C" CUfunction {name}_func;\n'
            f'extern "C" void load_{name}(void);'
        )
        for name in kernel_names
    )
    resets_and_loads = "\n".join(
        (
            f"        {name}_mod = nullptr;\n"
            f"        {name}_func = nullptr;\n"
            f"        load_{name}();\n"
            f"        if ({name}_mod == nullptr || {name}_func == nullptr) {{\n"
            "            launch_mutex.unlock();\n"
            "            return CUDA_ERROR_INVALID_HANDLE;\n"
            "        }"
        )
        for name in kernel_names
    )
    stores = "\n".join(
        (
            f"        state.modules[{index}] = {name}_mod;\n"
            f"        state.functions[{index}] = {name}_func;"
        )
        for index, name in enumerate(kernel_names)
    )
    restores = "\n".join(
        (
            f"        {name}_mod = found->second.modules[{index}];\n"
            f"        {name}_func = found->second.functions[{index}];"
        )
        for index, name in enumerate(kernel_names)
    )

    return f"""#include <array>
#include <cuda.h>
#include <mutex>
#include <unordered_map>

{declarations}

namespace {{
struct State {{
    std::array<CUmodule, {len(kernel_names)}> modules{{}};
    std::array<CUfunction, {len(kernel_names)}> functions{{}};
}};

std::mutex launch_mutex;
std::unordered_map<CUcontext, State> context_states;
}}

extern "C" CUresult ninetoothed_triton_enter(void) {{
    launch_mutex.lock();

    CUcontext context = nullptr;
    CUresult result = cuCtxGetCurrent(&context);

    if (result != CUDA_SUCCESS) {{
        launch_mutex.unlock();
        return result;
    }}

    if (context == nullptr) {{
        launch_mutex.unlock();
        return CUDA_ERROR_INVALID_CONTEXT;
    }}

    try {{
        auto found = context_states.find(context);

        if (found == context_states.end()) {{
{resets_and_loads}

            State state{{}};
{stores}
            context_states.emplace(context, state);
        }} else {{
{restores}
        }}
    }} catch (...) {{
        launch_mutex.unlock();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }}

    return CUDA_SUCCESS;
}}

extern "C" void ninetoothed_triton_leave(void) {{
    launch_mutex.unlock();
}}
"""


def _compile_signature(compilation, *, contiguous_hints: bool = False) -> str:
    specs = {spec.name: spec for spec in compilation.kernel.tensors}
    values = []
    # The generated launcher checks every hint and falls back for unaligned views.
    aligned_rows = (
        contiguous_hints
        and compilation.kernel.compiler_options.get("backend_options", {}).get(
            "vectorize_rows"
        )
        and compilation.artifact.metadata.get("program_mode", {}).get("block")
    )

    for binding in compilation.launch_abi.kernel_args:
        if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}:
            suffix = ":16" if contiguous_hints else ""
            values.append(f"*{_triton_dtype(specs[binding.source].dtype)}{suffix}")
        elif binding.kind == "scalar":
            values.append(_triton_scalar_dtype(specs[binding.source].dtype))
        elif binding.kind in {"constexpr", "meta"}:
            if binding.value is None:
                raise ValueError(f"Triton AOT requires a value for `{binding.name}`.")

            values.append(str(binding.value))
        elif (
            contiguous_hints
            and binding.kind == "stride"
            and binding.source in specs
            and specs[binding.source].ndim >= 1
            and binding.dim == specs[binding.source].ndim - 1
        ):
            values.append("i64:1")
        elif (
            aligned_rows
            and binding.source in specs
            and specs[binding.source].ndim == 2
            and (binding.kind, binding.dim) in (("shape", 1), ("stride", 0))
        ):
            values.append("i64:16")
        else:
            values.append("i64")

    private_meta = _private_meta_values(compilation)
    values.extend(
        str(private_meta[name])
        for name in dict(compilation.artifact.metadata.get("layout_transfer", {})).get(
            "private_meta_parameters", ()
        )
    )
    values.append(str(_compile_block(compilation)))

    return ",".join(values)


def _compile_contiguous_signature(compilation) -> str | None:
    specs = {spec.name: spec for spec in compilation.kernel.tensors}
    has_inner_stride = any(
        binding.kind == "stride"
        and binding.source in specs
        and specs[binding.source].ndim >= 1
        and binding.dim == specs[binding.source].ndim - 1
        for binding in compilation.launch_abi.kernel_args
    )

    if not has_inner_stride:
        return None
    return _compile_signature(compilation, contiguous_hints=True)


def _triton_dtype(dtype) -> str:
    name = normalize_dtype(str(dtype))
    aliases = {
        "float16": "fp16",
        "bfloat16": "bf16",
        "float32": "fp32",
        "float64": "fp64",
        "bool": "i1",
    }

    if name in aliases:
        return aliases[name]

    if name.startswith(("int", "uint")):
        prefix = "i" if name.startswith("int") else "u"

        return prefix + "".join(character for character in name if character.isdigit())

    raise TypeError(f"Unsupported Triton AOT dtype: {dtype!r}.")


def _triton_scalar_dtype(dtype) -> str:
    name = normalize_dtype(str(dtype))

    if name in {
        "float16",
        "bfloat16",
        "float32",
        "float64",
    }:
        return "fp64"
    return _triton_dtype(dtype)


def _compile_block(compilation) -> int:
    mode = dict(compilation.artifact.metadata.get("program_mode", {}))
    reduction = dict(
        compilation.artifact.metadata.get("ssa_schedule", {}).get("reduction", {})
    )

    if mode.get("block") or mode.get("scalar"):
        return 1

    if mode.get("vector"):
        total = (
            _constant_reduction_extent(compilation, reduction)
            if reduction.get("mode") == "row-vector"
            else _constant_grid_total(compilation)
        )
        block = 1 << max(0, (total - 1).bit_length())
        limit = compilation.artifact.metadata.get("vector_numel_limit")

        if limit is not None and block > limit:
            raise ValueError(
                f"Triton row-vector reduction extent {total} requires "
                f"BLOCK={block}, exceeding the backend tensor numel limit "
                f"{limit}; hierarchical reduction is not implemented."
            )
        return block
    return 256


def _constant_reduction_extent(compilation, reduction) -> int:
    expression = replace_symbols(
        str(reduction["extent"]),
        {
            binding.name: str(binding.value)
            for binding in compilation.launch_abi.kernel_args
            if binding.kind in {"meta", "constexpr"} and binding.value is not None
        },
    )

    try:
        import sympy

        value = sympy.sympify(expression)

        if value.free_symbols:
            raise ValueError
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Triton AOT row-vector reductions require a statically "
            "specialized reduction extent."
        ) from exc


def _constant_grid_total(compilation) -> int:
    expression = _specialized_grid_total(compilation)

    try:
        import sympy

        value = sympy.sympify(expression)

        if value.free_symbols:
            raise ValueError
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Triton AOT vector programs require a statically specialized domain."
        ) from exc


def _compile_grid(compilation) -> str:
    total = _specialized_grid_total(compilation).replace("//", "/")
    mode = dict(compilation.artifact.metadata.get("program_mode", {}))

    if not any(mode.get(name) for name in ("block", "scalar", "vector")):
        block = _compile_block(compilation)
        total = f"((({total}) + {block - 1}) / {block})"
    return f"{total},1,1"


def _specialized_grid_total(compilation) -> str:
    expression = compilation.launch_plan.grid[0].render()
    replacements = {
        binding.name: str(binding.value)
        for binding in compilation.launch_abi.kernel_args
        if binding.kind in {"meta", "constexpr"} and binding.value is not None
    }
    replacements.update(
        {
            f"_ninetoothed_{name.lower()}": str(value)
            for name, value in _private_meta_values(compilation).items()
        }
    )

    return replace_symbols(expression, replacements)


def _private_meta_values(compilation) -> dict[str, int]:
    candidates = tuple(compilation.launch_plan.tuning_candidates)

    if not candidates:
        return {}

    return {
        str(name): int(value)
        for name, value in dict(
            candidates[0].get("private_meta_parameters", {})
        ).items()
    }


def _compile_schedule(compilation) -> tuple[int, int]:
    schedule = dict(compilation.artifact.metadata.get("ssa_schedule", {}))
    candidates = tuple(compilation.launch_plan.tuning_candidates)
    selected = dict(candidates[0]) if candidates else {}
    warps = (
        compilation.request.num_warps
        or selected.get("num_warps")
        or schedule.get("num_warps")
        or 4
    )
    stages = (
        compilation.request.num_stages
        or selected.get("num_stages")
        or schedule.get("num_stages")
        or 3
    )

    if isinstance(warps, tuple):
        warps = warps[0]

    if isinstance(stages, tuple):
        stages = stages[0]
    return int(warps), int(stages)


def _aot_wrapper(
    function,
    enter,
    leave,
    abi,
    tensor_specs,
    *,
    validate_bindings=None,
):
    from ninetoothed.compiler.runtime import (
        KernelLaunchError,
        _bound_values,
        _empty_launch,
        _first_output,
        _public_values,
    )

    specs = {spec.name: spec for spec in tensor_specs}
    runtime_bindings = tuple(
        binding
        for binding in abi.kernel_args
        if binding.kind not in {"constexpr", "meta"}
    )
    function.argtypes = [
        ctypes.c_void_p,
        *(_triton_aot_ctype(binding, specs) for binding in runtime_bindings),
    ]

    def launch(*args, **kwargs):
        import torch

        public = _public_values(abi, args, kwargs, specs=tensor_specs)
        _validate_aot_constants(abi, public)

        if validate_bindings is not None:
            validate_bindings(public)

        if _empty_launch(abi, public):
            return _first_output(abi, public)

        runtime_abi = replace(
            abi,
            kernel_args=runtime_bindings,
        )
        values, keepalive = _bound_values(
            runtime_abi,
            public,
            scalar_mode="cuda",
            specs=specs,
            cuda_scalar=_triton_aot_scalar,
        )
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        enter_result = enter()

        if enter_result != 0:
            raise KernelLaunchError(enter_result)

        try:
            result = function(stream, *values)
        finally:
            leave()

        del keepalive

        if result != 0:
            raise KernelLaunchError(result)
        return _first_output(abi, public)

    return launch


def _triton_aot_scalar(value, dtype):
    name = normalize_dtype(str(dtype))

    if hasattr(value, "item"):
        value = value.item()

    if name in {"float16", "bfloat16", "float32", "float64"}:
        return ctypes.c_double(float(value))

    ctype = {
        "bool": ctypes.c_int8,
        "int8": ctypes.c_int8,
        "uint8": ctypes.c_uint8,
        "int16": ctypes.c_int16,
        "uint16": ctypes.c_uint16,
        "int32": ctypes.c_int32,
        "uint32": ctypes.c_uint32,
        "int64": ctypes.c_int64,
        "uint64": ctypes.c_uint64,
    }.get(name)

    if ctype is None:
        raise TypeError(f"Unsupported Triton AOT scalar dtype: {dtype!r}.")
    return ctype(value)


def _triton_aot_ctype(binding, specs):
    if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}:
        return ctypes.c_void_p

    if binding.kind == "scalar":
        name = normalize_dtype(str(specs[binding.source].dtype))

        if name in {"float16", "bfloat16", "float32", "float64"}:
            return ctypes.c_double

        ctype = {
            "bool": ctypes.c_int8,
            "int8": ctypes.c_int8,
            "uint8": ctypes.c_uint8,
            "int16": ctypes.c_int16,
            "uint16": ctypes.c_uint16,
            "int32": ctypes.c_int32,
            "uint32": ctypes.c_uint32,
            "int64": ctypes.c_int64,
            "uint64": ctypes.c_uint64,
        }.get(name)

        if ctype is None:
            raise TypeError(f"Unsupported Triton AOT scalar dtype: {name!r}.")
        return ctype
    return ctypes.c_int64


def _validate_aot_constants(abi, public) -> None:
    for binding in abi.kernel_args:
        if binding.kind not in {"constexpr", "meta"} or binding.value is None:
            continue

        if binding.source not in public:
            continue

        actual = public[binding.source]

        if hasattr(actual, "item"):
            actual = actual.item()

        if actual != binding.value:
            raise ValueError(
                f"Kernel argument `{binding.source}` is specialized to "
                f"{binding.value!r}, but received {actual!r}."
            )


__all__ = ["TritonMaterializer"]
