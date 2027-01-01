"""Check the opt-in Triton row schedule and its guarded AOT specialization."""

import pytest

from ninetoothed import Tensor, float32
from ninetoothed.backends.materializers.triton import (
    _compile_contiguous_signature,
    _compile_signature,
)
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest


def _arrange(x, bias, out):
    return (
        x.tile((1, 256)),
        bias.expand((x.shape[0], -1)).tile((1, 256)),
        out.tile((1, 256)),
    )


def _add(x, bias, out):
    out = x + bias  # noqa: F841


@pytest.mark.parametrize("enabled", [False, True])
def test_pointwise_row_schedule_and_alignment(enabled):
    compilation = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=_arrange,
            application=_add,
            tensors=tuple(Tensor(2, dtype=float32) for _ in range(3)),
            backend="triton",
            num_warps=1,
            max_num_configs=1,
            backend_options={"vectorize_rows": enabled},
        )
    )
    assert compilation.artifact.metadata["program_mode"]["block"] is enabled
    fallback = _compile_signature(compilation)
    assert ":" not in fallback
    specialized = _compile_contiguous_signature(compilation).split(",")

    for arg, ty in zip(compilation.launch_abi.kernel_args, specialized, strict=False):
        if arg.kind == "stride" and arg.dim == 1:
            assert ty == "i64:1"
        elif arg.kind in ("stride", "shape"):
            aligned = (arg.kind, arg.dim) in (("stride", 0), ("shape", 1))
            assert ty == ("i64:16" if enabled and aligned else "i64")
