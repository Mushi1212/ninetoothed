"""Driver ABI shared by the Triton AOT emitters and C++ wrappers."""

import os
from dataclasses import dataclass


def triton_backend():
    """Honor an explicit cross-compilation target even without an active device."""
    spec = os.environ.get("NINETOOTHED_TRITON_TARGET", "").strip()

    if spec:
        return spec.partition(":")[0]

    try:
        from triton.runtime.driver import driver

        return driver.active.get_current_target().backend
    except Exception:
        return None


@dataclass(frozen=True)
class DriverABI:
    """Names used by the module loader, kernel launcher and context guard."""

    header: str
    stream: str
    devptr: str
    result: str
    success: str
    invalid: str
    context: str
    module: str
    function: str
    prefix: str
    launch: str
    get_device: str
    error_string: str
    invalid_handle: str
    out_of_memory: str
    binary: str
    label: str


MACA = DriverABI(
    header="<mcr/mc_runtime.h>",
    stream="mcStream_t",
    devptr="mcDeviceptr_t",
    result="mcError_t",
    success="mcSuccess",
    invalid="mcErrorInvalidValue",
    context="MCcontext",
    module="mcModule_t",
    function="mcFunction_t",
    prefix="mc",
    launch="mcModuleLaunchKernel",
    get_device="mcGetDevice(&dev)",
    error_string="const char *str = mcGetErrorString(code);",
    invalid_handle="mcErrorInvalidResourceHandle",
    out_of_memory="mcErrorMemoryAllocation",
    binary="mcfatbin",
    label="MACA",
)
MUSA = DriverABI(
    header="<musa.h>",
    stream="MUstream",
    devptr="MUdeviceptr",
    result="MUresult",
    success="MUSA_SUCCESS",
    invalid="MUSA_ERROR_INVALID_VALUE",
    context="MUcontext",
    module="MUmodule",
    function="MUfunction",
    prefix="mu",
    launch="muLaunchKernel",
    get_device="muDeviceGet(&dev, 0)",
    error_string="const char *str = nullptr; muGetErrorString(code, &str);",
    invalid_handle="MUSA_ERROR_INVALID_HANDLE",
    out_of_memory="MUSA_ERROR_OUT_OF_MEMORY",
    binary="mubin",
    label="MUSA",
)
