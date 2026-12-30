"""
Magma — rocBLAS FP16 WMMA Tensor Core Acceleration (RDNA3 gfx1100)

Uses rocblas_hgemm backed by AMD's pre-tuned TensileLibrary_lazy_gfx1100.dat
(measured up to 58.8 TFLOPS FP16 on RX 7900 XTX) for batched prompt prefill.
"""

from __future__ import annotations

import ctypes
import os
from ctypes import POINTER, byref, c_int, c_uint16, c_void_p
from typing import Optional

from magma.runtime import AmdRuntime

ROCBLAS_OP_NONE = 111
ROCBLAS_OP_TRANSPOSE = 112

_ALPHA_1_F16 = c_uint16(0x3C00)  # 1.0 in IEEE fp16
_BETA_0_F16 = c_uint16(0x0000)   # 0.0 in IEEE fp16
_BETA_1_F16 = c_uint16(0x3C00)   # 1.0 in IEEE fp16


class RocBlas:
    """Thin zero-dependency wrapper over AMD rocblas.dll for FP16 WMMA GEMM."""

    def __init__(self, rt: AmdRuntime):
        self.rt = rt
        vendor = os.path.dirname(rt.hip_path)
        tensile_dir = os.path.join(vendor, "rocblas", "library")
        if os.path.isdir(tensile_dir):
            os.environ.setdefault("ROCBLAS_TENSILE_LIBPATH", tensile_dir)
            os.environ.setdefault("HIPBLASLT_TENSILE_LIBPATH", tensile_dir)
        dll_path = os.path.join(vendor, "rocblas.dll")
        if not os.path.isfile(dll_path):
            raise RuntimeError(f"rocblas.dll not found at {dll_path}")
        self.lib = ctypes.WinDLL(dll_path)
        self.lib.rocblas_create_handle.argtypes = [POINTER(c_void_p)]
        self.lib.rocblas_destroy_handle.argtypes = [c_void_p]
        self.lib.rocblas_set_stream.argtypes = [c_void_p, c_void_p]
        self.lib.rocblas_hgemm.argtypes = [
            c_void_p, c_int, c_int, c_int, c_int, c_int,
            c_void_p, c_void_p, c_int, c_void_p, c_int,
            c_void_p, c_void_p, c_int,
        ]
        self.handle = c_void_p()
        rc = self.lib.rocblas_create_handle(byref(self.handle))
        if rc != 0:
            raise RuntimeError(f"rocblas_create_handle failed: {rc}")
        rc = self.lib.rocblas_set_stream(self.handle, rt.stream)
        if rc != 0:
            self.lib.rocblas_destroy_handle(self.handle)
            raise RuntimeError(f"rocblas_set_stream failed: {rc}")

    def hgemm_nt(
        self,
        W_f16: c_void_p,
        X_f16: c_void_p,
        Y_f16: c_void_p,
        N: int,
        M: int,
        K: int,
        accumulate: bool = False,
    ) -> None:
        """
        Compute row-major Y[M, N] = X[M, K] @ W[N, K]^T  (optional += if accumulate=True).

        In column-major view (rocBLAS):
          W_cm is [K, N], X_cm is [K, M], Y_cm is [N, M]
          => Y_cm(N, M) = W_cm^T(N, K) @ X_cm(K, M)
        """
        beta = _BETA_1_F16 if accumulate else _BETA_0_F16
        rc = self.lib.rocblas_hgemm(
            self.handle,
            ROCBLAS_OP_TRANSPOSE,
            ROCBLAS_OP_NONE,
            N, M, K,
            byref(_ALPHA_1_F16),
            W_f16, K,
            X_f16, K,
            byref(beta),
            Y_f16, N,
        )
        if rc != 0:
            raise RuntimeError(f"rocblas_hgemm({N},{M},{K}) failed: rc={rc}")

    def close(self) -> None:
        if getattr(self, "handle", None) and self.handle.value:
            self.lib.rocblas_destroy_handle(self.handle)
            self.handle = c_void_p(0)


def try_create_rocblas(rt: AmdRuntime) -> Optional[RocBlas]:
    try:
        return RocBlas(rt)
    except Exception:
        return None
