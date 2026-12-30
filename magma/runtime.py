"""
Magma — Native AMD RDNA3/RDNA4 Runtime (COMGR 3.0 + HIP 7)

Zero-dependency GPU runtime that compiles OpenCL C kernels with AMDGPU
intrinsics straight to native ET_DYN HSACO machine code via amd_comgr_3.dll
and executes them directly on AMD GPUs via amdhip64_7.dll (including HIP
Graph capture for near-zero CPU decode launch overhead).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import time
from ctypes import (
    POINTER,
    byref,
    c_bool,
    c_char,
    c_char_p,
    c_float,
    c_int,
    c_size_t,
    c_uint32,
    c_uint64,
    c_void_p,
)
from pathlib import Path
from typing import Any, Optional, Sequence

# COMGR 3.0 verified enum constants
AMD_COMGR_DATA_KIND_SOURCE = 1
AMD_COMGR_DATA_KIND_INCLUDE = 2
AMD_COMGR_DATA_KIND_DIAGNOSTIC = 4
AMD_COMGR_DATA_KIND_LOG = 5
AMD_COMGR_DATA_KIND_BC = 6
AMD_COMGR_DATA_KIND_RELOCATABLE = 7
AMD_COMGR_DATA_KIND_EXECUTABLE = 8

AMD_COMGR_LANGUAGE_OPENCL_1_2 = 1
AMD_COMGR_LANGUAGE_OPENCL_2_0 = 2

AMD_COMGR_ACTION_COMPILE_SOURCE_TO_BC = 2
AMD_COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE = 4
AMD_COMGR_ACTION_CODEGEN_BC_TO_ASSEMBLY = 5
AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE = 7

# HIP memcpy kinds
HIP_MEMCPY_HOST_TO_DEVICE = 1
HIP_MEMCPY_DEVICE_TO_HOST = 2
HIP_MEMCPY_DEVICE_TO_DEVICE = 3

# HIP stream capture modes
HIP_STREAM_CAPTURE_MODE_GLOBAL = 0
HIP_STREAM_CAPTURE_MODE_RELAXED = 2

DEFAULT_CACHE_DIR = Path(os.environ.get("MAGMA_CACHE_DIR") or
                         Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Magma" / "cache")

_VENDOR_CANDIDATES = [
    str(Path.home() / ".lmstudio" / "extensions" / "backends" / "vendor" / "win-llama-rocm-vendor-v6" / "bin"),
    r"C:\Program Files\AMD\ROCm\7.1\bin",
    r"C:\Program Files\AMD\ROCm\7.0\bin",
    r"C:\Program Files\AMD\ROCm\6.4\bin",
    r"C:\Windows\System32",
]


def _find_dll_pair() -> tuple[str, str, Optional[str]]:
    """Locate amdhip64_7.dll (or _6) and amd_comgr_3.dll (or _2)."""
    override = os.environ.get("MAGMA_ROCM_BIN")
    # Load both DLLs from the same distribution. A bad explicit override
    # should surface immediately instead of picking a different runtime.
    for folder in ([override] if override else _VENDOR_CANDIDATES):
        directory = Path(folder).expanduser().resolve()
        for hip, comgr in (("amdhip64_7.dll", "amd_comgr_3.dll"),
                           ("amdhip64_6.dll", "amd_comgr_2.dll")):
            if (directory / hip).is_file() and (directory / comgr).is_file():
                return str(directory / hip), str(directory / comgr), str(directory)
    raise RuntimeError("Set MAGMA_ROCM_BIN to the AMD runtime folder containing matching HIP and COMGR DLLs.")


class HipError(RuntimeError):
    pass


class ComgrError(RuntimeError):
    pass


def _check_hip(rc: int, what: str) -> None:
    if rc != 0:
        raise HipError(f"HIP error {rc} in {what}")


def _check_comgr(rc: int, what: str) -> None:
    if rc != 0:
        raise ComgrError(f"COMGR error {rc} in {what}")


class Kernel:
    """Handle to a compiled native AMDGPU kernel function."""

    def __init__(self, runtime: "AmdRuntime", name: str, fn_ptr: c_void_p):
        self.rt = runtime
        self.name = name
        self.fn = fn_ptr

    def launch(
        self,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: Sequence[Any],
        shared_mem: int = 0,
        stream: Optional[c_void_p] = None,
    ) -> None:
        n = len(args)
        arr = (c_void_p * n)()
        for i, a in enumerate(args):
            arr[i] = ctypes.addressof(a)
        _check_hip(
            self.rt.hip.hipModuleLaunchKernel(
                self.fn,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem,
                stream,
                arr,
                None,
            ),
            f"launch({self.name})",
        )


class DeviceBuffer:
    """Managed GPU VRAM allocation (hipMalloc / hipFree)."""

    __slots__ = ("rt", "ptr", "nbytes", "_freed")

    def __init__(self, rt: "AmdRuntime", ptr: c_void_p, nbytes: int):
        self.rt = rt
        self.ptr = ptr
        self.nbytes = nbytes
        self._freed = False

    def copy_from_host(self, data: Any, nbytes: Optional[int] = None, offset: int = 0) -> None:
        chunk_sz = 32 * 1024 * 1024
        if isinstance(data, memoryview) and data.nbytes > chunk_sz:
            nb = data.nbytes if nbytes is None else nbytes
            pos = 0
            base = self.ptr.value or 0
            while pos < nb:
                cur = min(chunk_sz, nb - pos)
                buf = (ctypes.c_char * cur).from_buffer_copy(data[pos : pos + cur])
                _check_hip(
                    self.rt.hip.hipMemcpy(c_void_p(base + offset + pos), c_void_p(ctypes.addressof(buf)), c_size_t(cur), HIP_MEMCPY_HOST_TO_DEVICE),
                    "hipMemcpy H2D",
                )
                pos += cur
            return
        if isinstance(data, (bytes, bytearray)):
            nb = len(data) if nbytes is None else nbytes
            buf = (ctypes.c_char * nb).from_buffer_copy(data) if isinstance(data, bytes) else (ctypes.c_char * nb).from_buffer(data)
            src = ctypes.addressof(buf)
        elif isinstance(data, memoryview):
            nb = data.nbytes if nbytes is None else nbytes
            if data.readonly:
                buf = (ctypes.c_char * nb).from_buffer_copy(data)
            else:
                buf = (ctypes.c_char * nb).from_buffer(data)
            src = ctypes.addressof(buf)
        else:
            nb = ctypes.sizeof(data) if nbytes is None else nbytes
            src = ctypes.addressof(data)
        dst = c_void_p((self.ptr.value or 0) + offset)
        _check_hip(
            self.rt.hip.hipMemcpy(dst, c_void_p(src), c_size_t(nb), HIP_MEMCPY_HOST_TO_DEVICE),
            "hipMemcpy H2D",
        )

    def copy_from_host_async(self, c_obj: Any, stream: c_void_p, nbytes: Optional[int] = None, offset: int = 0) -> None:
        nb = ctypes.sizeof(c_obj) if nbytes is None else nbytes
        dst = c_void_p((self.ptr.value or 0) + offset)
        _check_hip(
            self.rt.hip.hipMemcpyAsync(dst, c_void_p(ctypes.addressof(c_obj)), c_size_t(nb), HIP_MEMCPY_HOST_TO_DEVICE, stream),
            "hipMemcpyAsync H2D",
        )

    def copy_to_host(self, dst_obj: Any, nbytes: Optional[int] = None, offset: int = 0) -> None:
        nb = ctypes.sizeof(dst_obj) if nbytes is None else nbytes
        src = c_void_p((self.ptr.value or 0) + offset)
        _check_hip(
            self.rt.hip.hipMemcpy(c_void_p(ctypes.addressof(dst_obj)), src, c_size_t(nb), HIP_MEMCPY_DEVICE_TO_HOST),
            "hipMemcpy D2H",
        )

    def copy_to_host_bytes(self, nbytes: Optional[int] = None, offset: int = 0) -> bytes:
        nb = self.nbytes - offset if nbytes is None else nbytes
        buf = (ctypes.c_char * nb)()
        self.copy_to_host(buf, nb, offset)
        return buf.raw

    def zero(self) -> None:
        if self.nbytes % 4 == 0:
            _check_hip(
                self.rt.hip.hipMemsetD32(self.ptr, 0, c_size_t(self.nbytes // 4)),
                "hipMemsetD32",
            )
        else:
            _check_hip(
                self.rt.hip.hipMemset(self.ptr, 0, c_size_t(self.nbytes)),
                "hipMemset",
            )

    def view(self, offset_bytes: int) -> c_void_p:
        return c_void_p((self.ptr.value or 0) + offset_bytes)

    def free(self) -> None:
        if not self._freed and self.ptr.value:
            self._freed = True
            self.rt.hip.hipFree(self.ptr)
            self.rt.allocated_bytes -= self.nbytes
            self.ptr = c_void_p(0)

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass


class AmdRuntime:
    """Native AMD HIP 7 + COMGR 3.0 GPU execution & kernel compilation runtime."""

    def __init__(self, device_id: int = 0, cache_dir: Optional[Path] = None):
        if os.name != "nt":
            raise RuntimeError("Magma GPU inference requires 64-bit Windows and AMD HIP.")
        hip_path, comgr_path, vendor_dir = _find_dll_pair()
        self._dll_dir = os.add_dll_directory(vendor_dir)

        self.hip = ctypes.WinDLL(hip_path)
        self.comgr = ctypes.WinDLL(comgr_path)
        self.hip_path = hip_path
        self.comgr_path = comgr_path
        self.device_id = device_id
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.allocated_bytes = 0
        self._modules: list[c_void_p] = []

        self._bind_comgr()
        self._bind_hip()

        _check_hip(self.hip.hipInit(0), "hipInit")
        count = c_int(0)
        _check_hip(self.hip.hipGetDeviceCount(byref(count)), "hipGetDeviceCount")
        if count.value <= device_id:
            raise HipError(f"Requested AMD GPU {device_id}, found {count.value}")
        _check_hip(self.hip.hipSetDevice(device_id), "hipSetDevice")

        # Probe device properties (name, gfx arch, memory)
        prop = (ctypes.c_byte * 4096)()
        _check_hip(self.hip.hipGetDevicePropertiesR0600(prop, device_id), "hipGetDevicePropertiesR0600")
        raw = bytes(prop)
        self.device_name = raw[:256].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        archs = re.findall(rb"gfx\d+[a-z0-9]*", raw)
        self.arch = archs[0].decode("ascii") if archs else "gfx1100"
        self.isa_name = f"amdgcn-amd-amdhsa--{self.arch}".encode("ascii")

        free_b, total_b = c_size_t(0), c_size_t(0)
        _check_hip(self.hip.hipMemGetInfo(byref(free_b), byref(total_b)), "hipMemGetInfo")
        self.total_vram_bytes = int(total_b.value)

        # Create dedicated compute stream
        self.stream = c_void_p()
        _check_hip(self.hip.hipStreamCreate(byref(self.stream)), "hipStreamCreate")

        # Detect wave size (RDNA3/4 = 32)
        self.is_rdna = self.arch.startswith(("gfx10", "gfx11", "gfx12"))
        self.wave_size = 32 if self.is_rdna else 64

    def _bind_comgr(self) -> None:
        h = c_uint64
        c = self.comgr
        c.amd_comgr_create_data_set.argtypes = [POINTER(h)]
        c.amd_comgr_destroy_data_set.argtypes = [h]
        c.amd_comgr_create_data.argtypes = [c_uint32, POINTER(h)]
        c.amd_comgr_release_data.argtypes = [h]
        c.amd_comgr_set_data.argtypes = [h, c_size_t, c_char_p]
        c.amd_comgr_set_data_name.argtypes = [h, c_char_p]
        c.amd_comgr_data_set_add.argtypes = [h, h]
        c.amd_comgr_create_action_info.argtypes = [POINTER(h)]
        c.amd_comgr_destroy_action_info.argtypes = [h]
        c.amd_comgr_action_info_set_isa_name.argtypes = [h, c_char_p]
        c.amd_comgr_action_info_set_language.argtypes = [h, c_uint32]
        c.amd_comgr_action_info_set_option_list.argtypes = [h, POINTER(c_char_p), c_size_t]
        c.amd_comgr_action_info_set_logging.argtypes = [h, c_bool]
        c.amd_comgr_do_action.argtypes = [c_uint32, h, h, h]
        c.amd_comgr_action_data_count.argtypes = [h, c_uint32, POINTER(c_size_t)]
        c.amd_comgr_action_data_get_data.argtypes = [h, c_uint32, c_size_t, POINTER(h)]
        c.amd_comgr_get_data.argtypes = [h, POINTER(c_size_t), c_void_p]

    def _bind_hip(self) -> None:
        h = self.hip
        h.hipInit.argtypes = [c_uint32]
        h.hipGetDeviceCount.argtypes = [POINTER(c_int)]
        h.hipSetDevice.argtypes = [c_int]
        h.hipGetDevicePropertiesR0600.argtypes = [c_void_p, c_int]
        h.hipMemGetInfo.argtypes = [POINTER(c_size_t), POINTER(c_size_t)]
        h.hipMalloc.argtypes = [POINTER(c_void_p), c_size_t]
        h.hipFree.argtypes = [c_void_p]
        h.hipHostMalloc.argtypes = [POINTER(c_void_p), c_size_t, c_uint32]
        h.hipHostFree.argtypes = [c_void_p]
        h.hipMemcpy.argtypes = [c_void_p, c_void_p, c_size_t, c_uint32]
        h.hipMemcpyAsync.argtypes = [c_void_p, c_void_p, c_size_t, c_uint32, c_void_p]
        h.hipMemset.argtypes = [c_void_p, c_int, c_size_t]
        h.hipMemsetD32.argtypes = [c_void_p, c_uint32, c_size_t]
        h.hipModuleLoadData.argtypes = [POINTER(c_void_p), c_void_p]
        h.hipModuleUnload.argtypes = [c_void_p]
        h.hipModuleGetFunction.argtypes = [POINTER(c_void_p), c_void_p, c_char_p]
        h.hipModuleLaunchKernel.argtypes = [
            c_void_p,
            c_uint32, c_uint32, c_uint32,
            c_uint32, c_uint32, c_uint32,
            c_uint32, c_void_p,
            POINTER(c_void_p), c_void_p,
        ]
        h.hipStreamCreate.argtypes = [POINTER(c_void_p)]
        h.hipStreamDestroy.argtypes = [c_void_p]
        h.hipStreamSynchronize.argtypes = [c_void_p]
        h.hipDeviceSynchronize.argtypes = []
        h.hipEventCreate.argtypes = [POINTER(c_void_p)]
        h.hipEventDestroy.argtypes = [c_void_p]
        h.hipEventRecord.argtypes = [c_void_p, c_void_p]
        h.hipEventSynchronize.argtypes = [c_void_p]
        h.hipEventElapsedTime.argtypes = [POINTER(c_float), c_void_p, c_void_p]
        # HIP Graph API
        h.hipStreamBeginCapture.argtypes = [c_void_p, c_uint32]
        h.hipStreamEndCapture.argtypes = [c_void_p, POINTER(c_void_p)]
        h.hipGraphInstantiate.argtypes = [POINTER(c_void_p), c_void_p, c_void_p, c_void_p, c_size_t]
        h.hipGraphLaunch.argtypes = [c_void_p, c_void_p]
        h.hipGraphExecDestroy.argtypes = [c_void_p]
        h.hipGraphDestroy.argtypes = [c_void_p]

    def _comgr_get_data(self, ds: c_uint64, kind: int) -> bytes:
        cnt = c_size_t(0)
        if self.comgr.amd_comgr_action_data_count(ds, kind, byref(cnt)) != 0 or cnt.value == 0:
            return b""
        d = c_uint64(0)
        _check_comgr(self.comgr.amd_comgr_action_data_get_data(ds, kind, 0, byref(d)), "get_data")
        sz = c_size_t(0)
        _check_comgr(self.comgr.amd_comgr_get_data(d, byref(sz), None), "get_data_size")
        buf = (c_char * sz.value)()
        _check_comgr(self.comgr.amd_comgr_get_data(d, byref(sz), buf), "get_data_bytes")
        self.comgr.amd_comgr_release_data(d)
        return buf.raw

    def compile_hsaco(
        self,
        source: str,
        extra_opts: Sequence[str] = (),
        use_cache: bool = True,
        emit_asm: bool = False,
    ) -> tuple[bytes, str]:
        """Compile OpenCL C source to native AMDGPU ET_DYN HSACO binary."""
        opts_list = ["-O3", "-cl-fast-relaxed-math", "-cl-mad-enable", "-cl-no-signed-zeros"]
        opts_list.extend(extra_opts)
        src_bytes = source.encode("utf-8")

        digest = hashlib.sha256(
            self.isa_name + b"\x00" + "\x00".join(opts_list).encode("utf-8") + b"\x00" + src_bytes
        ).hexdigest()[:20]
        cache_path = self.cache_dir / f"{self.arch}_{digest}.hsaco"

        if use_cache and not emit_asm and cache_path.is_file():
            return cache_path.read_bytes(), ""

        h = c_uint64
        ds_src = h(0)
        ds_bc = h(0)
        ds_rel = h(0)
        ds_exe = h(0)
        ds_asm = h(0)
        info_bc = h(0)
        info_cg = h(0)

        try:
            _check_comgr(self.comgr.amd_comgr_create_data_set(byref(ds_src)), "create_ds_src")
            d_src = h(0)
            _check_comgr(self.comgr.amd_comgr_create_data(AMD_COMGR_DATA_KIND_SOURCE, byref(d_src)), "create_data_src")
            _check_comgr(self.comgr.amd_comgr_set_data(d_src, len(src_bytes), src_bytes), "set_data_src")
            _check_comgr(self.comgr.amd_comgr_set_data_name(d_src, b"magma.cl"), "set_data_name")
            _check_comgr(self.comgr.amd_comgr_data_set_add(ds_src, d_src), "add_src")
            self.comgr.amd_comgr_release_data(d_src)

            _check_comgr(self.comgr.amd_comgr_create_action_info(byref(info_bc)), "create_info_bc")
            _check_comgr(self.comgr.amd_comgr_action_info_set_isa_name(info_bc, self.isa_name), "set_isa_bc")
            _check_comgr(self.comgr.amd_comgr_action_info_set_language(info_bc, AMD_COMGR_LANGUAGE_OPENCL_2_0), "set_lang")
            _check_comgr(self.comgr.amd_comgr_action_info_set_logging(info_bc, True), "set_log_bc")
            c_opts = (c_char_p * len(opts_list))(*[o.encode("utf-8") for o in opts_list])
            _check_comgr(self.comgr.amd_comgr_action_info_set_option_list(info_bc, c_opts, len(opts_list)), "set_opts")

            _check_comgr(self.comgr.amd_comgr_create_data_set(byref(ds_bc)), "create_ds_bc")
            rc = self.comgr.amd_comgr_do_action(AMD_COMGR_ACTION_COMPILE_SOURCE_TO_BC, info_bc, ds_src, ds_bc)
            if rc != 0:
                log = (
                    self._comgr_get_data(ds_bc, AMD_COMGR_DATA_KIND_LOG)
                    + self._comgr_get_data(ds_bc, AMD_COMGR_DATA_KIND_DIAGNOSTIC)
                ).decode("utf-8", errors="replace")
                raise ComgrError(f"OpenCL->BC compile failed (rc={rc}):\n{log}")

            _check_comgr(self.comgr.amd_comgr_create_action_info(byref(info_cg)), "create_info_cg")
            _check_comgr(self.comgr.amd_comgr_action_info_set_isa_name(info_cg, self.isa_name), "set_isa_cg")
            _check_comgr(self.comgr.amd_comgr_action_info_set_logging(info_cg, True), "set_log_cg")
            cg_opts = (c_char_p * 1)(b"-O3")
            _check_comgr(self.comgr.amd_comgr_action_info_set_option_list(info_cg, cg_opts, 1), "set_opts_cg")

            asm_text = ""
            if emit_asm:
                _check_comgr(self.comgr.amd_comgr_create_data_set(byref(ds_asm)), "create_ds_asm")
                if self.comgr.amd_comgr_do_action(AMD_COMGR_ACTION_CODEGEN_BC_TO_ASSEMBLY, info_cg, ds_bc, ds_asm) == 0:
                    asm_text = self._comgr_get_data(ds_asm, AMD_COMGR_DATA_KIND_SOURCE).decode("utf-8", errors="replace")

            _check_comgr(self.comgr.amd_comgr_create_data_set(byref(ds_rel)), "create_ds_rel")
            rc = self.comgr.amd_comgr_do_action(AMD_COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE, info_cg, ds_bc, ds_rel)
            if rc != 0:
                log = self._comgr_get_data(ds_rel, AMD_COMGR_DATA_KIND_LOG).decode("utf-8", errors="replace")
                raise ComgrError(f"BC->Relocatable failed (rc={rc}):\n{log}")

            _check_comgr(self.comgr.amd_comgr_create_data_set(byref(ds_exe)), "create_ds_exe")
            rc = self.comgr.amd_comgr_do_action(AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE, info_cg, ds_rel, ds_exe)
            if rc != 0:
                log = self._comgr_get_data(ds_exe, AMD_COMGR_DATA_KIND_LOG).decode("utf-8", errors="replace")
                raise ComgrError(f"Link->HSACO failed (rc={rc}):\n{log}")

            hsaco = self._comgr_get_data(ds_exe, AMD_COMGR_DATA_KIND_EXECUTABLE)
            if len(hsaco) < 64 or hsaco[:4] != b"\x7fELF":
                raise ComgrError(f"Invalid HSACO output (len={len(hsaco)})")

            if use_cache:
                cache_path.write_bytes(hsaco)
            return hsaco, asm_text
        finally:
            for ds in (ds_src, ds_bc, ds_rel, ds_exe, ds_asm):
                if ds.value:
                    self.comgr.amd_comgr_destroy_data_set(ds)
            for info in (info_bc, info_cg):
                if info.value:
                    self.comgr.amd_comgr_destroy_action_info(info)

    def load_kernels(
        self,
        source: str,
        names: Sequence[str],
        extra_opts: Sequence[str] = (),
        emit_asm: bool = False,
    ) -> tuple[dict[str, Kernel], str]:
        hsaco, asm_text = self.compile_hsaco(source, extra_opts=extra_opts, emit_asm=emit_asm)
        mod = c_void_p()
        _check_hip(self.hip.hipModuleLoadData(byref(mod), hsaco), "hipModuleLoadData")
        self._modules.append(mod)
        out: dict[str, Kernel] = {}
        for name in names:
            fn = c_void_p()
            _check_hip(self.hip.hipModuleGetFunction(byref(fn), mod, name.encode("ascii")), f"getFunction({name})")
            out[name] = Kernel(self, name, fn)
        return out, asm_text

    def alloc(self, nbytes: int, zero: bool = False) -> DeviceBuffer:
        # Align up to 256 bytes for optimal RDNA3 coalesced memory transactions
        aligned = max(256, (nbytes + 255) & ~255)
        ptr = c_void_p()
        _check_hip(self.hip.hipMalloc(byref(ptr), c_size_t(aligned)), f"hipMalloc({aligned})")
        self.allocated_bytes += aligned
        buf = DeviceBuffer(self, ptr, aligned)
        if zero:
            buf.zero()
        return buf

    def alloc_pinned(self, nbytes: int) -> tuple[c_void_p, Any]:
        """Allocate page-locked host staging memory for max PCIe DMA upload speed."""
        ptr = c_void_p()
        _check_hip(self.hip.hipHostMalloc(byref(ptr), c_size_t(nbytes), 0), f"hipHostMalloc({nbytes})")
        arr = (c_char * nbytes).from_address(ptr.value)
        return ptr, arr

    def free_pinned(self, ptr: c_void_p) -> None:
        if ptr and ptr.value:
            self.hip.hipHostFree(ptr)

    def copy_pinned_h2d(self, dst_buf: DeviceBuffer, src_ptr: c_void_p, nbytes: int, dst_offset: int = 0) -> None:
        _check_hip(
            self.hip.hipMemcpy(dst_buf.view(dst_offset), src_ptr, c_size_t(nbytes), HIP_MEMCPY_HOST_TO_DEVICE),
            "hipMemcpy pinned H2D",
        )

    def alloc_from_host(self, data: Any) -> DeviceBuffer:
        if isinstance(data, (bytes, bytearray)):
            nb = len(data)
        elif isinstance(data, memoryview):
            nb = data.nbytes
        else:
            nb = ctypes.sizeof(data)
        buf = self.alloc(nb)
        buf.copy_from_host(data, nb)
        return buf

    def vram_info(self) -> tuple[int, int]:
        free_b, total_b = c_size_t(0), c_size_t(0)
        _check_hip(self.hip.hipMemGetInfo(byref(free_b), byref(total_b)), "hipMemGetInfo")
        return int(free_b.value), int(total_b.value)

    def sync(self) -> None:
        _check_hip(self.hip.hipStreamSynchronize(self.stream), "hipStreamSynchronize")

    def device_sync(self) -> None:
        _check_hip(self.hip.hipDeviceSynchronize(), "hipDeviceSynchronize")

    def time_gpu(self, fn, warmup: int = 3, iters: int = 20) -> float:
        """Return average GPU execution time in milliseconds using HIP hardware events."""
        for _ in range(warmup):
            fn()
        self.sync()
        ev_start = c_void_p()
        ev_end = c_void_p()
        _check_hip(self.hip.hipEventCreate(byref(ev_start)), "eventCreate")
        _check_hip(self.hip.hipEventCreate(byref(ev_end)), "eventCreate")
        try:
            _check_hip(self.hip.hipEventRecord(ev_start, self.stream), "eventRecord start")
            for _ in range(iters):
                fn()
            _check_hip(self.hip.hipEventRecord(ev_end, self.stream), "eventRecord end")
            _check_hip(self.hip.hipEventSynchronize(ev_end), "eventSync")
            ms = c_float(0.0)
            _check_hip(self.hip.hipEventElapsedTime(byref(ms), ev_start, ev_end), "eventElapsedTime")
            return float(ms.value) / iters
        finally:
            self.hip.hipEventDestroy(ev_start)
            self.hip.hipEventDestroy(ev_end)

    def capture_graph(self, record_fn) -> c_void_p:
        """Capture GPU kernel launches into a reusable HIP Graph executable."""
        graph = c_void_p()
        graph_exec = c_void_p()
        _check_hip(
            self.hip.hipStreamBeginCapture(self.stream, HIP_STREAM_CAPTURE_MODE_RELAXED),
            "hipStreamBeginCapture",
        )
        try:
            record_fn()
        except Exception:
            try:
                self.hip.hipStreamEndCapture(self.stream, byref(graph))
                if graph.value:
                    self.hip.hipGraphDestroy(graph)
            except Exception:
                pass
            raise
        _check_hip(self.hip.hipStreamEndCapture(self.stream, byref(graph)), "hipStreamEndCapture")
        try:
            _check_hip(
                self.hip.hipGraphInstantiate(byref(graph_exec), graph, None, None, 0),
                "hipGraphInstantiate",
            )
        finally:
            if graph.value:
                self.hip.hipGraphDestroy(graph)
        return graph_exec

    def launch_graph(self, graph_exec: c_void_p) -> None:
        _check_hip(self.hip.hipGraphLaunch(graph_exec, self.stream), "hipGraphLaunch")

    def destroy_graph(self, graph_exec: c_void_p) -> None:
        if graph_exec and graph_exec.value:
            self.hip.hipGraphExecDestroy(graph_exec)

    def close(self) -> None:
        try:
            self.device_sync()
        except Exception:
            pass
        for mod in self._modules:
            if mod.value:
                self.hip.hipModuleUnload(mod)
        self._modules.clear()
        if self.stream and self.stream.value:
            self.hip.hipStreamDestroy(self.stream)
            self.stream = c_void_p(0)
        self._dll_dir.close()
