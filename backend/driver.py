# Copyright (c) Meta Platforms, Inc. and affiliates, Microsoft Corporation.
# Licensed under the MIT license.

import functools
import hashlib
import json
import tempfile

import os
import subprocess
import platform
import importlib.util
import sys
import shlex
import re

from pathlib import Path

from triton.runtime.cache import get_cache_manager
from triton.backends.driver import DriverBase
from triton.backends.compiler import GPUTarget

def _get_llvm_bin_path(bin_name: str) -> str:
    path = os.getenv("LLVM_BINARY_DIR", "")
    if path == "":
        raise Exception("LLVM_BINARY_DIR is not set.")
    return os.path.join(path, bin_name)

def _get_sanitizer_type():
    # returns "" if not set
    # throws error if set to something other than "asan" or "tsan"
    sanitizer_type = os.getenv("TRITON_SHARED_SANITIZER_TYPE", "")

    if sanitizer_type != "" and sanitizer_type != "asan" and sanitizer_type != "tsan":
        # throw error
        raise Exception(f"TRITON_SHARED_SANITIZER_TYPE {sanitizer_type} is invalid.")
    
    return sanitizer_type

def _sanitizer_available(sanitizer_type):
    if "LD_PRELOAD" not in os.environ:
        return False
    if f"libclang_rt.{sanitizer_type}.so" not in os.environ["LD_PRELOAD"]:
        return False
    
    return True

# -------------------- Launcher ----------------------------
def _ty_to_cpp(ty):
    if ty[0] == '*':
        return "void*"
    if ty == "constexpr":
        return "PyObject*"
    return {
        "i1": "int32_t",
        "i8": "int8_t",
        "i16": "int16_t",
        "i32": "int32_t",
        "i64": "int64_t",
        "u1": "uint32_t",
        "u8": "uint8_t",
        "u16": "uint16_t",
        "u32": "uint32_t",
        "u64": "uint64_t",
        # Proper support for bfloat16 and float16 is not yet handled.
        # https://github.com/microsoft/triton-shared/issues/348
        # "fp16": "TODO",
        # "bf16": "TODO",
        "fp32": "float",
        "f32": "float",
        "fp64": "double",
    }[ty]

def _flatten_signature(sig, output):
    # Flatten tuples
    if isinstance(sig, tuple):
        for x in sig:
            _flatten_signature(x, output)
    else:
        output.append(sig)

def _extracted_type(ty):
    if isinstance(ty, tuple):
        val = ','.join(map(_extracted_type, ty))
        return f"[{val}]"
    if ty[0] == '*':
        return "PyObject*"
    if ty == "constexpr":
        return "PyObject*"
    return _ty_to_cpp(ty)

def _format_of(ty):
    if isinstance(ty, tuple):
        val = ''.join(map(_format_of, ty))
        return f"({val})"
    if ty[0] == '*':
        return "O"
    if ty == "constexpr":
        return "O"
    if ty.startswith("tensordesc"):
        return "O"
    return {
      "PyObject*": "O",
      "constexpr": "O",
      "float": "f",
      "double": "d",
      "long": "l",
      "int8_t": "b",
      "int16_t": "h",
      "int32_t": "i",
      "int64_t": "l",
      "uint8_t": "B",
      "uint16_t": "H",
      "uint32_t": "I",
      "uint64_t": "K",
    }[_ty_to_cpp(ty)]

def _generate_launcher(constants, signature, kernel_name):
    args_format = ''.join([_format_of(ty) for ty in signature.values()])
    format = "iiiOOOO" + args_format

    flat_signature = []
    for sig in signature.values():
        _flatten_signature(sig, flat_signature)
    signature = {i: s for i, s in enumerate(flat_signature)}
    arg_decls = ', '.join(f"{_ty_to_cpp(ty)} arg{i}" for i, ty in signature.items())
    args_list = ', ' + ', '.join(f"&_arg{i}" for i, ty in signature.items()) if len(signature) > 0 else ''

    kernel_arg_decls = ', '.join(_ty_to_cpp(ty) if ty[0] != "*" else "int64_t, void*" for i, ty in signature.items() if ty != "constexpr")
    kernel_arg_decls += ', ' if kernel_arg_decls else ''

    kernel_parameters = ', '.join(f"static_cast<{_ty_to_cpp(ty)}>(arg{i})" if ty[0] != "*" else f"0, &ptr_arg{i}" for i, ty in signature.items() if ty != "constexpr")
    kernel_parameters += ', ' if kernel_parameters else ''

    return f"""
#include <assert.h>
#include <stdbool.h>
#include <Python.h>
#include "ExecutionEngine/CRunnerUtils.h"
#include "ExecutionEngine/CRunnerUtils.cpp"

extern "C" {{
  // Pointer type (=Memref) becomes int64_t + MemRef struct
  // FIXME: understand what this int64_t is used for.
  void {kernel_name}({kernel_arg_decls}
                       int, int, int, int, int, int);
}}

static void _launch(int gridX, int gridY, int gridZ, {arg_decls}) {{
  if (gridX*gridY*gridZ > 0) {{
    // Cast "function" to the real function type.
    // apply parallelization to the triton grid when using ThreadSanitizer (TSan) 
    // to help detect potential data races across program instances during kernel execution
    {"#pragma omp parallel for collapse(3)" if _get_sanitizer_type() == "tsan" else ""}
    for(int x = 0; x < gridX; x++) {{
      for(int y = 0; y < gridY; y++) {{
        for(int z = 0; z < gridZ; z++) {{
          // Use some random type "char" here.
          {' '.join(f'StridedMemRefType<char, 0> ptr_arg{i} = {{static_cast<char *>(arg{i}), static_cast<char *>(arg{i}), 0}};' for i, ty in signature.items() if i not in constants and ty[0] == "*")}
          {kernel_name}({kernel_parameters}
                        gridX, gridY, gridZ, x, y, z);
        }}
      }}
    }}
  }}
}}

typedef struct _DevicePtrInfo {{
  void *dev_ptr;
  bool valid;
}} DevicePtrInfo;

static inline DevicePtrInfo getPointer(PyObject *obj, int idx) {{
  DevicePtrInfo ptr_info;
  ptr_info.dev_ptr = 0;
  ptr_info.valid = true;
  if (PyLong_Check(obj)) {{
    ptr_info.dev_ptr = reinterpret_cast<void *>(PyLong_AsUnsignedLongLong(obj));
    return ptr_info;
  }}
  if (obj == Py_None) {{
    // valid nullptr
    return ptr_info;
  }}
  PyObject *ptr = PyObject_GetAttrString(obj, "data_ptr");
  if(ptr){{
    PyObject *empty_tuple = PyTuple_New(0);
    PyObject *ret = PyObject_Call(ptr, empty_tuple, NULL);
    Py_DECREF(empty_tuple);
    Py_DECREF(ptr);
    if (!PyLong_Check(ret)) {{
      PyErr_SetString(PyExc_TypeError, "data_ptr method of Pointer object must return 64-bit int");
      ptr_info.valid = false;
      return ptr_info;
    }}
    ptr_info.dev_ptr = reinterpret_cast<void *>(PyLong_AsUnsignedLongLong(ret));
    if(!ptr_info.dev_ptr)
      return ptr_info;
    Py_DECREF(ret);  // Thanks ChatGPT!
    return ptr_info;
  }}
  PyErr_SetString(PyExc_TypeError, "Pointer argument must be either uint64 or have data_ptr method");
  return ptr_info;
}}

static PyObject* launch(PyObject* self, PyObject* args) {{
  int gridX, gridY, gridZ;
  PyObject *launch_enter_hook = NULL;
  PyObject *launch_exit_hook = NULL;
  PyObject *kernel_metadata = NULL;
  PyObject *launch_metadata = NULL;
  {' '.join([f"{_extracted_type(ty)} _arg{i}; " for i, ty in signature.items()])}
  if(!PyArg_ParseTuple(args, \"{format}\", &gridX, &gridY, &gridZ,
                                           &kernel_metadata, &launch_metadata,
                                           &launch_enter_hook, &launch_exit_hook {args_list})) {{
    return NULL;
  }}

  // [CPULauncher-specific]: We don't need the metadata below but just put them
  // here anyway to be consistent with others.
  // This will make updating the driver easier in the future.

  //  int num_warps, num_ctas, shared_memory, clusterDimX, clusterDimY, clusterDimZ;
  //  if (!PyArg_ParseTuple(kernel_metadata, \"iiiiii\", &num_warps, &num_ctas, &shared_memory, &clusterDimX, &clusterDimY, &clusterDimZ)) {{
  //    PyErr_SetString(PyExc_TypeError, "kernel_metadata must be a tuple");
  //    return NULL;
  //  }}

  // extract launch metadata
  if (launch_enter_hook != Py_None){{
    PyObject* args = Py_BuildValue("(O)", launch_metadata);
    PyObject* ret = PyObject_CallObject(launch_enter_hook, args);
    Py_DECREF(args);
    if (!ret)
      return NULL;
  }}

  // raise exception asap
  {"; ".join([f"DevicePtrInfo ptr_info{i} = getPointer(_arg{i}, {i}); if (!ptr_info{i}.valid) return NULL;" if ty[0] == "*" else "" for i, ty in signature.items()])};
  _launch(gridX, gridY, gridZ, {', '.join(f"ptr_info{i}.dev_ptr" if ty[0]=="*" else f"_arg{i}"for i, ty in signature.items())});

  if (PyErr_Occurred()) {{
    return NULL;
  }}
  if(launch_exit_hook != Py_None){{
    PyObject* args = Py_BuildValue("(O)", launch_metadata);
    PyObject* ret = PyObject_CallObject(launch_exit_hook, args);
    Py_DECREF(args);
    if (!ret)
      return NULL;
  }}

  // return None
  Py_INCREF(Py_None);
  return Py_None;
}}

static PyMethodDef ModuleMethods[] = {{
  {{"launch", launch, METH_VARARGS, "Entry point for all kernels with this signature"}},
  {{NULL, NULL, 0, NULL}} // sentinel
}};

static struct PyModuleDef ModuleDef = {{
  PyModuleDef_HEAD_INIT,
  \"__triton_shared_ref_cpu_kernel_launcher\",
  NULL, //documentation
  -1, //size
  ModuleMethods
}};

PyMODINIT_FUNC PyInit___triton_shared_ref_cpu_kernel_launcher(void) {{
  PyObject *m = PyModule_Create(&ModuleDef);
  if(m == NULL) {{
    return NULL;
  }}
  PyModule_AddFunctions(m, ModuleMethods);
  return m;
}}
"""


def compile_module(launcher_src, kernel_placeholder_name):
    py_version = sys.version_info
    if platform.system() == "Windows":
        py_include_dir = os.path.join(sys.base_prefix, 'include')
        py_lib_dir = os.path.join(sys.base_prefix, 'libs')
        py_lib = '{name}{major}{minor}.lib'.format(name="python", major=py_version.major, minor=py_version.minor)
    else:
        py_include_dir = os.path.join(sys.base_prefix, 'include', f'python{sys.version_info.major}.{sys.version_info.minor}')
        py_lib_dir = os.path.join(sys.base_prefix, 'lib')
        py_lib = '{name}{major}.{minor}'.format(name="python", major=py_version.major, minor=py_version.minor)
    cpu_backend_path = Path(__file__).resolve().parent
    include_dir = os.path.join(cpu_backend_path, "include")

    def launch(
        gridX, gridY, gridZ, stream, cu_function,
        kernel_metadata, launch_metadata,
        launch_enter_hook, launch_exit_hook, *args):
        # Unlike CUDA/HIP, we cannot easily pass function pointer across different pybind libraries.
        # Let's compile one kernel every time.
        # The cu_function parameter actually contains our kernel obj.
        # See CPUUtils.load_binary method.
        kernel_obj = cu_function
        kernel_name = kernel_metadata[6] # see pack_metadata in compiler.py
        src = launcher_src.replace(kernel_placeholder_name, kernel_name)

        key = hashlib.sha256(src.encode("utf-8") + kernel_obj).hexdigest()
        cache = get_cache_manager(key)
        name = "__triton_shared_ref_cpu_kernel_launcher"

        if platform.system() == "Windows":
          filename = f"{name}.pyd"
        else:
          filename = f"{name}.so"
        cache_path = cache.get_file(filename)

        if cache_path is None:
          with tempfile.TemporaryDirectory() as tmpdir:
              sanitizer_type = _get_sanitizer_type()

              if platform.system() == "Windows":
                  if sanitizer_type != "":
                      raise Exception("Sanitizers are not supported on Windows with triton-shared.")

                  obj_path = os.path.join(tmpdir, "kernel.obj")
                  launcher_src_path = os.path.join(tmpdir, "main.cxx")
                  so_path = os.path.join(tmpdir, "kernel.pyd")
                  Path(obj_path).write_bytes(kernel_obj)
                  Path(launcher_src_path).write_text(src)
                  # Compile it together.
                  subprocess.check_call([
                    "cl", "/LD", "/std:c++17", launcher_src_path, obj_path,
                    f"-I{py_include_dir}", f"-I{include_dir}", "/link", f"/LIBPATH:{py_lib_dir}",
                    "/link", f"{py_lib}", f"/OUT:{so_path}"
                  ])
              else:
                  obj_path = os.path.join(tmpdir, "kernel.o")
                  launcher_src_path = os.path.join(tmpdir, "main.cxx")
                  so_path = os.path.join(tmpdir, "kernel.so")
                  Path(obj_path).write_bytes(kernel_obj)
                  Path(launcher_src_path).write_text(src)

                  # Compile it together.
                  if sanitizer_type != "":
                      clang_path = _get_llvm_bin_path("clang++")

                      subprocess_args = [
                          clang_path, "-std=c++17", launcher_src_path, obj_path,
                          f"-I{py_include_dir}", f"-I{include_dir}", f"-L{py_lib_dir}",
                          "-shared", f"-l{py_lib}", "-fPIC", "-o", so_path
                      ]

                      if not _sanitizer_available(sanitizer_type):
                          raise Exception(f"Use LD_PRELOAD=\"path/to/libclang_rt.{sanitizer_type}.so\" TRITON_SHARED_SANITIZER_TYPE={sanitizer_type} python ...")

                      if sanitizer_type == "asan":
                          subprocess_args.extend(["-g", "-fsanitize=address", "-mllvm", "-asan-stack=0"])
                      elif sanitizer_type == "tsan":
                          # ensure that openmp is available
                          libomp_path = next(Path(Path(_get_llvm_bin_path("")).parent).rglob("libomp.so"), None)

                          if not libomp_path:
                              raise Exception("libomp.so does not exist.")

                          libomp_path = str(libomp_path.parent)

                          subprocess_args.extend(["-g", "-fsanitize=thread", "-fopenmp", f"-Wl,-rpath,{libomp_path}"])
                      
                      subprocess.check_call(subprocess_args)
                  else:
                      subprocess.check_call([
                        "g++", "-std=c++17", launcher_src_path, obj_path,
                        f"-I{py_include_dir}", f"-I{include_dir}", f"-L{py_lib_dir}",
                        "-shared", f"-l{py_lib}", "-fPIC", "-o", so_path
                      ])

              with open(so_path, "rb") as f:
                cache_path = cache.put(f.read(), filename, binary=True)

        # Load and launch the compiled kernel.
        spec = importlib.util.spec_from_file_location(name, cache_path)
        if spec is None:
            raise RuntimeError(f"Cannot find {name} module in {cache_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.launch(gridX, gridY, gridZ,
                          kernel_metadata, launch_metadata,
                          launch_enter_hook, launch_exit_hook,
                          *args)

    return launch


class CPULauncher(object):

    def __init__(self, src, metadata):
        kernel_placeholder_name = "KERNEL_NAME_PLACEHOLDER"

        constants = src.constants if hasattr(src, "constants") else dict()
        def cst_key(i):
            return src.fn.arg_names.index(i) if isinstance(i, str) else i
        constants = {cst_key(key): value for key, value in constants.items()}
        signature = {cst_key(key): value for key, value in src.signature.items()}
        launcher_src = _generate_launcher(constants, signature, kernel_placeholder_name)
        # Later KERNEL_NAME_PLACEHOLDER will be used to assign the kernel name
        # in the following launch function.
        self.launch = compile_module(launcher_src, kernel_placeholder_name)

    def __call__(self, *args, **kwargs):
        self.launch(*args, **kwargs)



class CPUUtils(object):
    def __new__(cls):
        if not hasattr(cls, "instance"):
            cls.instance = super(CPUUtils, cls).__new__(cls)
        return cls.instance

    # Note:
    # nvidia and amd backends have their corresponding driver.c file that exposes
    # get_device_properties and load_binary using python bindings.
    # (see third_party/nvidia/backend/driver.c)
    # These methods are then used in compiler.py to initialize handles before running
    # the triton kernels.
    # Since we recompile the kernel every time (see compile_module above),
    # and the metadata generated by these functions aren't applicable to the cpu
    # backend, just define the same functions with dummy implementation.
    @staticmethod
    def get_device_properties(device):
        return {
          "max_shared_mem": 2 ** 20,
          "multiprocessor_count": None,
          "sm_clock_rate": None,
          "mem_clock_rate": None,
          "mem_bus_width": None
        }

    # Important note:
    # Since we cannot easy pass function pointers around, we pass along the
    # obj of the kernel so that compile_module above can recompile the
    # module every time.
    @staticmethod
    def load_binary(name, kernel_obj, shared, device):
        return (
          None,       # module
          kernel_obj, # function
          None,       # n_regs
          None,        # n_spills
          sys.maxsize, # n_max_threads
        )


_RISCV_UNSUPPORTED_RUNTIME_MESSAGE = (
    "RISC-V execution requires native RISC-V, QEMU, or remote-runner configuration; "
    "compile-only RISC-V artifacts cannot be launched by the host CPU launcher."
)
_RISCV_RUNTIME_MODES = {"compile-only", "native", "remote"}
_RISCV_REMOTE_RUNNER_ENV = "TRITON_SHARED_RISCV_REMOTE_RUNNER"
_RISCV_ABIS = {"ilp32", "ilp32f", "ilp32d", "lp64", "lp64f", "lp64d"}
_RISCV_NATIVE_HOST_MESSAGE = (
    "Native RISC-V execution requires a RISC-V host (platform.machine() must report riscv32 or riscv64)."
)
_RISCV_NATIVE_ARTIFACT_MESSAGE = (
    "Native RISC-V execution requires obj artifacts and matching target metadata."
)
_RISCV_REMOTE_POINTER_MESSAGE = (
    "Remote RISC-V execution does not yet support pointer arguments; only scalar arguments are allowed."
)
_RISCV_BASE_ISAS = {"i", "e", "g"}
_RISCV_SINGLE_LETTER_EXTENSIONS = {"m", "a", "f", "d", "q", "c", "b", "j", "p", "v", "h"}
_RISCV_EXTENSION_RE = re.compile(r"[a-z][a-z0-9]*")


def _resolve_riscv_runtime_mode(runtime_mode=None):
    if runtime_mode is None:
        runtime_mode = os.getenv("TRITON_SHARED_RISCV_RUNTIME", "compile-only")
    runtime_mode = runtime_mode.strip().lower()
    if runtime_mode not in _RISCV_RUNTIME_MODES:
        raise ValueError(
            f"Unsupported TRITON_SHARED_RISCV_RUNTIME {runtime_mode!r}; expected one of {sorted(_RISCV_RUNTIME_MODES)}."
        )
    return runtime_mode


def _resolve_riscv_remote_runner(remote_runner=None):
    if remote_runner is None:
        remote_runner = os.getenv(_RISCV_REMOTE_RUNNER_ENV, "")
    if not remote_runner:
        raise ValueError(f"{_RISCV_REMOTE_RUNNER_ENV} must be set when TRITON_SHARED_RISCV_RUNTIME=remote.")
    if isinstance(remote_runner, (list, tuple)):
        return [str(arg) for arg in remote_runner]
    return shlex.split(remote_runner)


def _riscv_host_width():
    machine = platform.machine().lower()
    if machine.startswith("riscv64"):
        return 64
    if machine.startswith("riscv32"):
        return 32
    return None


def _riscv_width_from_triple(target_triple):
    if target_triple.startswith("riscv32"):
        return 32
    if target_triple.startswith("riscv64"):
        return 64
    raise ValueError(f"RISC-V target_triple must start with riscv32 or riscv64, got {target_triple!r}.")


def _riscv_width_from_abi(abi):
    if abi not in _RISCV_ABIS:
        raise ValueError(f"Unsupported RISC-V abi {abi!r}.")
    if abi.startswith("ilp32"):
        return 32
    return 64


def _riscv_width_from_arch(arch):
    if arch.startswith("rv32"):
        return 32
    if arch.startswith("rv64"):
        return 64
    raise ValueError(f"RISC-V arch must start with rv32 or rv64, got {arch!r}.")


def _validate_riscv_arch_metadata(arch):
    width = _riscv_width_from_arch(arch)
    suffix = arch[4:]
    components = suffix.split("_")
    if not suffix or any(component == "" for component in components):
        raise ValueError(f"Malformed RISC-V arch metadata {arch!r}.")

    base_component = components[0]
    base_isa = base_component[0]
    if base_isa not in _RISCV_BASE_ISAS:
        raise ValueError(f"Malformed RISC-V arch metadata {arch!r}.")

    seen_extensions = set()
    if base_isa == "g":
        seen_extensions.update(("m", "a", "f", "d"))

    for extension in base_component[1:]:
        if extension not in _RISCV_SINGLE_LETTER_EXTENSIONS or extension in seen_extensions:
            raise ValueError(f"Malformed RISC-V arch metadata {arch!r}.")
        seen_extensions.add(extension)

    for extension in components[1:]:
        if _RISCV_EXTENSION_RE.fullmatch(extension) is None:
            raise ValueError(f"Malformed RISC-V arch metadata {arch!r}.")

    return width


def _require_native_riscv_host():
    host_width = _riscv_host_width()
    if host_width is None:
        raise RuntimeError(_RISCV_NATIVE_HOST_MESSAGE)
    return host_width


def _validate_native_riscv_metadata(metadata):
    host_width = _require_native_riscv_host()

    binary_ext = getattr(metadata, "binary_ext", None)
    if binary_ext != "obj":
        raise RuntimeError(_RISCV_NATIVE_ARTIFACT_MESSAGE)

    target_triple = getattr(metadata, "riscv_target_triple", None)
    if not target_triple:
        raise RuntimeError(_RISCV_NATIVE_ARTIFACT_MESSAGE)
    try:
        triple_width = _riscv_width_from_triple(target_triple)
    except ValueError as exc:
        raise RuntimeError(_RISCV_NATIVE_ARTIFACT_MESSAGE) from exc
    if triple_width != host_width:
        raise RuntimeError(_RISCV_NATIVE_ARTIFACT_MESSAGE)

    abi = getattr(metadata, "riscv_abi", None)
    if not abi:
        raise RuntimeError(_RISCV_NATIVE_ARTIFACT_MESSAGE)
    try:
        abi_width = _riscv_width_from_abi(abi)
    except ValueError as exc:
        raise RuntimeError(_RISCV_NATIVE_ARTIFACT_MESSAGE) from exc
    if abi_width != host_width:
        raise RuntimeError(_RISCV_NATIVE_ARTIFACT_MESSAGE)

    arch = getattr(metadata, "riscv_arch", None)
    if not arch:
        raise RuntimeError(_RISCV_NATIVE_ARTIFACT_MESSAGE)
    try:
        arch_width = _validate_riscv_arch_metadata(arch)
    except ValueError as exc:
        raise RuntimeError(_RISCV_NATIVE_ARTIFACT_MESSAGE) from exc
    if arch_width != host_width:
        raise RuntimeError(_RISCV_NATIVE_ARTIFACT_MESSAGE)


def _json_default(value):
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="backslashreplace")
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "_asdict"):
        return value._asdict()
    if hasattr(value, "__dict__"):
        return vars(value)
    return str(value)


def _metadata_as_json_object(metadata):
    if hasattr(metadata, "_asdict"):
        return metadata._asdict()
    if isinstance(metadata, dict):
        return metadata
    if hasattr(metadata, "__dict__"):
        return vars(metadata)
    return metadata


def _riscv_remote_launch_metadata(compiled_metadata, gridX, gridY, gridZ, stream, kernel_metadata, launch_metadata,
                                  launch_enter_hook, launch_exit_hook, args):
    return {
        "compiled_metadata": _metadata_as_json_object(compiled_metadata),
        "grid": [gridX, gridY, gridZ],
        "stream": stream,
        "kernel_metadata": kernel_metadata,
        "launch_metadata": launch_metadata,
        "launch_enter_hook": launch_enter_hook is not None,
        "launch_exit_hook": launch_exit_hook is not None,
        "args": list(args),
    }


def _evaluate_launch_metadata(launch_metadata):
    if launch_metadata is None or isinstance(launch_metadata, dict):
        return launch_metadata
    get_metadata = getattr(launch_metadata, "get", None)
    if callable(get_metadata):
        return get_metadata()
    return launch_metadata


def _raise_unsupported_riscv_runtime():
    raise RuntimeError(_RISCV_UNSUPPORTED_RUNTIME_MESSAGE)


class RISCVLauncher(object):

    def __init__(self, src, metadata):
        _raise_unsupported_riscv_runtime()

    def __call__(self, *args, **kwargs):
        _raise_unsupported_riscv_runtime()


class RISCVNativeLauncher(CPULauncher):

    def __init__(self, src, metadata):
        _validate_native_riscv_metadata(metadata)
        super().__init__(src, metadata)


class RISCVRemoteLauncher(object):

    def __init__(self, src, metadata, runner_cmd):
        self._src = src
        self._metadata = metadata
        self._runner_cmd = list(runner_cmd)

        constants = src.constants if hasattr(src, "constants") else dict()

        def cst_key(i):
            return src.fn.arg_names.index(i) if isinstance(i, str) else i

        self._constants = {cst_key(key): value for key, value in constants.items()}
        self._signature = {cst_key(key): value for key, value in src.signature.items()}

        flat_signature = []

        def flatten(sig):
            if isinstance(sig, tuple):
                for x in sig:
                    flatten(x)
            else:
                flat_signature.append(sig)

        for sig in self._signature.values():
            flatten(sig)

        self._has_pointer_args = any(ty[0] == "*" for ty in flat_signature if ty != "constexpr")

    def __call__(self, gridX, gridY, gridZ, stream, kernel_obj, kernel_metadata, launch_metadata,
                 launch_enter_hook, launch_exit_hook, *args):
        if self._has_pointer_args:
            raise RuntimeError(_RISCV_REMOTE_POINTER_MESSAGE)

        if launch_enter_hook is not None:
            launch_enter_hook(launch_metadata)
        evaluated_launch_metadata = _evaluate_launch_metadata(launch_metadata)
        payload = _riscv_remote_launch_metadata(
            self._metadata, gridX, gridY, gridZ, stream, kernel_metadata, evaluated_launch_metadata, launch_enter_hook,
            launch_exit_hook, args
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            artifact_path = tmpdir / "kernel.bin"
            metadata_path = tmpdir / "metadata.json"
            artifact_path.write_bytes(kernel_obj)
            metadata_path.write_text(json.dumps(payload, default=_json_default))
            try:
                subprocess.check_call(self._runner_cmd + ["--artifact", str(artifact_path), "--metadata", str(metadata_path)])
            finally:
                if launch_exit_hook is not None:
                    launch_exit_hook(launch_metadata)


class RISCVUtils(object):
    def __init__(self, runtime_mode="compile-only", remote_runner=None):
        self.runtime_mode = runtime_mode
        self.remote_runner = remote_runner

    def get_device_properties(self, device):
        max_shared_mem = 0 if self.runtime_mode == "compile-only" else sys.maxsize
        return {
          "max_shared_mem": max_shared_mem,
          "multiprocessor_count": None,
          "sm_clock_rate": None,
          "mem_clock_rate": None,
          "mem_bus_width": None
        }

    def load_binary(self, name, kernel_obj, shared, device):
        if self.runtime_mode == "compile-only":
            _raise_unsupported_riscv_runtime()
        return (
          None,       # module
          kernel_obj, # function
          None,       # n_regs
          None,       # n_spills
          sys.maxsize, # n_max_threads
        )


class CPUDriver:

    def __init__(self):
        self.utils = CPUUtils()
        self.launcher_cls = CPULauncher
        self.binary_ext = "obj"

    # CPU driver won't be automatically chosen unless explicitly set through
    # triton.runtime.driver.set_active(CPUDriver())
    @staticmethod
    def is_active():
        return False

    def get_benchmarker(self):
        from triton.testing import do_bench
        return do_bench

    def get_device_capability(self):
        return ("cpu", 0)

    def get_current_stream(self, device):
        return None

    def get_current_device(self):
        # CPU doesn't have a device to return. Return something.
        return "cpu"

    def set_current_device(self, device):
        # CPU doesn't have a device to set
        assert device == "cpu"
        return

    def get_current_target(self):
        return GPUTarget("cpu", 0, 0)

    def get_active_torch_device(self):
        import torch
        return torch.device("cpu")

    def assemble_tensormap_to_arg(self, tensormaps_info, args):
        return args
    
    def map_python_to_cpp_type(self, ty: str) -> str:
        return _ty_to_cpp(ty)


class RISCVDriver:

    def __init__(self, binary_ext="obj", runtime_mode=None, remote_runner=None):
        if binary_ext not in ("obj", "asm"):
            raise ValueError(f"Unsupported RISC-V binary_ext {binary_ext!r}.")
        self.runtime_mode = _resolve_riscv_runtime_mode(runtime_mode)
        self.allows_riscv_runtime = self.runtime_mode in ("native", "remote")
        self.remote_runner = None

        if self.runtime_mode == "native":
            _require_native_riscv_host()
            if binary_ext != "obj":
                raise RuntimeError("Native RISC-V execution requires obj artifacts.")
            self.launcher_cls = RISCVNativeLauncher
        elif self.runtime_mode == "remote":
            self.remote_runner = _resolve_riscv_remote_runner(remote_runner)
            self.launcher_cls = functools.partial(RISCVRemoteLauncher, runner_cmd=self.remote_runner)
        else:
            self.launcher_cls = RISCVLauncher

        self.utils = RISCVUtils(self.runtime_mode, self.remote_runner)
        self.binary_ext = binary_ext

    @staticmethod
    def is_active():
        return False

    def get_benchmarker(self):
        from triton.testing import do_bench
        return do_bench

    def get_device_capability(self):
        return ("riscv", 0)

    def get_current_stream(self, device):
        return None

    def get_current_device(self):
        return "riscv"

    def set_current_device(self, device):
        assert device == "riscv"
        return

    def get_current_target(self):
        if self.runtime_mode == "native":
            host_width = _require_native_riscv_host()
            return GPUTarget("riscv", f"rv{host_width}gc", 0)
        return GPUTarget("riscv", "rv64gc", 0)

    def get_active_torch_device(self):
        if not self.allows_riscv_runtime:
            _raise_unsupported_riscv_runtime()
        import torch
        return torch.device("cpu")

    def assemble_tensormap_to_arg(self, tensormaps_info, args):
        return args

    def map_python_to_cpp_type(self, ty: str) -> str:
        return _ty_to_cpp(ty)


class TritonSharedDriver(DriverBase):
    def __init__(self):
        super().__init__()
        self._driver = CPUDriver()
        self.utils = self._driver.utils
        self.launcher_cls = self._driver.launcher_cls
        self.binary_ext = self._driver.binary_ext

    @staticmethod
    def is_active():
        return False

    def get_benchmarker(self):
        return self._driver.get_benchmarker()

    def get_device_capability(self):
        return self._driver.get_device_capability()

    def get_current_stream(self, device):
        return self._driver.get_current_stream(device)

    def get_current_device(self):
        return self._driver.get_current_device()

    def set_current_device(self, device):
        return self._driver.set_current_device(device)

    def get_current_target(self):
        return self._driver.get_current_target()

    def get_active_torch_device(self):
        return self._driver.get_active_torch_device()

    def assemble_tensormap_to_arg(self, tensormaps_info, args):
        return self._driver.assemble_tensormap_to_arg(tensormaps_info, args)

    def map_python_to_cpp_type(self, ty: str) -> str:
        return self._driver.map_python_to_cpp_type(ty)
  
