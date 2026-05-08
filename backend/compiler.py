# Copyright (c) Meta Platforms, Inc. and affiliates, Microsoft Corporation.
# Licensed under the MIT license.

from triton.backends.compiler import BaseBackend, GPUTarget
from triton._C.libtriton import ir, passes, triton_shared, llvm
from dataclasses import dataclass
from typing import Any, Dict, Tuple
from types import ModuleType
import hashlib
import tempfile
import os
import re
import shutil
import subprocess
import functools
import triton
from pathlib import Path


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


def _llir_to_bin(llir: str, metadata, options):
    pattern = r"define void @(\w+)\(.+"
    matches = re.findall(pattern, llir)
    assert len(matches) == 1
    metadata["name"] = matches[0]
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "kernel.ll")
        dst_path = os.path.join(tmpdir, "kernel.o")
        Path(src_path).write_text(llir)

        sanitizer_type = _get_sanitizer_type()

        if sanitizer_type != "":
            # using a sanitizer
            # invoke pass to append sanitizer attributes
            instrumented_src_path = os.path.join(tmpdir, "kernel-instrumented.ll")

            opt_path = _get_llvm_bin_path("opt")
            top_level_triton_path = os.path.dirname(triton.__file__)
            sanitizer_attributes_pass_path = str(
                next(Path(top_level_triton_path).rglob("libSanitizerAttributes.so"), None))

            if not sanitizer_attributes_pass_path:
                raise Exception("libSanitizerAttributes.so does not exist.")

            subprocess.check_call([
                opt_path, "-load-pass-plugin", sanitizer_attributes_pass_path, "-passes=sanitizer-attributes",
                f"-sanitizer-type={sanitizer_type}", "-S", src_path, "-o", instrumented_src_path
            ])

            # compile to object file
            clang_path = _get_llvm_bin_path("clang++")

            subprocess_args = [clang_path, "-c", instrumented_src_path, "-o", dst_path]

            if sanitizer_type == "asan":
                subprocess_args.extend(["-g", "-fsanitize=address", "-mllvm", "-asan-stack=0"])
            elif sanitizer_type == "tsan":
                subprocess_args.extend(["-g", "-fsanitize=thread"])

            subprocess.check_call(subprocess_args)
        else:
            llc_path = _get_llvm_bin_path("llc")
            subprocess.check_call([llc_path, src_path, "-filetype=obj", "-relocation-model=pic", "-o", dst_path])

        return Path(dst_path).read_bytes()


def _make_ttir(mod, metadata, options):
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    passes.common.add_inliner(pm)
    passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
    passes.common.add_canonicalizer(pm)
    passes.ttir.add_combine(pm)
    passes.ttir.add_reorder_broadcast(pm)
    passes.common.add_cse(pm)
    passes.ttir.add_triton_licm(pm)
    passes.common.add_symbol_dce(pm)
    passes.ttir.add_loop_unroll(pm)
    pm.run(mod, 'make_ttir')
    return mod


def _make_tt_shared_ir(mod, metadata, options):
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    if _get_sanitizer_type() != "":
        print("Building with sanitizer support...")
        # has to run before the other passes as operates on the tt dialect
        triton_shared.add_llvm_debug_info(pm)
    triton_shared.add_triton_to_linalg_experimental(pm)
    pm.run(mod, 'make_tt_shared_ir')
    return mod


def _make_llir(mod, metadata, options):
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    triton_shared.add_convert_linalg_to_affine_loops(pm)

    # Note: eliminate-empty-tensors fails when there are multiple func.return ops
    # in a single kernel which are the results of early returns.
    # See python/examples/test_early_return.py for examples.
    # We disable this pass for now since performance on CPU isn't the main
    # focus at the moment.
    # triton_shared.add_eliminate_empty_tensors(pm)

    triton_shared.add_empty_tensor_to_alloc_tensor(pm)
    triton_shared.add_one_shot_bufferize(pm)
    triton_shared.add_lower_affine(pm)
    triton_shared.add_convert_linalg_to_loops(pm)
    triton_shared.add_expand_strided_metadata(pm)
    triton_shared.add_convert_scf_to_cf(pm)
    triton_shared.add_convert_arith_to_llvm(pm)
    triton_shared.add_convert_math_to_llvm(pm)
    triton_shared.add_convert_complex_to_llvm(pm)
    triton_shared.add_convert_vector_to_llvm(pm)
    triton_shared.add_convert_index_to_llvm(pm)
    triton_shared.add_memref_expand(pm)
    triton_shared.add_finalize_memref_to_llvm(pm)
    triton_shared.add_convert_func_to_llvm(pm)
    triton_shared.add_convert_cf_to_llvm(pm)
    # Lowering memrefs creates more affine.apply ops.
    # Lowering these affine ops again creates further arith ops,
    # so we have to run these two passes again here.
    triton_shared.add_lower_affine(pm)
    triton_shared.add_convert_arith_to_llvm(pm)
    # Remove all unrealized casts created
    triton_shared.add_reconcile_unrealized_casts(pm)
    pm.run(mod, 'make_llir')

    # LLVM-IR (MLIR) -> LLVM-IR (LLVM)
    llvm.init_targets()
    context = llvm.context()
    llvm_mod = llvm.to_module(mod, context)
    return str(llvm_mod)


def _add_shared_compiler_stages(stages, options, artifact_stage_name, artifact_fn):
    stages["ttir"] = lambda src, metadata: _make_ttir(src, metadata, options)
    stages["ttsharedir"] = lambda src, metadata: _make_tt_shared_ir(src, metadata, options)
    stages["llir"] = lambda src, metadata: _make_llir(src, metadata, options)
    stages[artifact_stage_name] = lambda src, metadata: artifact_fn(src, metadata, options)


@dataclass(frozen=True)
class CPUOptions:
    debug: bool = False
    arch: str = None
    num_warps: int = 0
    num_ctas: int = 0
    num_stages: int = 1
    enable_warp_specialization: bool = False
    enable_fp_fusion: bool = False
    extern_libs = None
    cluster_dims: tuple = (1, 1, 1)
    shared: bool = False
    # Disable FP8 here since this is a sample CPU backend.
    # Target specific backends can eanble it with supported types.
    supported_fp8_dtypes: Tuple[str] = ()
    allow_fp8e4nv: bool = False
    allowed_dot_input_precisions: Tuple[str] = ("ieee", )
    sanitize_overflow: bool = True
    instrumentation_mode: str = ""

    def __post_init__(self):
        pass

    def hash(self):
        key = '_'.join([f'{name}-{val}' for name, val in self.__dict__.items()])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


_RISCV_ABIS = {
    "ilp32",
    "ilp32f",
    "ilp32d",
    "lp64",
    "lp64f",
    "lp64d",
}
_RISCV_RELOCATION_MODELS = {"static", "pic", "dynamic-no-pic", "ropi", "rwpi", "ropi-rwpi"}
_RISCV_CODE_MODELS = {"default", "small", "medium", "large"}
_RISCV_EMIT_MODES = {"obj", "asm"}
_RISCV_BASE_ISAS = {"i", "e", "g"}
_RISCV_SINGLE_LETTER_EXTENSIONS = {"m", "a", "f", "d", "q", "c", "b", "j", "p", "v", "h"}
_RISCV_EXTENSION_RE = re.compile(r"[a-z][a-z0-9]*")


def _normalize_riscv_string(value, default):
    if value is None or value == "":
        value = default
    return str(value).strip().lower()


def _validate_riscv_extension_name(name, field_name):
    if _RISCV_EXTENSION_RE.fullmatch(name) is None:
        raise ValueError(f"Unsupported RISC-V {field_name} extension {name!r}.")
    return name


def _parse_riscv_arch(arch):
    if arch.startswith("rv32"):
        width = 32
    elif arch.startswith("rv64"):
        width = 64
    else:
        raise ValueError(f"RISC-V arch must start with rv32 or rv64, got {arch!r}.")

    suffix = arch[4:]
    if suffix == "":
        raise ValueError(f"RISC-V arch {arch!r} must include a base ISA i, e, or g.")

    parts = suffix.split("_")
    if any(part == "" for part in parts):
        raise ValueError(f"RISC-V arch {arch!r} contains an empty extension component.")

    base_suffix = parts[0]
    base_isa = base_suffix[0]
    if base_isa not in _RISCV_BASE_ISAS:
        raise ValueError(f"RISC-V arch {arch!r} must include a base ISA i, e, or g.")
    if base_isa == "e":
        raise ValueError(f"RISC-V arch {arch!r} uses base ISA e, which is not supported yet.")

    features = []
    seen = set()
    if base_isa == "g":
        for feature in ("m", "a", "f", "d"):
            seen.add(feature)
            features.append(f"+{feature}")

    for extension in base_suffix[1:]:
        if extension not in _RISCV_SINGLE_LETTER_EXTENSIONS:
            raise ValueError(f"Unsupported RISC-V arch single-letter extension {extension!r} in {arch!r}.")
        if extension in seen:
            raise ValueError(f"Duplicate RISC-V arch single-letter extension {extension!r} in {arch!r}.")
        seen.add(extension)
        features.append(f"+{extension}")

    for extension in parts[1:]:
        _validate_riscv_extension_name(extension, "arch")
        features.append(f"+{extension}")

    return width, features


def _riscv_arch_width(arch):
    width, _ = _parse_riscv_arch(arch)
    return width


def _riscv_triple_width(target_triple):
    if target_triple.startswith("riscv32"):
        return 32
    if target_triple.startswith("riscv64"):
        return 64
    raise ValueError(f"RISC-V target_triple must start with riscv32 or riscv64, got {target_triple!r}.")


def _riscv_abi_width(abi):
    if abi.startswith("ilp32"):
        return 32
    if abi.startswith("lp64"):
        return 64
    raise ValueError(f"RISC-V abi must start with ilp32 or lp64, got {abi!r}.")


def _riscv_default_abi_for_arch(arch):
    width, parsed_features = _parse_riscv_arch(arch)
    prefix = "ilp32" if width == 32 else "lp64"
    feature_names = {feature[1:] for feature in parsed_features}
    if "d" in feature_names:
        return f"{prefix}d"
    if "f" in feature_names:
        return f"{prefix}f"
    return prefix


def _riscv_effective_feature_names(arch, features):
    return set(_riscv_effective_feature_order(arch, features))


def _validate_riscv_abi_float_extensions(arch, features, abi):
    enabled_features = _riscv_effective_feature_names(arch, features)
    if abi.endswith("d") and "d" not in enabled_features:
        raise ValueError(f"RISC-V abi {abi!r} requires the D extension enabled by arch/features.")
    if abi.endswith("f") and "f" not in enabled_features:
        raise ValueError(f"RISC-V abi {abi!r} requires the F extension enabled by arch/features.")


@dataclass(frozen=True)
class RISCVOptions:
    debug: bool = False
    target_triple: str = "riscv64-unknown-elf"
    arch: str = "rv64gc"
    abi: str = None
    features: str = ""
    feature_string: str = ""
    relocation_model: str = "pic"
    code_model: str = "default"
    emit_mode: str = "obj"
    num_warps: int = 0
    num_ctas: int = 0
    num_stages: int = 1
    enable_warp_specialization: bool = False
    enable_fp_fusion: bool = False
    extern_libs = None
    cluster_dims: tuple = (1, 1, 1)
    shared: bool = False
    supported_fp8_dtypes: Tuple[str] = ()
    allow_fp8e4nv: bool = False
    allowed_dot_input_precisions: Tuple[str] = ("ieee", )
    sanitize_overflow: bool = True
    instrumentation_mode: str = ""

    def __post_init__(self):
        target_triple = _normalize_riscv_string(self.target_triple, "riscv64-unknown-elf")
        arch = _normalize_riscv_string(self.arch, "rv64gc")
        abi = _normalize_riscv_string(self.abi, _riscv_default_abi_for_arch(arch))
        features = "" if self.features is None else str(self.features).strip().lower()
        feature_string = "" if self.feature_string is None else str(self.feature_string).strip().lower()
        if features == "" and feature_string != "":
            features = feature_string
        relocation_model = _normalize_riscv_string(self.relocation_model, "pic")
        code_model = _normalize_riscv_string(self.code_model, "default")
        emit_mode = _normalize_riscv_string(self.emit_mode, "obj")

        triple_width = _riscv_triple_width(target_triple)
        arch_width = _riscv_arch_width(arch)
        abi_width = _riscv_abi_width(abi)

        if triple_width != arch_width:
            raise ValueError(
                f"RISC-V target_triple {target_triple!r} and arch {arch!r} select different pointer widths.")
        if arch_width != abi_width:
            raise ValueError(f"RISC-V arch {arch!r} and abi {abi!r} select different pointer widths.")
        if abi not in _RISCV_ABIS:
            raise ValueError(f"Unsupported RISC-V abi {abi!r}.")
        _validate_riscv_abi_float_extensions(arch, features, abi)
        if relocation_model not in _RISCV_RELOCATION_MODELS:
            raise ValueError(f"Unsupported RISC-V relocation_model {relocation_model!r}.")
        if code_model not in _RISCV_CODE_MODELS:
            raise ValueError(f"Unsupported RISC-V code_model {code_model!r}.")
        if emit_mode not in _RISCV_EMIT_MODES:
            raise ValueError(f"Unsupported RISC-V emit_mode {emit_mode!r}.")

        object.__setattr__(self, "target_triple", target_triple)
        object.__setattr__(self, "arch", arch)
        object.__setattr__(self, "abi", abi)
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "feature_string", features)
        object.__setattr__(self, "relocation_model", relocation_model)
        object.__setattr__(self, "code_model", code_model)
        object.__setattr__(self, "emit_mode", emit_mode)

    def hash(self):
        key = '_'.join([f'{name}-{val}' for name, val in self.__dict__.items()])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _append_riscv_feature(features, feature):
    if feature not in features:
        features.append(feature)


def _riscv_arch_features(arch):
    _, parsed_features = _parse_riscv_arch(arch)
    features = []
    for feature in parsed_features:
        _append_riscv_feature(features, feature)
    return features


def _riscv_explicit_features(features):
    if features is None or features == "":
        return []
    result = []
    for feature_group in str(features).split(","):
        feature_group = feature_group.strip().lower()
        if not feature_group:
            raise ValueError("Unsupported RISC-V features: empty feature token.")
        for feature in feature_group.split():
            if not feature.startswith(("+", "-")):
                feature = f"+{feature}"
            _validate_riscv_extension_name(feature[1:], "features")
            result.append(feature)
    return result


def _riscv_effective_feature_order(arch, features):
    enabled = set()
    order = []

    def add_to_order(name):
        if name not in order:
            order.append(name)

    for feature in _riscv_arch_features(arch):
        name = feature[1:]
        add_to_order(name)
        enabled.add(name)

    for feature in _riscv_explicit_features(features):
        name = feature[1:]
        add_to_order(name)
        if feature.startswith("+"):
            enabled.add(name)
        else:
            enabled.discard(name)

    if "f" not in enabled:
        enabled.discard("d")

    return [name for name in order if name in enabled]


def _riscv_mattr(options):
    features = [
        f"+{name}"
        for name in _riscv_effective_feature_order(options.arch, options.features)
    ]
    return ",".join(features)


def _build_riscv_llc_command(src_path, dst_path, options):
    llc_path = _get_llvm_bin_path("llc")
    command = [
        llc_path,
        src_path,
        f"-mtriple={options.target_triple}",
    ]
    mattr = _riscv_mattr(options)
    if mattr:
        command.append(f"-mattr={mattr}")
    command.extend([
        f"-target-abi={options.abi}",
        f"-relocation-model={options.relocation_model}",
    ])
    if options.code_model != "default":
        command.append(f"-code-model={options.code_model}")
    command.extend([
        f"-filetype={options.emit_mode}",
        "-o",
        dst_path,
    ])
    return command


def _record_riscv_artifact_metadata(metadata, options):
    metadata["binary_ext"] = options.emit_mode
    metadata["riscv_emit_mode"] = options.emit_mode
    metadata["riscv_target_triple"] = options.target_triple
    metadata["riscv_arch"] = options.arch
    metadata["riscv_abi"] = options.abi
    metadata["riscv_features"] = options.features
    metadata["riscv_relocation_model"] = options.relocation_model
    metadata["riscv_code_model"] = options.code_model
    metadata["riscv_cache_key"] = options.hash()


def _riscv_llir_to_bin(llir: str, metadata, options):
    pattern = r"define void @(\w+)\(.+"
    matches = re.findall(pattern, llir)
    assert len(matches) == 1
    metadata["name"] = matches[0]
    _record_riscv_artifact_metadata(metadata, options)

    suffix = "o" if options.emit_mode == "obj" else "s"
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "kernel.ll")
        dst_path = os.path.join(tmpdir, f"kernel.{suffix}")
        Path(src_path).write_text(llir)

        command = _build_riscv_llc_command(src_path, dst_path, options)
        try:
            subprocess.check_call(command)
        except (FileNotFoundError, OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(
                "RISC-V LLVM emission failed. Check that LLVM_BINARY_DIR points to "
                "LLVM tools built with the RISC-V target.") from exc

        return Path(dst_path).read_bytes()


class CPUBackend:
    binary_ext = 'obj'

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'cpu'

    def __init__(self, target: GPUTarget) -> None:
        self.target = target
        assert self.supports_target(target)

    def parse_options(self, opts) -> Any:
        args = {'arch': self.target.arch}
        args.update({k: opts[k] for k in CPUOptions.__dataclass_fields__.keys() if k in opts})
        return CPUOptions(**args)

    def get_codegen_implementation(self, options):
        codegen_fns = {"min_dot_size": lambda lhsType, rhsType: (1, 1, 1)}
        return codegen_fns

    def pack_metadata(self, metadata):
        # Note: We actually don't need any of these except for the name which is
        # used in the launch function in driver.py. Putting these in so we're
        # consistent with other backends
        return (metadata.num_warps, metadata.num_ctas, metadata.shared, metadata.cluster_dims[0],
                metadata.cluster_dims[1], metadata.cluster_dims[2], metadata.name)

    # Our compilation pipeline isn't in python like nvidia or amd, no need to load
    # dialects. See `triton_shared.cc`
    def load_dialects(self, ctx):
        triton_shared.load_dialects(ctx)
        return

    @staticmethod
    def make_ttir(mod, metadata, options):
        return _make_ttir(mod, metadata, options)

    @staticmethod
    def make_tt_shared_ir(mod, metadata, options):
        return _make_tt_shared_ir(mod, metadata, options)

    @staticmethod
    def make_llir(mod, metadata, options):
        return _make_llir(mod, metadata, options)

    def add_stages(self, stages, options, language=None):
        _add_shared_compiler_stages(stages, options, "obj", _llir_to_bin)

    @functools.lru_cache()
    def hash(self):
        return self.target

    # The CPU backend does not use any extra python modules, return an empty dictionary
    def get_module_map(self) -> Dict[str, ModuleType]:
        return {}


class RISCVBackend:
    binary_ext = 'obj'

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'riscv'

    def __init__(self, target: GPUTarget) -> None:
        self.target = target
        assert self.supports_target(target)

    def parse_options(self, opts) -> Any:
        args = {}
        target_arch = getattr(self.target, "arch", None)
        if isinstance(target_arch, str) and target_arch:
            args["arch"] = target_arch
        args.update({k: opts[k] for k in RISCVOptions.__dataclass_fields__.keys() if k in opts})
        if "triple" in opts and "target_triple" not in args:
            args["target_triple"] = opts["triple"]
        if "feature_string" in opts and "features" not in args:
            args["features"] = opts["feature_string"]
        selected_arch = args.get("arch")
        if isinstance(selected_arch, str):
            selected_arch = selected_arch.strip().lower()
            args["arch"] = selected_arch
            try:
                arch_width = _riscv_arch_width(selected_arch)
            except ValueError:
                arch_width = None
            if arch_width == 32 and "target_triple" not in args:
                args["target_triple"] = "riscv32-unknown-elf"
            elif arch_width == 64 and "target_triple" not in args:
                args["target_triple"] = "riscv64-unknown-elf"
            if ("abi" not in args or args["abi"] in (None, "")) and arch_width in (32, 64):
                args["abi"] = _riscv_default_abi_for_arch(selected_arch)
        options = RISCVOptions(**args)
        self.binary_ext = options.emit_mode
        return options

    def get_codegen_implementation(self, options):
        codegen_fns = {"min_dot_size": lambda lhsType, rhsType: (1, 1, 1)}
        return codegen_fns

    def pack_metadata(self, metadata):
        return (metadata.num_warps, metadata.num_ctas, metadata.shared, metadata.cluster_dims[0],
                metadata.cluster_dims[1], metadata.cluster_dims[2], metadata.name)

    def load_dialects(self, ctx):
        triton_shared.load_dialects(ctx)
        return

    def add_stages(self, stages, options, language=None):
        _add_shared_compiler_stages(stages, options, options.emit_mode, _riscv_llir_to_bin)

    def restore_from_metadata(self, metadata):
        binary_ext = getattr(metadata, "binary_ext", None)
        if binary_ext is None and isinstance(metadata, dict):
            binary_ext = metadata.get("binary_ext")
        if binary_ext is None:
            binary_ext = getattr(metadata, "riscv_emit_mode", None)
            if binary_ext is None and isinstance(metadata, dict):
                binary_ext = metadata.get("riscv_emit_mode")
        if binary_ext is None:
            return
        binary_ext = str(binary_ext).strip().lower()
        if binary_ext not in _RISCV_EMIT_MODES:
            raise ValueError(f"Unsupported RISC-V binary_ext {binary_ext!r}.")
        self.binary_ext = binary_ext

    @functools.lru_cache()
    def hash(self):
        return self.target

    def get_module_map(self) -> Dict[str, ModuleType]:
        return {}


class TritonSharedBackend(BaseBackend):
    @staticmethod
    def supports_target(target: GPUTarget):
        return CPUBackend.supports_target(target) or RISCVBackend.supports_target(target)

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        self._backend = RISCVBackend(target) if RISCVBackend.supports_target(target) else CPUBackend(target)

    @property
    def binary_ext(self):
        return self._backend.binary_ext

    @binary_ext.setter
    def binary_ext(self, value):
        self._backend.binary_ext = value

    def parse_options(self, opts) -> Any:
        return self._backend.parse_options(opts)

    def get_codegen_implementation(self, options):
        return self._backend.get_codegen_implementation(options)

    def pack_metadata(self, metadata):
        return self._backend.pack_metadata(metadata)

    def load_dialects(self, ctx):
        return self._backend.load_dialects(ctx)

    @staticmethod
    def make_ttir(mod, metadata, options):
        return _make_ttir(mod, metadata, options)

    @staticmethod
    def make_tt_shared_ir(mod, metadata, options):
        return _make_tt_shared_ir(mod, metadata, options)

    @staticmethod
    def make_llir(mod, metadata, options):
        return _make_llir(mod, metadata, options)

    def add_stages(self, stages, options, language=None):
        return self._backend.add_stages(stages, options, language)

    def restore_from_metadata(self, metadata):
        restore = getattr(self._backend, "restore_from_metadata", None)
        if restore is not None:
            restore(metadata)

    @functools.lru_cache()
    def hash(self):
        return self._backend.hash()

    def get_module_map(self) -> Dict[str, ModuleType]:
        return self._backend.get_module_map()
