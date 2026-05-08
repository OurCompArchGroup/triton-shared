import importlib.util
import inspect
import sys
import types
import unittest
from unittest import mock
from pathlib import Path


class FakeBaseBackend:
    def __init__(self, target):
        self.target = target


class FakeGPUTarget:
    def __init__(self, backend, arch=None, warp_size=0):
        self.backend = backend
        self.arch = arch
        self.warp_size = warp_size


def load_compiler_module():
    old_modules = {}
    stub_names = [
        "triton",
        "triton.backends",
        "triton.backends.compiler",
        "triton._C",
        "triton._C.libtriton",
    ]
    for name in stub_names:
        old_modules[name] = sys.modules.get(name)

    compiler_api = types.ModuleType("triton.backends.compiler")
    compiler_api.BaseBackend = FakeBaseBackend
    compiler_api.GPUTarget = FakeGPUTarget

    libtriton = types.ModuleType("triton._C.libtriton")
    libtriton.ir = object()
    libtriton.passes = object()
    libtriton.triton_shared = object()
    libtriton.llvm = object()

    triton_mod = types.ModuleType("triton")
    triton_mod.__file__ = __file__

    try:
        sys.modules["triton"] = triton_mod
        sys.modules["triton.backends"] = types.ModuleType("triton.backends")
        sys.modules["triton.backends.compiler"] = compiler_api
        sys.modules["triton._C"] = types.ModuleType("triton._C")
        sys.modules["triton._C.libtriton"] = libtriton

        module_path = Path(__file__).resolve().parents[2] / "backend" / "compiler.py"
        spec = importlib.util.spec_from_file_location("triton_shared_backend_compiler_test", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, module in old_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class RISCVBackendTest(unittest.TestCase):
    def setUp(self):
        self.compiler = load_compiler_module()

    def _concrete_backend_subclasses(self):
        classes = []
        for name, attr in vars(self.compiler).items():
            if not isinstance(attr, type):
                continue
            if attr.__module__ != self.compiler.__name__:
                continue
            if issubclass(attr, self.compiler.BaseBackend) and not inspect.isabstract(attr):
                classes.append(name)
        return sorted(classes)

    def _require_real_riscv_llc(self):
        try:
            llc = self.compiler._get_llvm_bin_path("llc")
        except Exception as exc:
            self.skipTest(f"Skipping real LLVM RISC-V test: {exc}")

        if not Path(llc).exists():
            self.skipTest(f"Skipping real LLVM RISC-V test: {llc} does not exist")

        try:
            version = self.compiler.subprocess.check_output([llc, "--version"], text=True)
        except (FileNotFoundError, OSError, self.compiler.subprocess.CalledProcessError) as exc:
            self.skipTest(f"Skipping real LLVM RISC-V test: {exc}")

        if "riscv64" not in version:
            self.skipTest("Skipping real LLVM RISC-V test: llc --version does not list riscv64 support")

        return llc

    def test_riscv_backend_supports_only_riscv_targets(self):
        self.assertTrue(self.compiler.RISCVBackend.supports_target(FakeGPUTarget("riscv")))
        self.assertFalse(self.compiler.RISCVBackend.supports_target(FakeGPUTarget("cpu")))
        self.assertTrue(self.compiler.CPUBackend.supports_target(FakeGPUTarget("cpu")))
        self.assertFalse(self.compiler.CPUBackend.supports_target(FakeGPUTarget("riscv")))

    def test_backend_module_exposes_single_concrete_discovery_class(self):
        self.assertEqual(self._concrete_backend_subclasses(), ["TritonSharedBackend"])

    def test_discovery_backend_dispatches_cpu_and_riscv_targets(self):
        self.assertTrue(self.compiler.TritonSharedBackend.supports_target(FakeGPUTarget("cpu")))
        self.assertTrue(self.compiler.TritonSharedBackend.supports_target(FakeGPUTarget("riscv")))
        self.assertFalse(self.compiler.TritonSharedBackend.supports_target(FakeGPUTarget("cuda")))

        cpu_backend = self.compiler.TritonSharedBackend(FakeGPUTarget("cpu", "host"))
        cpu_options = cpu_backend.parse_options({})
        cpu_stages = {}
        cpu_backend.add_stages(cpu_stages, cpu_options)
        self.assertEqual(list(cpu_stages), ["ttir", "ttsharedir", "llir", "obj"])
        self.assertEqual(cpu_backend.binary_ext, "obj")

        riscv_backend = self.compiler.TritonSharedBackend(FakeGPUTarget("riscv", "rv64gc"))
        riscv_options = riscv_backend.parse_options({"emit_mode": "asm"})
        riscv_stages = {}
        riscv_backend.add_stages(riscv_stages, riscv_options)
        self.assertEqual(list(riscv_stages), ["ttir", "ttsharedir", "llir", "asm"])
        self.assertEqual(riscv_backend.binary_ext, "asm")

    def test_riscv_options_default_abi_matches_arch_float_extensions(self):
        cases = [
            ("rv64gc", "riscv64-unknown-elf", "lp64d"),
            ("rv64imafdc", "riscv64-unknown-elf", "lp64d"),
            ("rv64imafc", "riscv64-unknown-elf", "lp64f"),
            ("rv64imac", "riscv64-unknown-elf", "lp64"),
            ("rv32gc", "riscv32-unknown-elf", "ilp32d"),
            ("rv32imafc", "riscv32-unknown-elf", "ilp32f"),
            ("rv32imac", "riscv32-unknown-elf", "ilp32"),
        ]

        for arch, target_triple, abi in cases:
            with self.subTest(arch=arch):
                backend = self.compiler.RISCVBackend(FakeGPUTarget("riscv", arch))
                options = backend.parse_options({})

                self.assertEqual(options.target_triple, target_triple)
                self.assertEqual(options.arch, arch)
                self.assertEqual(options.abi, abi)

    def test_riscv_options_reject_abi_without_required_float_extensions(self):
        invalid_cases = [
            ({"arch": "rv64imac", "abi": "lp64f"}, "requires the F extension"),
            ({"arch": "rv64imac", "abi": "lp64d"}, "requires the D extension"),
            ({"arch": "rv64imafc", "abi": "lp64d"}, "requires the D extension"),
            ({"arch": "rv32imac", "target_triple": "riscv32-unknown-elf", "abi": "ilp32f"}, "requires the F extension"),
            ({"arch": "rv32imafc", "target_triple": "riscv32-unknown-elf", "abi": "ilp32d"}, "requires the D extension"),
            ({"features": "-d"}, "requires the D extension"),
            ({"features": "-f"}, "requires the D extension"),
            ({"features": "-f", "abi": "lp64f"}, "requires the F extension"),
        ]

        for kwargs, message in invalid_cases:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                self.compiler.RISCVOptions(**kwargs)

    def test_riscv_options_accept_abi_supported_by_effective_float_extensions(self):
        cases = [
            {"arch": "rv64imafc", "abi": "lp64f"},
            {"arch": "rv64imac", "abi": "lp64"},
            {"arch": "rv64gc", "features": "-d", "abi": "lp64f"},
            {"arch": "rv64imac", "features": "+f", "abi": "lp64f"},
            {"arch": "rv64imac", "features": "+f,-f,+f", "abi": "lp64f"},
            {"arch": "rv64imafc", "features": "+d", "abi": "lp64d"},
            {"arch": "rv32imafc", "target_triple": "riscv32-unknown-elf", "abi": "ilp32f"},
            {"arch": "rv32imac", "target_triple": "riscv32-unknown-elf", "abi": "ilp32"},
            {"arch": "rv32imac", "target_triple": "riscv32-unknown-elf", "features": "+f", "abi": "ilp32f"},
        ]

        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                self.compiler.RISCVOptions(**kwargs)

    def test_riscv_options_normalize_target_defining_fields(self):
        backend = self.compiler.RISCVBackend(FakeGPUTarget("riscv", "RV64GC"))
        options = backend.parse_options({
            "target_triple": "RISCV64-UNKNOWN-ELF",
            "abi": "LP64D",
            "feature_string": "+m,+a,+f,+d,+c",
            "relocation_model": "PIC",
            "code_model": "DEFAULT",
            "emit_mode": "OBJ",
        })

        self.assertEqual(options.target_triple, "riscv64-unknown-elf")
        self.assertEqual(options.arch, "rv64gc")
        self.assertEqual(options.abi, "lp64d")
        self.assertEqual(options.features, "+m,+a,+f,+d,+c")
        self.assertEqual(options.relocation_model, "pic")
        self.assertEqual(options.code_model, "default")
        self.assertEqual(options.emit_mode, "obj")

    def test_riscv_options_preserve_feature_string_alias_for_jit_validation(self):
        backend = self.compiler.RISCVBackend(FakeGPUTarget("riscv", "rv64gc"))
        options = backend.parse_options({"feature_string": "+v"})

        self.assertEqual(options.features, "+v")
        self.assertEqual(options.feature_string, "+v")
        self.assertIn("feature_string", options.__dict__)
        self.assertEqual(
            self.compiler.RISCVOptions(feature_string="+v").hash(),
            self.compiler.RISCVOptions(features="+v").hash(),
        )

    def test_riscv_options_hash_covers_target_defining_fields(self):
        baseline = self.compiler.RISCVOptions().hash()

        variants = [
            self.compiler.RISCVOptions(target_triple="riscv32-unknown-elf", arch="rv32gc", abi="ilp32d"),
            self.compiler.RISCVOptions(arch="rv64gcv"),
            self.compiler.RISCVOptions(abi="lp64"),
            self.compiler.RISCVOptions(features="+v"),
            self.compiler.RISCVOptions(relocation_model="static"),
            self.compiler.RISCVOptions(code_model="medium"),
            self.compiler.RISCVOptions(emit_mode="asm"),
        ]
        for options in variants:
            with self.subTest(options=options):
                self.assertNotEqual(options.hash(), baseline)

    def test_riscv_options_accept_canonical_arch_forms(self):
        for arch in ("rv64gc", "rv64imafdc", "rv64gc_zba"):
            with self.subTest(arch=arch):
                self.assertEqual(self.compiler.RISCVOptions(arch=arch).arch, arch)

    def test_riscv_options_reject_invalid_target_combinations(self):
        invalid_cases = [
            ({"target_triple": "x86_64-unknown-linux-gnu"}, "target_triple"),
            ({"target_triple": "riscv64-unknown-elf", "arch": "rv32gc"}, "different pointer widths"),
            ({"arch": "rv64"}, "arch"),
            ({"arch": "rv64bad"}, "arch"),
            ({"arch": "rv64gc_"}, "arch"),
            ({"arch": "rv64g__zba"}, "arch"),
            ({"arch": "rv64gx"}, "arch"),
            ({"target_triple": "riscv32-unknown-elf", "arch": "rv32e", "abi": "ilp32"}, "base ISA e"),
            ({"arch": "rv64e"}, "base ISA e"),
            ({"arch": "rv64gc", "abi": "ilp32"}, "different pointer widths"),
            ({"abi": "lp64q"}, "Unsupported RISC-V abi"),
            ({"features": "+"}, "features"),
            ({"features": "-"}, "features"),
            ({"features": "+bad?"}, "features"),
            ({"features": "+v,,+zba"}, "features"),
            ({"relocation_model": "bad"}, "Unsupported RISC-V relocation_model"),
            ({"code_model": "huge"}, "Unsupported RISC-V code_model"),
            ({"emit_mode": "shared-object"}, "Unsupported RISC-V emit_mode"),
        ]

        for kwargs, message in invalid_cases:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                self.compiler.RISCVOptions(**kwargs)

    def test_cpu_options_ignore_riscv_only_options(self):
        backend = self.compiler.CPUBackend(FakeGPUTarget("cpu", "host"))
        options = backend.parse_options({
            "target_triple": "riscv64-unknown-elf",
            "abi": "lp64d",
            "features": "+v",
        })

        self.assertFalse(hasattr(options, "target_triple"))
        self.assertFalse(hasattr(options, "abi"))
        self.assertFalse(hasattr(options, "features"))
        self.assertEqual(options.arch, "host")

    def test_cpu_and_riscv_register_shared_compile_stage_names(self):
        cpu_backend = self.compiler.CPUBackend(FakeGPUTarget("cpu", "host"))
        cpu_options = cpu_backend.parse_options({})
        cpu_stages = {}
        cpu_backend.add_stages(cpu_stages, cpu_options)

        riscv_backend = self.compiler.RISCVBackend(FakeGPUTarget("riscv", "rv64gc"))
        riscv_options = riscv_backend.parse_options({})
        riscv_stages = {}
        riscv_backend.add_stages(riscv_stages, riscv_options)

        self.assertEqual(list(cpu_stages), ["ttir", "ttsharedir", "llir", "obj"])
        self.assertEqual(list(riscv_stages), ["ttir", "ttsharedir", "llir", "obj"])
        self.assertIsNot(cpu_stages["ttir"], riscv_stages["ttir"])
        self.assertEqual(riscv_backend.binary_ext, "obj")
        self.assertIn(riscv_backend.binary_ext, riscv_stages)

    def test_riscv_ttsharedir_stage_invokes_shared_lowering_pass(self):
        events = []

        class FakePassManager:
            def enable_debug(self):
                events.append("enable_debug")

            def run(self, mod, label):
                events.append(("run", mod, label))

        fake_pm = FakePassManager()
        fake_mod = types.SimpleNamespace(context=object())
        fake_ir = types.SimpleNamespace(pass_manager=lambda context: fake_pm)
        fake_triton_shared = types.SimpleNamespace(
            add_triton_to_linalg_experimental=lambda pm: events.append(("triton_to_linalg", pm)),
            add_llvm_debug_info=lambda pm: events.append(("debug_info", pm)),
        )

        backend = self.compiler.RISCVBackend(FakeGPUTarget("riscv", "rv64gc"))
        options = backend.parse_options({})
        stages = {}
        backend.add_stages(stages, options, None)

        with mock.patch.object(self.compiler, "ir", fake_ir):
            with mock.patch.object(self.compiler, "triton_shared", fake_triton_shared):
                with mock.patch.dict(self.compiler.os.environ, {"TRITON_SHARED_SANITIZER_TYPE": ""}, clear=False):
                    result = stages["ttsharedir"](fake_mod, {})

        self.assertIs(result, fake_mod)
        self.assertEqual(events, [
            "enable_debug",
            ("triton_to_linalg", fake_pm),
            ("run", fake_mod, "make_tt_shared_ir"),
        ])

    def test_riscv_asm_emit_mode_registers_asm_stage(self):
        backend = self.compiler.RISCVBackend(FakeGPUTarget("riscv", "rv64gc"))
        options = backend.parse_options({"emit_mode": "asm"})
        stages = {}

        backend.add_stages(stages, options)

        self.assertEqual(backend.binary_ext, "asm")
        self.assertEqual(list(stages), ["ttir", "ttsharedir", "llir", "asm"])
        self.assertIn(backend.binary_ext, stages)

    def test_discovery_backend_restores_riscv_binary_ext_from_metadata(self):
        backend = self.compiler.TritonSharedBackend(FakeGPUTarget("riscv", "rv64gc"))

        backend.restore_from_metadata(types.SimpleNamespace(binary_ext="asm"))

        self.assertEqual(backend.binary_ext, "asm")

    def test_discovery_backend_restores_riscv_binary_ext_from_emit_metadata(self):
        backend = self.compiler.TritonSharedBackend(FakeGPUTarget("riscv", "rv64gc"))

        backend.restore_from_metadata(types.SimpleNamespace(riscv_emit_mode="asm"))

        self.assertEqual(backend.binary_ext, "asm")

    def test_riscv_selected_final_stage_emits_artifact_metadata(self):
        backend = self.compiler.RISCVBackend(FakeGPUTarget("riscv", "rv64gc"))
        options = backend.parse_options({"emit_mode": "asm", "features": "+v"})
        stages = {}
        metadata = {}

        def fake_check_call(command):
            out_path = command[command.index("-o") + 1]
            Path(out_path).write_bytes(b"selected-riscv-asm")

        backend.add_stages(stages, options, None)
        with mock.patch.object(self.compiler, "_get_llvm_bin_path", return_value="/tmp/llvm/bin/llc"):
            with mock.patch.object(self.compiler.subprocess, "check_call", side_effect=fake_check_call):
                artifact = stages[backend.binary_ext]("define void @kernel() { ret void }", metadata)

        self.assertEqual(artifact, b"selected-riscv-asm")
        self.assertEqual(metadata["binary_ext"], "asm")
        self.assertEqual(metadata["riscv_emit_mode"], "asm")
        self.assertEqual(metadata["riscv_cache_key"], options.hash())

    def test_riscv_llc_command_uses_normalized_target_flags(self):
        options = self.compiler.RISCVOptions(arch="rv64gcv", features="+zba", code_model="medium")

        with mock.patch.object(self.compiler, "_get_llvm_bin_path", return_value="/tmp/llvm/bin/llc"):
            command = self.compiler._build_riscv_llc_command("/tmp/kernel.ll", "/tmp/kernel.o", options)

        self.assertEqual(command[0], "/tmp/llvm/bin/llc")
        self.assertIn("-mtriple=riscv64-unknown-elf", command)
        self.assertIn("-mattr=+m,+a,+f,+d,+c,+v,+zba", command)
        self.assertIn("-target-abi=lp64d", command)
        self.assertIn("-relocation-model=pic", command)
        self.assertIn("-code-model=medium", command)
        self.assertIn("-filetype=obj", command)
        self.assertEqual(command[-2:], ["-o", "/tmp/kernel.o"])

    def test_riscv_llc_command_emits_final_feature_override_state(self):
        options = self.compiler.RISCVOptions(features="-f,+f")

        with mock.patch.object(self.compiler, "_get_llvm_bin_path", return_value="/tmp/llvm/bin/llc"):
            command = self.compiler._build_riscv_llc_command("/tmp/kernel.ll", "/tmp/kernel.o", options)

        mattr = next(arg for arg in command if arg.startswith("-mattr="))
        self.assertEqual(mattr, "-mattr=+m,+a,+f,+d,+c")

    def test_riscv_llc_command_keeps_multiletter_arch_extensions(self):
        options = self.compiler.RISCVOptions(arch="rv64gc_zba_zbb")

        with mock.patch.object(self.compiler, "_get_llvm_bin_path", return_value="/tmp/llvm/bin/llc"):
            command = self.compiler._build_riscv_llc_command("/tmp/kernel.ll", "/tmp/kernel.o", options)

        self.assertIn("-mattr=+m,+a,+f,+d,+c,+zba,+zbb", command)

    def test_riscv_artifact_emission_records_metadata_and_returns_bytes(self):
        options = self.compiler.RISCVOptions(emit_mode="asm", features="+v")
        metadata = {}

        def fake_check_call(command):
            out_path = command[command.index("-o") + 1]
            Path(out_path).write_bytes(b"riscv-asm")

        with mock.patch.object(self.compiler, "_get_llvm_bin_path", return_value="/tmp/llvm/bin/llc"):
            with mock.patch.object(self.compiler.subprocess, "check_call", side_effect=fake_check_call):
                artifact = self.compiler._riscv_llir_to_bin("define void @kernel() { ret void }", metadata, options)

        self.assertEqual(artifact, b"riscv-asm")
        self.assertEqual(metadata["name"], "kernel")
        self.assertEqual(metadata["riscv_emit_mode"], "asm")
        self.assertEqual(metadata["riscv_target_triple"], "riscv64-unknown-elf")
        self.assertEqual(metadata["riscv_arch"], "rv64gc")
        self.assertEqual(metadata["riscv_abi"], "lp64d")
        self.assertEqual(metadata["riscv_features"], "+v")
        self.assertEqual(metadata["riscv_cache_key"], options.hash())

    def test_riscv_artifact_emission_wraps_tool_failures(self):
        options = self.compiler.RISCVOptions()

        with mock.patch.object(self.compiler, "_get_llvm_bin_path", return_value="/tmp/llvm/bin/llc"):
            with mock.patch.object(self.compiler.subprocess, "check_call", side_effect=FileNotFoundError("missing")):
                with self.assertRaisesRegex(RuntimeError, "RISC-V LLVM emission failed"):
                    self.compiler._riscv_llir_to_bin("define void @kernel() { ret void }", {}, options)

    def test_riscv_real_llc_emits_obj_and_asm_when_available(self):
        self._require_real_riscv_llc()
        llir = "define void @kernel() { ret void }"

        for emit_mode in ("obj", "asm"):
            with self.subTest(emit_mode=emit_mode):
                options = self.compiler.RISCVOptions(emit_mode=emit_mode)
                metadata = {}
                artifact = self.compiler._riscv_llir_to_bin(llir, metadata, options)

                self.assertGreater(len(artifact), 0)
                self.assertEqual(metadata["name"], "kernel")
                self.assertEqual(metadata["riscv_emit_mode"], emit_mode)
                self.assertEqual(metadata["riscv_target_triple"], options.target_triple)
                self.assertEqual(metadata["riscv_arch"], options.arch)
                self.assertEqual(metadata["riscv_abi"], options.abi)
                self.assertEqual(metadata["riscv_features"], options.features)
                self.assertEqual(metadata["riscv_relocation_model"], options.relocation_model)
                self.assertEqual(metadata["riscv_code_model"], options.code_model)
                self.assertEqual(metadata["riscv_cache_key"], options.hash())

    def test_riscv_artifact_emission_separates_distinct_target_options(self):
        llir = "define void @kernel() { ret void }"

        def stable_target_payload(command):
            target_flags = [
                arg for arg in command
                if arg.startswith((
                    "-mtriple=",
                    "-mattr=",
                    "-target-abi=",
                    "-relocation-model=",
                    "-code-model=",
                    "-filetype=",
                ))
            ]
            return "\n".join(target_flags).encode("utf-8")

        def fake_check_call(command):
            out_path = command[command.index("-o") + 1]
            Path(out_path).write_bytes(stable_target_payload(command))

        same_option_artifacts = []

        for options in (self.compiler.RISCVOptions(), self.compiler.RISCVOptions()):
            metadata = {}

            with mock.patch.object(self.compiler, "_get_llvm_bin_path", return_value="/tmp/llvm/bin/llc"):
                with mock.patch.object(self.compiler.subprocess, "check_call", side_effect=fake_check_call):
                    same_option_artifacts.append(self.compiler._riscv_llir_to_bin(llir, metadata, options))

        self.assertEqual(same_option_artifacts[0], same_option_artifacts[1])

        cases = [
            (
                "triple",
                self.compiler.RISCVOptions(),
                self.compiler.RISCVOptions(target_triple="riscv32-unknown-elf", arch="rv32gc", abi="ilp32d"),
            ),
            (
                "abi",
                self.compiler.RISCVOptions(),
                self.compiler.RISCVOptions(abi="lp64"),
            ),
            (
                "features",
                self.compiler.RISCVOptions(features="+zba"),
                self.compiler.RISCVOptions(features="+zbb"),
            ),
            (
                "emit_mode",
                self.compiler.RISCVOptions(emit_mode="obj"),
                self.compiler.RISCVOptions(emit_mode="asm"),
            ),
        ]

        for label, left_options, right_options in cases:
            with self.subTest(case=label):
                artifacts = []
                metadata_list = []

                for options in (left_options, right_options):
                    metadata = {}

                    with mock.patch.object(self.compiler, "_get_llvm_bin_path", return_value="/tmp/llvm/bin/llc"):
                        with mock.patch.object(self.compiler.subprocess, "check_call", side_effect=fake_check_call):
                            artifact = self.compiler._riscv_llir_to_bin(llir, metadata, options)

                    artifacts.append(artifact)
                    metadata_list.append(metadata)

                self.assertNotEqual(left_options.hash(), right_options.hash())
                self.assertNotEqual(metadata_list[0]["riscv_cache_key"], metadata_list[1]["riscv_cache_key"])
                self.assertNotEqual(artifacts[0], artifacts[1])


if __name__ == "__main__":
    unittest.main()
