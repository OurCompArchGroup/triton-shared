import importlib.util
import json
import inspect
import sys
import types
import unittest
from collections import namedtuple
from unittest import mock
from pathlib import Path


class FakeDriverBase:
    def __init__(self):
        pass


class FakeGPUTarget:
    def __init__(self, backend, arch=None, warp_size=0):
        self.backend = backend
        self.arch = arch
        self.warp_size = warp_size


def load_driver_module():
    old_modules = {}
    stub_names = [
        "triton",
        "triton.runtime",
        "triton.runtime.cache",
        "triton.backends",
        "triton.backends.driver",
        "triton.backends.compiler",
    ]
    for name in stub_names:
        old_modules[name] = sys.modules.get(name)

    cache_api = types.ModuleType("triton.runtime.cache")
    cache_api.get_cache_manager = lambda key: None

    driver_api = types.ModuleType("triton.backends.driver")
    driver_api.DriverBase = FakeDriverBase

    compiler_api = types.ModuleType("triton.backends.compiler")
    compiler_api.GPUTarget = FakeGPUTarget

    try:
        sys.modules["triton"] = types.ModuleType("triton")
        sys.modules["triton.runtime"] = types.ModuleType("triton.runtime")
        sys.modules["triton.runtime.cache"] = cache_api
        sys.modules["triton.backends"] = types.ModuleType("triton.backends")
        sys.modules["triton.backends.driver"] = driver_api
        sys.modules["triton.backends.compiler"] = compiler_api

        module_path = Path(__file__).resolve().parents[2] / "backend" / "driver.py"
        spec = importlib.util.spec_from_file_location("triton_shared_backend_driver_test", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, module in old_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class RISCVDriverTest(unittest.TestCase):
    def setUp(self):
        self.driver = load_driver_module()

    def _concrete_driver_subclasses(self):
        classes = []
        for name, attr in vars(self.driver).items():
            if not isinstance(attr, type):
                continue
            if attr.__module__ != self.driver.__name__:
                continue
            if issubclass(attr, self.driver.DriverBase) and not inspect.isabstract(attr):
                classes.append(name)
        return sorted(classes)

    def _make_src(self, signature):
        return types.SimpleNamespace(
            constants={},
            signature=signature,
            fn=types.SimpleNamespace(arg_names=[f"arg{i}" for i in range(len(signature))]),
        )

    def _make_metadata(self, **kwargs):
        metadata = {
            "binary_ext": "obj",
            "target": FakeGPUTarget("riscv", "rv64gc", 0),
            "riscv_target_triple": "riscv64-unknown-elf",
            "riscv_arch": "rv64gc",
            "riscv_abi": "lp64d",
            "shared": 0,
        }
        metadata.update(kwargs)
        return types.SimpleNamespace(**metadata)

    def _make_namedtuple_metadata(self, **kwargs):
        metadata = vars(self._make_metadata(**kwargs))
        Metadata = namedtuple("Metadata", sorted(metadata))
        return Metadata(**{field: metadata[field] for field in Metadata._fields})

    def test_riscv_driver_uses_compile_only_runtime_boundary(self):
        driver = self.driver.RISCVDriver()

        self.assertEqual(driver.binary_ext, "obj")
        self.assertEqual(driver.runtime_mode, "compile-only")
        self.assertFalse(driver.allows_riscv_runtime)
        self.assertIsInstance(driver.utils, self.driver.RISCVUtils)
        self.assertIs(driver.launcher_cls, self.driver.RISCVLauncher)
        self.assertEqual(driver.get_current_target().backend, "riscv")

    def test_driver_module_exposes_single_concrete_discovery_class(self):
        self.assertEqual(self._concrete_driver_subclasses(), ["TritonSharedDriver"])

    def test_riscv_load_binary_rejects_runtime_launch_by_default(self):
        with self.assertRaisesRegex(RuntimeError, "RISC-V execution requires native RISC-V, QEMU, or remote-runner"):
            self.driver.RISCVUtils().load_binary("kernel", b"riscv-object", 0, "cpu")

    def test_riscv_active_torch_device_rejects_runtime_launch_by_default(self):
        driver = self.driver.RISCVDriver()

        with self.assertRaisesRegex(RuntimeError, "RISC-V execution requires native RISC-V, QEMU, or remote-runner"):
            driver.get_active_torch_device()

    def test_riscv_launcher_rejects_before_cpu_launcher_link_path(self):
        with mock.patch.object(self.driver, "compile_module", side_effect=AssertionError("CPU link path used")):
            with self.assertRaisesRegex(RuntimeError, "RISC-V execution requires native RISC-V, QEMU, or remote-runner"):
                self.driver.RISCVLauncher(src=object(), metadata=object())

    def test_riscv_native_mode_rejects_non_riscv_host(self):
        with mock.patch.object(self.driver.platform, "machine", return_value="x86_64"):
            with self.assertRaisesRegex(RuntimeError, "Native RISC-V execution requires a RISC-V host"):
                self.driver.RISCVDriver(runtime_mode="native")

    def test_riscv_native_mode_rejects_incompatible_metadata_before_launcher_build(self):
        src = self._make_src({0: "i32"})
        cases = [
            self._make_metadata(binary_ext="asm"),
            self._make_metadata(riscv_target_triple=""),
            self._make_metadata(riscv_target_triple="x86_64-unknown-linux-gnu"),
            self._make_metadata(riscv_arch=None),
            self._make_metadata(riscv_arch=""),
            self._make_metadata(riscv_arch="rv64bad"),
            self._make_metadata(riscv_arch="rv64gm"),
            self._make_metadata(riscv_abi="lp64x"),
            self._make_metadata(
                riscv_target_triple="riscv32-unknown-elf",
                riscv_arch="rv32gc",
                riscv_abi="ilp32d",
            ),
        ]

        with mock.patch.object(self.driver.platform, "machine", return_value="riscv64"):
            driver = self.driver.RISCVDriver(runtime_mode="native")
            for metadata in cases:
                with self.subTest(metadata=metadata):
                    with mock.patch.object(self.driver, "compile_module",
                                           side_effect=AssertionError("local launcher was built")):
                        with self.assertRaisesRegex(RuntimeError, "Native RISC-V execution requires obj artifacts"):
                            driver.launcher_cls(src, metadata)

    def test_riscv_native_mode_uses_local_launcher_after_compatibility_checks(self):
        src = self._make_src({0: "i32"})
        metadata = self._make_metadata()

        with mock.patch.object(self.driver.platform, "machine", return_value="riscv64"):
            driver = self.driver.RISCVDriver(runtime_mode="native")
            with mock.patch.object(self.driver, "compile_module", return_value=lambda *args, **kwargs: None) as compile_module:
                launcher = driver.launcher_cls(src, metadata)

        self.assertIsInstance(launcher, self.driver.RISCVNativeLauncher)
        compile_module.assert_called_once()
        self.assertTrue(driver.allows_riscv_runtime)
        self.assertEqual(driver.utils.load_binary("kernel", b"riscv-object", 0, "riscv")[1], b"riscv-object")

    def test_riscv_remote_mode_requires_runner_command(self):
        with mock.patch.dict(self.driver.os.environ, {"TRITON_SHARED_RISCV_REMOTE_RUNNER": ""}, clear=False):
            with self.assertRaisesRegex(ValueError, "TRITON_SHARED_RISCV_REMOTE_RUNNER"):
                self.driver.RISCVDriver(runtime_mode="remote")

    def test_riscv_remote_mode_does_not_compile_local_launcher(self):
        driver = self.driver.RISCVDriver(runtime_mode="remote", remote_runner="runner")

        with mock.patch.object(self.driver, "compile_module", side_effect=AssertionError("CPU link path used")):
            launcher = driver.launcher_cls(self._make_src({0: "i32"}), self._make_metadata())

        self.assertIsInstance(launcher, self.driver.RISCVRemoteLauncher)
        self.assertTrue(driver.allows_riscv_runtime)

    def test_riscv_remote_mode_invokes_runner_with_artifact_and_metadata(self):
        driver = self.driver.RISCVDriver(runtime_mode="remote", remote_runner="runner --flag")
        launcher = driver.launcher_cls(self._make_src({0: "i32", 1: "fp32"}), self._make_metadata())
        captured = {}
        events = []
        launch_metadata = {"scalar": True}

        def enter_hook(metadata):
            events.append(("enter", metadata))

        def exit_hook(metadata):
            events.append(("exit", metadata))

        def fake_check_call(command):
            captured["command"] = command
            artifact_path = Path(command[command.index("--artifact") + 1])
            metadata_path = Path(command[command.index("--metadata") + 1])
            captured["artifact"] = artifact_path.read_bytes()
            captured["metadata"] = json.loads(metadata_path.read_text())
            events.append(("runner", captured["metadata"]["launch_metadata"]))

        with mock.patch.object(self.driver.subprocess, "check_call", side_effect=fake_check_call):
            launcher(1, 2, 3, None, b"riscv-object", ("packed",), launch_metadata, enter_hook, exit_hook, 7, 1.5)

        self.assertEqual(captured["command"][:2], ["runner", "--flag"])
        self.assertIn("--artifact", captured["command"])
        self.assertIn("--metadata", captured["command"])
        self.assertEqual(captured["artifact"], b"riscv-object")
        self.assertEqual(captured["metadata"]["grid"], [1, 2, 3])
        self.assertEqual(captured["metadata"]["args"], [7, 1.5])
        self.assertEqual(captured["metadata"]["kernel_metadata"], ["packed"])
        self.assertEqual(captured["metadata"]["compiled_metadata"]["riscv_target_triple"], "riscv64-unknown-elf")
        self.assertEqual(events, [
            ("enter", launch_metadata),
            ("runner", launch_metadata),
            ("exit", launch_metadata),
        ])

    def test_riscv_remote_mode_serializes_evaluated_launch_metadata(self):
        driver = self.driver.RISCVDriver(runtime_mode="remote", remote_runner="runner")
        launcher = driver.launcher_cls(self._make_src({0: "i32"}), self._make_metadata())
        captured = {}
        events = []

        class FakeLazyLaunchMetadata:
            def __init__(self):
                self.data = {"name": "kernel"}
                self.extras = ["pending"]

            def get(self):
                self.data = {**self.data, "evaluated": True, "value": 8}
                self.extras.clear()
                return self.data

        launch_metadata = FakeLazyLaunchMetadata()

        def enter_hook(metadata):
            events.append(("enter", metadata.get()))

        def exit_hook(metadata):
            events.append(("exit", metadata.get()))

        def fake_check_call(command):
            metadata_path = Path(command[command.index("--metadata") + 1])
            captured["metadata"] = json.loads(metadata_path.read_text())
            events.append(("runner", captured["metadata"]["launch_metadata"]))

        with mock.patch.object(self.driver.subprocess, "check_call", side_effect=fake_check_call):
            launcher(1, 1, 1, None, b"riscv-object", (), launch_metadata, enter_hook, exit_hook, 8)

        expected = {"name": "kernel", "evaluated": True, "value": 8}
        self.assertEqual(captured["metadata"]["launch_metadata"], expected)
        self.assertEqual(events, [
            ("enter", expected),
            ("runner", expected),
            ("exit", expected),
        ])

    def test_riscv_remote_mode_serializes_namedtuple_compiled_metadata_by_name(self):
        driver = self.driver.RISCVDriver(runtime_mode="remote", remote_runner="runner")
        launcher = driver.launcher_cls(self._make_src({0: "i32"}), self._make_namedtuple_metadata())
        captured = {}

        def fake_check_call(command):
            metadata_path = Path(command[command.index("--metadata") + 1])
            captured["metadata"] = json.loads(metadata_path.read_text())

        with mock.patch.object(self.driver.subprocess, "check_call", side_effect=fake_check_call):
            launcher(1, 1, 1, None, b"riscv-object", (), None, None, None, 8)

        compiled_metadata = captured["metadata"]["compiled_metadata"]
        self.assertIsInstance(compiled_metadata, dict)
        self.assertEqual(compiled_metadata["riscv_target_triple"], "riscv64-unknown-elf")
        self.assertEqual(compiled_metadata["riscv_arch"], "rv64gc")
        self.assertEqual(compiled_metadata["riscv_abi"], "lp64d")

    def test_riscv_remote_mode_rejects_pointer_args_before_runner(self):
        driver = self.driver.RISCVDriver(runtime_mode="remote", remote_runner="runner")
        launcher = driver.launcher_cls(self._make_src({0: "*fp32"}), self._make_metadata())

        with mock.patch.object(self.driver.subprocess, "check_call",
                               side_effect=AssertionError("remote runner should not be invoked")) as check_call:
            with self.assertRaisesRegex(RuntimeError, "pointer arguments"):
                launcher(1, 1, 1, None, b"riscv-object", (), None, None, None, object())

        check_call.assert_not_called()

    def test_cpu_load_binary_keeps_existing_object_passthrough(self):
        result = self.driver.CPUUtils.load_binary("kernel", b"cpu-object", 0, "cpu")

        self.assertEqual(result[1], b"cpu-object")


if __name__ == "__main__":
    unittest.main()
