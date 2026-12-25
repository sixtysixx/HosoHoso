"""Unit tests for setup.py model catalog, prerequisites, config generation, and CLI flows."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup as hosohoso_setup  # noqa: E402
from server.config import build_parser, load_config_file  # noqa: E402


class TestSetupCatalog(unittest.TestCase):
    def test_catalog_matches_models_json_and_cmake(self):
        catalog = hosohoso_setup.load_model_catalog()
        cmake_models = hosohoso_setup.load_cmake_models()
        raw_models = json.loads(
            (ROOT / "docs/models/models.json").read_text(encoding="utf-8")
        )["models"]

        self.assertEqual(set(catalog.keys()), {m["id"] for m in raw_models})
        self.assertIn(hosohoso_setup.DEFAULT_MODEL_ID, catalog)

        for spec in catalog.values():
            self.assertIn(
                spec.arch,
                cmake_models,
                f"{spec.id} arch {spec.arch!r} missing from engine/cmake/models.cmake",
            )
            if spec.pack_url is not None:
                self.assertIsNotNone(spec.hf_repo, spec.id)
                self.assertIsNotNone(spec.default_file, spec.id)
                self.assertTrue(
                    spec.default_file.endswith((".basalt", ".hosohoso")), spec.id
                )
            else:
                self.assertIsNone(spec.hf_repo, spec.id)

        qwen4 = catalog["Qwen4-35B-A3B"]
        self.assertEqual(qwen4.hf_repo, "jesdga/Qwen4-35B-A3B-Basalt")
        self.assertEqual(qwen4.default_file, "Qwen4-35B-A3B-NVFP4.basalt")

    def test_resolve_model_case_insensitive(self):
        catalog = hosohoso_setup.load_model_catalog()
        spec = hosohoso_setup.resolve_model_spec("qwen4-35b-a3b", catalog)
        self.assertEqual(spec.id, "Qwen4-35B-A3B")
        with self.assertRaises(ValueError):
            hosohoso_setup.resolve_model_spec("does-not-exist", catalog)


class TestPrerequisites(unittest.TestCase):
    def test_parse_nvidia_smi_output(self):
        out = "0, NVIDIA GeForce RTX 4080 SUPER, 16376, 8.9\n1, NVIDIA RTX PRO 6000, 97887, 12.0\n"
        gpus = hosohoso_setup.parse_nvidia_smi_output(out)
        self.assertEqual(len(gpus), 2)
        self.assertEqual(
            (gpus[0].index, gpus[0].vram_mib, gpus[0].cuda_arch), (0, 16376, "89")
        )
        self.assertEqual(
            (gpus[1].index, gpus[1].vram_mib, gpus[1].cuda_arch), (1, 97887, "120")
        )

    def test_select_cuda_arch_from_gpu(self):
        report_ada = hosohoso_setup.PrereqReport(
            gpus=[hosohoso_setup.GpuInfo(0, "RTX 4080", 16376, "8.9")]
        )
        self.assertEqual(hosohoso_setup.select_cuda_arch(report_ada), "89")

        report_bw = hosohoso_setup.PrereqReport(
            gpus=[hosohoso_setup.GpuInfo(0, "RTX 5090", 32768, "12.0")]
        )
        self.assertEqual(hosohoso_setup.select_cuda_arch(report_bw), "120")
        self.assertEqual(
            hosohoso_setup.select_cuda_arch(report_bw, override="121"), "121"
        )

    def test_check_prerequisites_missing_tools_when_build_needed(self):
        with (
            mock.patch("setup.shutil.which", return_value=None),
            mock.patch("setup.find_cuda_path", return_value=None),
            mock.patch("setup.find_vcvars64", return_value=None),
            mock.patch("setup.Path.is_file", return_value=False),
        ):
            report = hosohoso_setup.check_prerequisites(
                need_build=True, require_gpu=True
            )
        self.assertTrue(report.has_errors)
        names = {item.name: item.status for item in report.items}
        self.assertEqual(names["gpu"], "error")
        self.assertEqual(names["cuda"], "error")
        self.assertEqual(names["cmake"], "error")
        self.assertEqual(names["ninja"], "error")

    def test_build_cuda_env_prepends_cuda_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            cuda = Path(td) / "cuda"
            if hosohoso_setup.is_windows():
                (cuda / "bin" / "x64").mkdir(parents=True)
                (cuda / "bin").mkdir(exist_ok=True)
            else:
                (cuda / "bin").mkdir(parents=True)
                (cuda / "lib64").mkdir(parents=True)
            env = hosohoso_setup.build_cuda_env(cuda, base_env={"PATH": "ORIG"})
            self.assertEqual(env["CUDA_PATH"], str(cuda))
            self.assertEqual(env["CUDAToolkit_ROOT"], str(cuda))
            self.assertTrue(env["PATH"].endswith("ORIG"))
            if hosohoso_setup.is_windows():
                self.assertIn(str(cuda / "bin" / "x64"), env["PATH"])
            else:
                self.assertIn(str(cuda / "lib64"), env["LD_LIBRARY_PATH"])


class TestConfigAndDownload(unittest.TestCase):
    def test_generated_configs_validate_against_serve_config(self):
        catalog = hosohoso_setup.load_model_catalog()
        report = hosohoso_setup.PrereqReport(
            gpus=[
                hosohoso_setup.GpuInfo(0, "NVIDIA GeForce RTX 4080 SUPER", 16376, "8.9")
            ],
            total_ram_mib=65536,
            cpu_count=16,
        )
        ap = build_parser()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for model_id in (
                "Qwen4-35B-A3B",
                "Gemma-4-26B-A4B",
                "DeepSeek-V4.1-Flash",
                "Inkling-2-Mini",
                "Qwen3.8-27B",
                "ERNIE-5.5-Flash",
            ):
                spec = catalog[model_id]
                pack = root / "models" / (spec.default_file or "test.hosohoso")
                pack.parent.mkdir(parents=True, exist_ok=True)
                pack.write_bytes(b"pack")
                cfg_path = root / f"{spec.id}.json"
                used, written = hosohoso_setup.ensure_config(
                    spec, pack, report, config_path=cfg_path, write_config=True
                )
                self.assertTrue(written)
                self.assertEqual(used, cfg_path)
                loaded = load_config_file(str(cfg_path), ap)
                self.assertEqual(Path(loaded.models[0].path).resolve(), pack.resolve())

    def test_existing_config_for_other_model_is_not_clobbered(self):
        catalog = hosohoso_setup.load_model_catalog()
        report = hosohoso_setup.PrereqReport(total_ram_mib=32768, cpu_count=8)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_path = root / "hosohoso_config.json"
            pack_a = root / "models" / "A.hosohoso"
            pack_b = root / "models" / "B.hosohoso"
            pack_a.parent.mkdir(parents=True, exist_ok=True)
            pack_a.write_bytes(b"a")
            pack_b.write_bytes(b"b")

            hosohoso_setup.ensure_config(
                catalog["Qwen4-35B-A3B"],
                pack_a,
                report,
                config_path=cfg_path,
                write_config=True,
            )
            original_text = cfg_path.read_text(encoding="utf-8")

            used, written = hosohoso_setup.ensure_config(
                catalog["Gemma-4-12B"],
                pack_b,
                report,
                config_path=cfg_path,
                write_config=False,
            )
            self.assertIsNone(used)
            self.assertFalse(written)
            self.assertEqual(cfg_path.read_text(encoding="utf-8"), original_text)

            exe = Path("bin/hosohoso")
            cmd = hosohoso_setup.build_launch_command(exe, pack_b, used, port=9000)
            self.assertEqual(cmd, [str(exe), "serve", str(pack_b), "--port", "9000"])

    def test_loop_adapter_config_and_launch(self):
        catalog = hosohoso_setup.load_model_catalog()
        report = hosohoso_setup.PrereqReport(total_ram_mib=65536, cpu_count=16)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            adapter = root / "models" / "loop-adapter" / "mlx"
            adapter.mkdir(parents=True)
            pack = root / "models" / catalog["Qwen4-35B-A3B"].default_file
            pack.write_bytes(b"pack")
            cfg_path = root / "hosohoso_config.json"

            with mock.patch.object(hosohoso_setup, "ROOT", root):
                self.assertEqual(hosohoso_setup.resolve_loop_path(None), adapter)
                self.assertIsNone(hosohoso_setup.resolve_loop_path(False))
                self.assertEqual(
                    hosohoso_setup.resolve_loop_path(Path("models/loop-adapter/mlx")),
                    adapter,
                )
                with self.assertRaises(ValueError):
                    hosohoso_setup.resolve_loop_path(Path("missing"))

            cfg = hosohoso_setup.build_config_dict(
                catalog["Qwen4-35B-A3B"],
                pack,
                report,
                config_path=cfg_path,
                loop_path=adapter,
            )
            self.assertEqual(cfg["models"][0]["loop"], str(adapter.resolve()))
            self.assertNotIn("reasoning-budget-tokens", cfg["models"][0])

            exe = Path("bin/hosohoso")
            cmd = hosohoso_setup.build_launch_command(
                exe, pack, None, loop_path=adapter
            )
            self.assertEqual(
                cmd, [str(exe), "serve", str(pack), "--loop", str(adapter.resolve())]
            )

    def test_download_skips_existing_and_errors_for_null_pack(self):
        catalog = hosohoso_setup.load_model_catalog()
        with tempfile.TemporaryDirectory() as td:
            models_dir = Path(td) / "models"
            models_dir.mkdir()
            existing = models_dir / catalog["Qwen4-35B-A3B"].default_file
            existing.write_bytes(b"1234")
            with mock.patch("setup.subprocess.run") as run_mock:
                got = hosohoso_setup.download_pack(
                    Path("python"), catalog["Qwen4-35B-A3B"], models_dir=models_dir
                )
                run_mock.assert_not_called()
                self.assertEqual(got, existing)

            with self.assertRaises(RuntimeError) as ctx:
                hosohoso_setup.download_pack(
                    Path("python"), catalog["GLM-5.3-Flash"], models_dir=models_dir
                )
            self.assertIn("docs/models/glm-5-3-flash.md", str(ctx.exception))


class TestCliFlows(unittest.TestCase):
    def test_list_models_and_check_only_and_setup_only(self):
        self.assertEqual(hosohoso_setup.main(["--list-models"]), 0)

        ok_report = hosohoso_setup.PrereqReport(
            gpus=[hosohoso_setup.GpuInfo(0, "RTX 4080 SUPER", 16376, "8.9")],
            total_ram_mib=65536,
            cpu_count=16,
        )
        ok_report.add("python", "ok", "3.14")
        ok_report.add("gpu", "ok", "RTX 4080 SUPER")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exe = (
                root
                / "bin"
                / ("hosohoso.exe" if hosohoso_setup.is_windows() else "hosohoso")
            )
            exe.parent.mkdir(parents=True)
            exe.write_text("stub")
            vpy = (
                root
                / ".venv"
                / (
                    "Scripts/python.exe"
                    if hosohoso_setup.is_windows()
                    else "bin/python"
                )
            )
            vpy.parent.mkdir(parents=True)
            vpy.write_text("stub")
            pack = (
                root
                / "models"
                / hosohoso_setup.load_model_catalog()["Qwen4-35B-A3B"].default_file
            )
            pack.parent.mkdir(parents=True)
            pack.write_bytes(b"ok")
            cfg = root / "hosohoso_config.json"

            with (
                mock.patch.object(hosohoso_setup, "ROOT", root),
                mock.patch.object(hosohoso_setup, "DEFAULT_CONFIG_PATH", cfg),
                mock.patch("setup.check_prerequisites", return_value=ok_report),
                mock.patch("setup.ensure_venv", return_value=vpy),
                mock.patch(
                    "setup.subprocess.run", return_value=mock.Mock(returncode=0)
                ) as run_mock,
            ):
                self.assertEqual(hosohoso_setup.main(["--check-only"]), 0)
                self.assertEqual(
                    hosohoso_setup.main(["--setup-only", "--config", str(cfg)]), 0
                )
                self.assertTrue(
                    any(
                        "-m" in c.args[0]
                        and "pip" in c.args[0]
                        and "install" in c.args[0]
                        for c in run_mock.call_args_list
                    )
                )
                self.assertTrue(cfg.is_file())


if __name__ == "__main__":
    unittest.main()
