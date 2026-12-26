"""CPU unit tests for privacy-safe OOM diagnostics in forge_h3/native/oom_diag.py."""

from __future__ import annotations

import io
import sys
import types
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch


class OOMDiagTests(unittest.TestCase):
    def setUp(self):
        from forge_h3.native import oom_diag

        self.oom_diag = oom_diag
        oom_diag._seen_ids.clear()

    def test_sanitize_frame_path_strips_host_dirs_and_usernames(self):
        s = self.oom_diag.sanitize_frame_path
        self.assertEqual(
            s(r"F:\Users\Alice\sd-webui-forge-neo\extensions\minimax-h3-forge-neo\forge_h3\native\video_vae.py"),
            "forge_h3/native/video_vae.py",
        )
        self.assertEqual(
            s("/home/alice/secret_project/custom_module.py"),
            "custom_module.py",
        )
        self.assertEqual(
            s("/opt/forge/backend/memory_management.py"),
            "backend/memory_management.py",
        )
        self.assertEqual(
            s("/opt/forge/modules/sd_samplers_common.py"),
            "modules/sd_samplers_common.py",
        )

    def test_sanitize_message_keeps_oom_details_and_scrubs_paths(self):
        s = self.oom_diag.sanitize_message
        self.assertEqual(
            s("CUDA out of memory. Tried to allocate 1.42 GiB"),
            "CUDA out of memory. Tried to allocate 1.42 GiB",
        )
        scrubbed = s(r"Failed loading F:\Users\Alice\models\secret_lora.safetensors and /home/alice/clip.mp4")
        self.assertNotIn("Alice", scrubbed)
        self.assertNotIn("alice", scrubbed)
        self.assertNotIn("secret_lora", scrubbed)
        self.assertNotIn("clip.mp4", scrubbed)
        self.assertIn("<path>", scrubbed)

    def test_phase_nesting_and_exception_cleanup(self):
        od = self.oom_diag
        self.assertEqual(od.current_phase(), "")
        with self.assertRaises(RuntimeError):
            with od.phase("stage2_refine"):
                self.assertEqual(od.current_phase(), "stage2_refine")
                with od.phase("dit_blocks"):
                    self.assertEqual(od.current_phase(), "stage2_refine > dit_blocks")
                    raise RuntimeError("boom")
        self.assertEqual(od.current_phase(), "")

    def test_collect_report_formats_metrics_and_excludes_private_data(self):
        secret_prompt = "SECRET_PROMPT_TEXT_DO_NOT_LEAK"
        secret_neg = "SECRET_NEGATIVE_TEXT_DO_NOT_LEAK"
        secret_path = r"F:\Users\Alice\models\super_secret_checkpoint.safetensors"

        gen = types.SimpleNamespace(
            shapes=types.SimpleNamespace(video=(1, 24, 32, 72, 120), audio=(1, 32, 2, 178)),
            keyframes=[{"latent": types.SimpleNamespace(shape=(1, 24, 1, 72, 120))}],
            refs=[],
            vision_spans=[(10, 410)],
            controls=[],
            sparse=None,
            veda=object(),
            pinned_video=None,
            pinned_audio=object(),
            prompt=secret_prompt,
            negative_prompt=secret_neg,
        )
        engine = types.SimpleNamespace(
            variant="h3",
            generation=gen,
            prompt=secret_prompt,
            checkpoint_path=secret_path,
            pdd_heads=lambda: 32,
            forge_objects=types.SimpleNamespace(vae=types.SimpleNamespace(vae_dtype="torch.float16")),
        )
        cuda_stats = {
            "name": "NVIDIA GeForce RTX 3090",
            "torch": "2.6.0",
            "cuda": "12.4",
            "free": 300 * 1024**2,
            "total": 24576 * 1024**2,
            "allocated": 20000 * 1024**2,
            "reserved": 23500 * 1024**2,
            "frag": 3500 * 1024**2,
            "peak": 23900 * 1024**2,
            "retries": 4,
            "ooms": 1,
        }
        try:
            raise RuntimeError(f"CUDA out of memory. Tried to allocate 1.42 GiB ({secret_path})")
        except RuntimeError as exc:
            report = self.oom_diag.collect_report(
                exc,
                engine=engine,
                phase_name="stage2_refine > dit_blocks",
                progress_text="Step 2/3, block 17/50",
                loaded_models=[("KModel", 15268 * 1024**2, 0), ("MiniMaxH3VideoVAE", 4966 * 1024**2, 0)],
                cuda_stats=cuda_stats,
                sys_ram=(18000 * 1024**2, 65536 * 1024**2),
                live_preview="TAESD, every 1 steps, 2x2 (4 frames)",
                lora_stats={
                    "layers": 208,
                    "weight_bytes": 6200 * 1024**2,
                    "cached": False,
                    "budget_bytes": 1024 * 1024**2,
                },
            )

        self.assertIn("OOM Diagnostics", report)
        self.assertIn("stage2_refine > dit_blocks | Step 2/3, block 17/50", report)
        self.assertIn("RTX 3090", report)
        self.assertIn("frag 3500 MB", report)
        self.assertIn("retries 4, ooms 1", report)
        self.assertIn("KModel (15268 MB GPU / 0 MB CPU)", report)
        self.assertIn("MiniMaxH3VideoVAE (4966 MB GPU / 0 MB CPU)", report)
        self.assertIn("1920x1152 ~107f", report)
        self.assertIn("attn=veda", report)
        self.assertIn("pdd=32h", report)
        self.assertIn("pinned=audio", report)
        self.assertIn("vae=float16", report)
        self.assertIn("208 layers, 6200 MB (streaming, budget 1024 MB)", report)
        self.assertIn("test_oom_diag.py:", report)

        for secret in (secret_prompt, secret_neg, secret_path, "Alice", "super_secret_checkpoint"):
            self.assertNotIn(secret, report)

    def test_install_wraps_is_oom_idempotently_and_filters_h3(self):
        fake_backend = types.ModuleType("backend")
        fake_mm = types.ModuleType("backend.memory_management")
        fake_mm.current_loaded_models = []
        fake_mm.is_oom = lambda e: "out of memory" in str(e).lower()
        fake_backend.memory_management = fake_mm

        fake_modules = types.ModuleType("modules")
        fake_shared = types.ModuleType("modules.shared")
        fake_shared.sd_model = types.SimpleNamespace(is_h3=False)
        fake_shared.opts = types.SimpleNamespace()
        fake_modules.shared = fake_shared

        with patch.dict(
            sys.modules,
            {
                "backend": fake_backend,
                "backend.memory_management": fake_mm,
                "modules": fake_modules,
                "modules.shared": fake_shared,
            },
        ):
            self.oom_diag.install()
            first_wrapper = fake_mm.is_oom
            self.oom_diag.install()
            self.assertIs(fake_mm.is_oom, first_wrapper)

            # Non-H3 model outside any H3 phase: silent.
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertTrue(fake_mm.is_oom(RuntimeError("CUDA out of memory")))
            self.assertEqual(buf.getvalue(), "")

            # H3 model: prints once per exception instance, deduplicates repeat calls.
            fake_shared.sd_model = types.SimpleNamespace(is_h3=True)
            err = RuntimeError("CUDA out of memory. Tried to allocate 512 MiB")
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertTrue(fake_mm.is_oom(err))
                self.assertTrue(fake_mm.is_oom(err))
            self.assertEqual(buf.getvalue().count("=== OOM Diagnostics"), 1)

            # Collector failure never escapes or breaks is_oom return value.
            err2 = RuntimeError("CUDA out of memory again")
            with patch.object(self.oom_diag, "collect_report", side_effect=ZeroDivisionError("oops")):
                self.assertTrue(fake_mm.is_oom(err2))


if __name__ == "__main__":
    unittest.main()
