"""Repository hygiene, config schema, entry-point defaults, and DDPO tests."""
import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import evaluate
from scripts import train_from_scratch

try:
    import numpy as np
    from mld.ddpo.advantages import estimate_advantages
except ImportError:
    np = None
    estimate_advantages = None

FORBIDDEN_CLUSTER_TOKENS = (
    "/network_space",
    "/apdcephfs",
    "/tmp/caixinhao",
    "GPU-c1be68ed",
    "caixinhao",
)


class RepoConfigAndEntryTest(unittest.TestCase):
    def test_reward_config_is_valid_and_portable(self):
        path = REPO_ROOT / "configs" / "reward_4rgb.json"
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        self.assertIsInstance(data, dict)
        for key in (
            "naturalness_weight",
            "text_alignment_weight",
            "temporal_weight",
            "contact_weight",
        ):
            self.assertIn(key, data)
        for token in FORBIDDEN_CLUSTER_TOKENS:
            self.assertNotIn(token, text, f"Found cluster path {token} in {path.name}")

    def test_assets_yaml_is_portable(self):
        text = (REPO_ROOT / "configs" / "assets.yaml").read_text(encoding="utf-8")
        for token in FORBIDDEN_CLUSTER_TOKENS:
            self.assertNotIn(token, text)
        self.assertIn("./datasets/humanml3d", text)
        self.assertIn("./deps/clip-vit-large-patch14", text)

    def test_recipe_stages_is_valid_and_portable(self):
        path = REPO_ROOT / "configs" / "recipe_stages.json"
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN_CLUSTER_TOKENS:
            self.assertNotIn(token, text, f"Found cluster token {token} in {path.name}")
        data = json.loads(text)
        self.assertEqual(len(data["stages"]), 20)
        self.assertEqual(len(data["soups"]), 2)
        by_id = {s["id"]: s for s in data["stages"]}
        for sid in ("S05_N22", "S06_N26", "S07_N29", "S08_N30", "S09_N32", "S10_N40"):
            self.assertTrue(by_id[sid]["worker"].get("legacy_t2m_exact_match"))

    def test_shell_entrypoints_are_valid_and_portable(self):
        for name in ("train_from_scratch.sh", "reproduce_s1295.sh"):
            script = REPO_ROOT / name
            self.assertTrue(script.is_file(), f"Missing shell script: {name}")
            text = script.read_text(encoding="utf-8")
            for token in FORBIDDEN_CLUSTER_TOKENS:
                self.assertNotIn(token, text, f"Found cluster token {token} in {name}")
            proc = subprocess.run(
                ["bash", "-n", str(script)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"bash -n failed for {name}: {proc.stderr}")

    def test_train_from_scratch_dry_run_materializes_all_stages(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            work_dir = Path(tmpdir)
            train_from_scratch.main(
                [
                    "--work-dir",
                    str(work_dir),
                    "--gpu",
                    "0",
                    "--dry-run",
                    "--skip-preflight",
                ]
            )
            self.assertTrue((work_dir / "runtime" / "video_worker_python.py").is_file())
            recipe = json.loads(
                (REPO_ROOT / "configs" / "recipe_stages.json").read_text(encoding="utf-8")
            )
            for stage in recipe["stages"]:
                stage_dir = work_dir / stage["id"]
                self.assertTrue((stage_dir / "reward.json").is_file())
                self.assertTrue((stage_dir / "worker.json").is_file())
                self.assertTrue((stage_dir / "auxiliary.json").is_file())
                self.assertTrue((stage_dir / f"train_e{stage['num_epochs']}.json").is_file())
                if stage["parent_stage"] is not None:
                    self.assertTrue((stage_dir / "resume_stage.json").is_file())

    def test_evaluate_default_args(self):
        injected = evaluate.apply_default_eval_args(["--split", "test"])
        self.assertIn("--seed", injected)
        self.assertEqual(injected[injected.index("--seed") + 1], "1295")
        self.assertIn("--replication_times", injected)
        self.assertEqual(injected[injected.index("--replication_times") + 1], "1")

        explicit = evaluate.apply_default_eval_args(
            ["--seed", "1234", "--replication_times", "20"]
        )
        self.assertEqual(explicit, ["--seed", "1234", "--replication_times", "20"])

        help_args = evaluate.apply_default_eval_args(["--help"])
        self.assertEqual(help_args, ["--help"])

    def test_top_level_and_core_scripts_compile(self):
        targets = [
            REPO_ROOT / "evaluate.py",
            REPO_ROOT / "train.py",
            REPO_ROOT / "scripts" / "evaluate_ddpo_text.py",
            REPO_ROOT / "scripts" / "evaluation_utils.py",
            REPO_ROOT / "scripts" / "train_ddpo_text.py",
            REPO_ROOT / "scripts" / "train_from_scratch.py",
            REPO_ROOT / "scripts" / "run_train_worker.py",
            REPO_ROOT / "scripts" / "motionreward_bridge.py",
            REPO_ROOT / "scripts" / "calibrate_motionreward.py",
            REPO_ROOT / "scripts" / "cogvideo_prior_worker.py",
            REPO_ROOT / "scripts" / "video_landmark_worker.py",
            REPO_ROOT / "scripts" / "build_paper_smpl_asset.py",
            REPO_ROOT / "mld" / "ddpo" / "cogvideo_prior.py",
            REPO_ROOT / "mld" / "ddpo" / "motionreward_alternating.py",
            REPO_ROOT / "mld" / "ddpo" / "rewards.py",
            REPO_ROOT / "mld" / "ddpo" / "paper_rendering.py",
        ]
        for target in targets:
            self.assertTrue(target.is_file(), f"Missing file: {target}")
            py_compile.compile(str(target), doraise=True)


@unittest.skipIf(np is None, "NumPy is required for DDPO advantage tests")
class DDPOAdvantagesTest(unittest.TestCase):
    def test_global_and_prompt_rloo_advantages(self):
        rewards = np.array([1.0, 3.0, 2.0, 6.0], dtype=np.float64)
        global_adv = estimate_advantages(rewards, estimator="global")
        self.assertAlmostEqual(float(global_adv.mean()), 0.0, places=6)
        self.assertAlmostEqual(float(global_adv.std()), 1.0, places=5)

        rloo_adv = estimate_advantages(
            rewards,
            estimator="prompt_rloo",
            group_ids=[0, 0, 1, 1],
            expected_group_size=2,
        )
        self.assertAlmostEqual(float(rloo_adv.mean()), 0.0, places=6)
        self.assertLess(rloo_adv[0], rloo_adv[1])
        self.assertLess(rloo_adv[2], rloo_adv[3])


if __name__ == "__main__":
    unittest.main()
