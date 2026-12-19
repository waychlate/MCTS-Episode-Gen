import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from dashboard.data import (discover_datasets, manifest, orphan_visuals,
                            overlapping_seeds, summarize, ttc_jumps, visual_metadata)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / "sample"

    def episode(self, split="train", number=1, seed=1000, frames=3):
        directory = self.dataset / split
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"episode_{number:04d}_data.csv"
        pd.DataFrame(dict(seed=[seed]*3, episode=[number]*3, step=[0, 1, 2],
                          lane_id=[0, 0, 1], action=[1, 2, 3], target_speed=[30]*3,
                          obs_ttc=[15., 1.2, 3.], vx=[3.]*3, vy=[4.]*3,
                          reward=[.1, .2, .3], crashed=[0]*3)).to_csv(path, index=False)
        np.savez_compressed(str(path).replace("_data.csv", "_visuals.npz"),
                            visuals=np.zeros((frames, 4, 8, 3), dtype=np.uint8))
        return path

    def test_summary_alignment_and_metrics(self):
        path = self.episode()
        summary = summarize(manifest(self.dataset), self.dataset)
        row = summary.iloc[0]
        self.assertEqual(row.issues, "")
        self.assertEqual(row.mean_speed, 5)
        self.assertAlmostEqual(row.total_reward, .6)
        self.assertEqual(row.min_ttc, 1.2)
        self.assertEqual(row.lane_changes, 1)
        self.assertEqual(row.frames, 3)
        self.assertEqual(visual_metadata(str(path).replace("_data.csv", "_visuals.npz")), (3, 4, 8, 3))
        self.assertEqual(discover_datasets(self.root), [self.dataset])
        self.assertEqual(discover_datasets(self.dataset), [self.dataset])

    def test_mismatch_missing_pair_orphan_and_seed_overlap(self):
        self.episode(frames=2)
        path = self.episode(split="test", number=2)
        Path(str(path).replace("_data.csv", "_visuals.npz")).unlink()
        orphan = self.dataset / "test" / "episode_0099_visuals.npz"
        np.savez_compressed(orphan, visuals=np.zeros((1, 4, 8, 3), dtype=np.uint8))
        files = manifest(self.dataset)
        summary = summarize(files, self.dataset)
        self.assertTrue(summary.issues.str.contains("Frame/row count mismatch").any())
        self.assertTrue(summary.issues.str.contains("Missing visuals").any())
        self.assertEqual(orphan_visuals(files), [str(orphan)])
        self.assertEqual(overlapping_seeds(summary), [1000])

    def test_bad_csv_and_visuals_do_not_break_index(self):
        path = self.episode()
        pd.DataFrame({"step": [0]}).to_csv(path, index=False)
        Path(str(path).replace("_data.csv", "_visuals.npz")).write_bytes(b"bad zip")
        row = summarize(manifest(self.dataset), self.dataset).iloc[0]
        self.assertFalse(row.valid_csv)
        self.assertIn("Missing columns", row.issues)
        self.assertIn("Visuals:", row.issues)

    def test_nonfinite_and_bad_steps_are_flagged(self):
        path = self.episode()
        df = pd.read_csv(path)
        df.loc[1, "step"] = 9
        df.loc[1, "obs_ttc"] = np.nan
        df.to_csv(path, index=False)
        row = summarize(manifest(self.dataset), self.dataset).iloc[0]
        self.assertEqual(row.missing_values, 1)
        self.assertIn("Non-finite", row.issues)
        self.assertIn("consecutive", row.issues)

    def test_flat_dataset_beside_split_dataset_is_discovered_separately(self):
        self.episode()
        flat = self.root / "flat"
        flat.mkdir()
        (flat / "episode_0001_data.csv").write_text(self.episode(number=2).read_text())
        self.assertEqual(discover_datasets(self.root), [flat, self.dataset])
        self.assertEqual(discover_datasets(flat), [flat])

    def test_ttc_jumps_finds_large_changes_and_lane_changes(self):
        path = str(self.episode())  # obs_ttc 15 -> 1.2 -> 3, lane 0 -> 0 -> 1
        jumps = ttc_jumps([path], 1.8)
        self.assertEqual(jumps[["row", "before", "after", "lane_change", "speed_change"]].values.tolist(),
                         [[1, 15., 1.2, False, False], [2, 1.2, 3., True, False]])
        self.assertEqual(len(ttc_jumps([path], 5)), 1)
        self.assertTrue(ttc_jumps([path], 20).empty)


if __name__ == "__main__":
    unittest.main()
