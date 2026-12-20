import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.plot_results import main


class TestPlotResults(unittest.TestCase):
    def test_worst_cases_are_reported_per_configuration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            configs = {
                "bad": {"method": "dbscan", "parameters": {"dimensions": "xy", "eps": 0.6, "min_samples": 3}},
                "good": {"method": "dbscan", "parameters": {"dimensions": "xy", "eps": 0.25, "min_samples": 3}},
            }
            (root / "metadata.json").write_text(json.dumps({
                "configurations": configs, "scenarios": {"s": {"vessels": {"1": "day cruiser"}}},
            }))
            rows, vessel_rows, clusters = [], [], []
            for config_id, values in (("bad", [0.1, 0.2, 0.3]),
                                      ("good", [0.8, 0.9, 0.95])):
                for offset, precision in enumerate(values):
                    frame = 518 + offset
                    rows.append(dict(scenario_id="s", source_index=frame,
                                     config_id=config_id, n_points=20, n_clusters=2,
                                     b3_precision=precision, b3_recall=0.8, runtime_ms=1))
                    vessel_rows.append(dict(scenario_id="s", source_index=frame,
                                            config_id=config_id, vessel_id=1,
                                            n_vessel_points=10, n_clusters=1,
                                            b3_precision=precision, b3_recall=0.8))
                    clusters.append(dict(scenario_id="s", source_index=frame,
                                         config_id=config_id, vessel_id=1,
                                         cluster_id=1, n_cluster_points=20,
                                         n_scored_points=20, n_vessel_points=10,
                                         n_background_points=10, n_other_vessel_points=0,
                                         n_ambiguous_points=0, vessel_purity=precision))
            pd.DataFrame(rows).to_csv(root / "frame_metrics.csv", index=False)
            pd.DataFrame(vessel_rows).to_csv(root / "vessel_metrics.csv", index=False)
            pd.DataFrame(clusters).to_csv(root / "cluster_contamination.csv", index=False)
            main(root)
            out = root / "plots/s"
            self.assertTrue((out / "04_precision_variability.pdf").exists())
            self.assertTrue((out / "05_contamination_by_config.pdf").exists())
            tails = pd.read_csv(out / "precision_tail_by_config.csv").set_index("config_id")
            self.assertEqual(set(tails.index), {"bad", "good"})
            self.assertAlmostEqual(tails.loc["bad", "precision_min"], 0.1)
            self.assertAlmostEqual(tails.loc["good", "precision_min"], 0.8)
            worst = pd.read_csv(out / "worst_cluster_by_config.csv")
            self.assertEqual(set(worst.config_id), {"bad", "good"})
            self.assertEqual(len(worst), 2)

    def test_multiple_scenarios_and_missing_vessel(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            configs = {"dbscan_xy_01": {
                "method": "dbscan",
                "parameters": {"dimensions": "xy", "eps": 0.4, "min_samples": 3},
            }}
            meta = {"configurations": configs, "scenarios": {
                "a": {"vessels": {"1": "day cruiser", "2": "kayak"}},
                "b": {"vessels": {"3": "other vessel"}},
            }}
            (folder / "metadata.json").write_text(json.dumps(meta))
            pd.DataFrame([
                dict(scenario_id=s, source_index=518, config_id="dbscan_xy_01",
                     n_points=100, n_clusters=10, b3_precision=p, b3_recall=p/2, runtime_ms=1.5)
                for s, p in (("a", 0.9), ("b", 0.7))
            ]).to_csv(folder / "frame_metrics.csv", index=False)
            pd.DataFrame([
                dict(scenario_id="a", source_index=518, config_id="dbscan_xy_01", vessel_id=1,
                     n_vessel_points=20, n_clusters=2, b3_precision=0.9, b3_recall=0.5),
                dict(scenario_id="a", source_index=518, config_id="dbscan_xy_01", vessel_id=2,
                     n_vessel_points=0, n_clusters=0, b3_precision=None, b3_recall=None),
                dict(scenario_id="b", source_index=518, config_id="dbscan_xy_01", vessel_id=3,
                     n_vessel_points=10, n_clusters=4, b3_precision=0.7, b3_recall=0.35),
            ]).to_csv(folder / "vessel_metrics.csv", index=False)
            pd.DataFrame([dict(
                scenario_id="a", source_index=518, config_id="dbscan_xy_01",
                vessel_id=1, cluster_id=7, n_cluster_points=21,
                n_scored_points=20, n_vessel_points=14,
                n_background_points=6, n_other_vessel_points=0,
                n_ambiguous_points=1, vessel_purity=0.7,
            )]).to_csv(folder / "cluster_contamination.csv", index=False)
            main(folder)
            self.assertTrue((folder / "plots/a/05_contamination_by_config.pdf").exists())
            worst = pd.read_csv(folder / "plots/a/cluster_contamination_cases.csv")
            self.assertAlmostEqual(worst.iloc[0].precision_loss_points, 4.2)
            self.assertEqual(int(worst.iloc[0].annotated_frame_index), 0)
            tail = pd.read_csv(folder / "plots/a/precision_tail_by_config.csv")
            self.assertEqual(len(tail), 1)
            self.assertAlmostEqual(tail.iloc[0].precision_min, 0.9)
            self.assertEqual(int(tail.iloc[0].worst_source_index), 518)
            worst_per_config = pd.read_csv(folder / "plots/a/worst_cluster_by_config.csv")
            self.assertEqual(len(worst_per_config), 1)
            summary = pd.read_csv(folder / "plots/config_summary.csv").set_index("scenario_id")
            self.assertEqual(summary.loc["a", "clusters_per_vessel"], 2)
            self.assertAlmostEqual(summary.loc["a", "b3_recall"], 0.45)
            self.assertEqual(summary.loc["b", "clusters_per_vessel"], 4)
            for scenario in ("a", "b"):
                for prefix in ("01_precision_recall", "02_vessel_fragmentation",
                               "03_runtime", "04_precision_variability"):
                    self.assertTrue((folder / "plots" / scenario / f"{prefix}.pdf").is_file())
                    self.assertTrue((folder / "plots" / scenario / f"{prefix}.png").is_file())
                self.assertFalse((folder / "plots" / scenario / "02_precision_total_clusters.png").exists())
                self.assertFalse((folder / "plots" / scenario / "05_frame_quality.png").exists())
                self.assertTrue((folder / "plots" / scenario / "frame_precision_cases.csv").exists())
