import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import run_experiment


class TestPipelineSmall(unittest.TestCase):
    def test_small_run_produces_results_and_beats_chance(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = run_experiment(n_patients=500, epochs=25,
                                     root=Path(tmp))
            self.assertTrue((Path(tmp) / "results" / "results.json").exists())
            for img in results["images"]:
                self.assertTrue((Path(tmp) / img).exists(), img)
            self.assertGreater(results["temporal_mlp"]["roc_auc"], 0.75)
            self.assertGreater(results["news2_style_baseline"]["roc_auc"], 0.6)
            self.assertEqual(results["n_features"], 47)
            split = results["split_patients"]
            self.assertEqual(sum(split.values()), 500)


if __name__ == "__main__":
    unittest.main()
