import csv
import json
import tempfile
import unittest
from pathlib import Path

from app.prepare_model import BASE_MODEL, select_adapter


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        evaluation = self.root / "results/evaluation"
        evaluation.mkdir(parents=True)
        with (evaluation / "model_comparison.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["model", "bertscore_f1", "rougeL", "bleu"])
            writer.writeheader()
            writer.writerows([
                {"model": "lora", "bertscore_f1": .91, "rougeL": .41, "bleu": 25},
                {"model": "qlora", "bertscore_f1": .90, "rougeL": .39, "bleu": 23},
                {"model": "lora_test", "bertscore_f1": 1, "rougeL": 1, "bleu": 100},
            ])
        self.adapter = self.root / "models/lora/adapter"
        self.adapter.mkdir(parents=True)
        (self.adapter / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": BASE_MODEL,
        }))
        # Empty fixture for existence checks only; never loaded as a trained model.
        (self.adapter / "adapter_model.safetensors").touch()
        (self.root / "results/lora").mkdir()
        self.metrics = self.root / "results/lora/metrics.json"
        self.metrics.write_text(json.dumps({"test_mode": False, "completed_epoch": 10}))

    def test_select_full_quality_winner(self):
        adapter, row = select_adapter(self.root)
        self.assertEqual(adapter, self.adapter)
        self.assertEqual(row["model"], "lora")

    def test_missing_winner_does_not_fall_back(self):
        (self.adapter / "adapter_model.safetensors").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing trained adapter"):
            select_adapter(self.root)

    def test_incomplete_training_rejected(self):
        self.metrics.write_text(json.dumps({"test_mode": False, "completed_epoch": 2}))
        with self.assertRaisesRegex(ValueError, "completed full training"):
            select_adapter(self.root)


if __name__ == "__main__":
    unittest.main()
