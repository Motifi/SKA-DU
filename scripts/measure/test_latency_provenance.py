"""Ensure unverified historical WSR is not paired with timed checkpoints."""
import unittest

from measure_parallel_latency_K30 import learned_reference_row


class LearnedReferenceProvenanceTests(unittest.TestCase):
    def test_separate_reference_from_other_checkpoint(self):
        source = {"path": "historical.csv", "row": "historical model"}
        result = learned_reference_row(
            "Sparse unfolding",
            {"checkpoint_path": "other/best.pt", "head_pipeline": {"mean_ms": 3.2}},
            {}, 185.08, source,
        )
        self.assertIsNone(result["wsr_K30"])
        self.assertIsNone(result["wsr_source"])
        self.assertFalse(result["wsr_checkpoint_match"])
        self.assertEqual(result["checkpoint_path"], "other/best.pt")
        self.assertEqual(result["unpaired_reference_wsr"], 185.08)
        self.assertEqual(result["unpaired_reference_wsr_source"], source)
        self.assertEqual(result["cpu_multithread_ms"], 3.2)

    def test_deepfp_gpu_checkpoint_and_missing_reference(self):
        result = learned_reference_row(
            "DeepFP-CF", {}, {"checkpoint_path": "other/fp.pt"}, None, None
        )
        self.assertIsNone(result["wsr_K30"])
        self.assertFalse(result["wsr_checkpoint_match"])
        self.assertEqual(result["checkpoint_path"], "other/fp.pt")
        self.assertIsNone(result["unpaired_reference_wsr_source"])


if __name__ == "__main__":
    unittest.main()
