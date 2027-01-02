"""Chống tái phát file trùng nhiệm vụ (Sếp chốt 23:12 01/01/2027).

Đường chuẩn duy nhất:
- Worker: src/worker.py (fixtures + snapshot mode), không worker.py gốc.
- API/routing: src/api.py (FastAPI), không package src/api/routes.py;
  logic slate/sổ ở src/service.py.
- Chấm điểm: src/core/confidence_scorer.py; chọn kèo:
  src/core/ranker.py select_top_picks (scorer không có bản riêng).
"""
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)


class TestImportGraph(unittest.TestCase):
    def test_no_duplicate_files(self):
        self.assertFalse(os.path.exists(os.path.join(ROOT, "worker.py")))
        self.assertFalse(os.path.isdir(os.path.join(ROOT, "src", "api")))
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "src", "worker.py")))
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "src", "api.py")))
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "src", "service.py")))

    def test_single_select_top_picks_in_ranker(self):
        from src.core import confidence_scorer, ranker
        self.assertFalse(hasattr(confidence_scorer, "select_top_picks"))
        self.assertTrue(callable(ranker.select_top_picks))
        self.assertTrue(callable(confidence_scorer.calculate_confidence_score))
        import src.pipeline as pipeline
        # Pipeline dùng rank_candidates duy nhất, không gọi wrapper
        # select_top_picks song song (Sếp chốt 23:20 01/01/2027).
        self.assertIs(pipeline.rank_candidates, ranker.rank_candidates)
        self.assertFalse(hasattr(pipeline, "select_top_picks"))
        self.assertFalse(hasattr(pipeline.MusePredictionPipeline,
                                 "_dict_to_candidate"))

    def test_worker_snapshot_mode_merged(self):
        from src import worker
        self.assertTrue(callable(worker.run_once))            # fixtures
        self.assertTrue(callable(worker.run_snapshot_once))   # snapshot
        self.assertTrue(callable(worker.due_snapshot_actions))

    def test_service_without_routing(self):
        from src.service import PredictionService
        svc = PredictionService()
        status, payload = svc.register(
            {"match_id": "m1", "kickoff": 1800000000,
             "now": 1800000000 - 7 * 3600})
        self.assertEqual(status, 200)
        self.assertTrue(payload["in_ledger"])


if __name__ == "__main__":
    unittest.main()
