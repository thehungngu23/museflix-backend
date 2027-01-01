"""LightGBM models train tren du lieu that (lane A, 01/01/2027).

Kiem: schema khop feature tung engine, model files ton tai khi
trained=true, inference hybrid chay that khi season_n>=5 va guard
statistical khi mau mua <5. Khong kiem chat luong du doan o day —
validation/test holdout metrics nam trong schema + data/train_results.json.
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

from engines import cards_engine, corners_engine, goals_engine  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODELS = os.path.join(ROOT, "models")

CASES = {
    "goals": (goals_engine, goals_engine.GOALS_LGB_FEATURES, {
        "league": {"home_goals": 1.5, "away_goals": 1.2},
        "home": {"season": {"gf": 2.0, "ga": 1.0, "n": 20},
                 "venue": {"gf": 2.2, "ga": 0.9, "n": 10},
                 "recent": {"gf": 1.9, "ga": 1.1, "n": 10},
                 "shots_for": 14.0, "shots_against": 10.0},
        "away": {"season": {"gf": 1.1, "ga": 1.7, "n": 20},
                 "venue": {"gf": 1.0, "ga": 1.9, "n": 10},
                 "recent": {"gf": 1.2, "ga": 1.6, "n": 10},
                 "shots_for": 11.0, "shots_against": 13.0},
    }, "hybrid_dixon_coles_lgb", "statistical_dixon_coles"),
    "corners": (corners_engine, corners_engine.CORNERS_LGB_FEATURES, {
        "league": {"home_corners": 5.3, "away_corners": 4.5},
        "home": {"season": {"cf": 6.2, "ca": 4.2, "n": 20},
                 "venue": {"cf": 6.6, "ca": 4.0, "n": 10},
                 "recent": {"cf": 6.0, "ca": 4.4, "n": 10},
                 "shots_for": 14.0},
        "away": {"season": {"cf": 4.3, "ca": 5.8, "n": 20},
                 "venue": {"cf": 4.0, "ca": 6.2, "n": 10},
                 "recent": {"cf": 4.5, "ca": 5.6, "n": 10},
                 "shots_for": 11.0},
    }, "hybrid_poisson_lgb", "statistical_poisson"),
    "cards": (cards_engine, cards_engine.CARDS_LGB_FEATURES, {
        "league": {"home_cards": 1.9, "away_cards": 2.1, "fouls": 11.0},
        "home": {"season": {"cf": 1.8, "ca": 2.0, "ff": 10.5, "n": 20},
                 "venue": {"cf": 1.7, "ca": 2.1, "ff": 10.2, "n": 10},
                 "recent": {"cf": 2.0, "ca": 1.9, "ff": 11.0, "n": 10}},
        "away": {"season": {"cf": 2.4, "ca": 1.7, "ff": 12.5, "n": 20},
                 "venue": {"cf": 2.6, "ca": 1.6, "ff": 13.0, "n": 10},
                 "recent": {"cf": 2.5, "ca": 1.8, "ff": 12.8, "n": 10}},
        "referee": {"avg_cards": 4.4, "avg_fouls": 23.0, "n": 15},
    }, "hybrid_poisson_lgb", "statistical_poisson"),
}


class TestLgbModels(unittest.TestCase):
    def test_schemas_match_engine_features(self):
        for name, (_eng, features, _ctx, _hy, _st) in CASES.items():
            path = os.path.join(MODELS, f"{name}_lgb_schema.json")
            with open(path, encoding="utf-8") as fh:
                schema = json.load(fh)
            self.assertEqual(schema["features"], features, name)
            self.assertIn("validation", schema, name)
            if schema["trained"]:
                for side in ("home", "away"):
                    model = os.path.join(MODELS,
                                         schema["model_files"][side])
                    self.assertTrue(os.path.isfile(model), model)
                    self.assertGreater(os.path.getsize(model), 10_000)

    @unittest.skipUnless(goals_engine._HAS_LGB, "lightgbm chua cai")
    def test_hybrid_inference_and_early_season_guard(self):
        import copy
        for name, (eng, _features, ctx, hybrid, statistical) in \
                CASES.items():
            with open(os.path.join(MODELS, f"{name}_lgb_schema.json"),
                      encoding="utf-8") as fh:
                trained = json.load(fh)["trained"]
            f = eng.forecast(copy.deepcopy(ctx))
            if trained:
                self.assertEqual(f.model_mode, hybrid, name)
                self.assertTrue(any("LightGBM" in n for n in f.notes),
                                name)
            early = copy.deepcopy(ctx)
            early["home"]["season"]["n"] = 3
            early["away"]["season"]["n"] = 3
            f_early = eng.forecast(early)
            self.assertEqual(f_early.model_mode, statistical, name)


if __name__ == "__main__":
    unittest.main()
