"""Hồi quy Villa -1 H1 @9.5 (02/01/2027): alt-line một phía,
opposite rỗng -> devig chuẩn hoá p_market=1.0, p_raw 10,12% bị
blend lên 94,35%, edge +797%. Vá: một phía thì p_market=1/odd,
ranker guard p_market/p_cal phi lý + loại cứng EV>60%."""
import unittest

from src.core.confidence_scorer import devig_odds
from src.core.ranker import calibrated_probs, rank_candidates


class TestAltlineDevigGuard(unittest.TestCase):
    def test_devig_one_sided_is_raw_implied(self):
        self.assertAlmostEqual(devig_odds(9.5, []), 1 / 9.5)
        self.assertAlmostEqual(devig_odds(9.5, None), 1 / 9.5)

    def test_devig_pair_still_devigs(self):
        p = devig_odds(9.5, [1.08])
        self.assertLess(p, 1 / 9.5)
        self.assertGreater(p, 0.09)

    def test_devig_incomplete_pair_not_inflated(self):
        # Cửa đối ứng giá khổng lồ = cặp thiếu cửa thật.
        self.assertAlmostEqual(devig_odds(9.5, [500.0]), 1 / 9.5)

    def test_villa_case_calibration_sane(self):
        cand = {"odd": 9.5, "p_raw": 0.1012, "p_win": 0.1012,
                "p_push": 0.05, "p_lose": 0.8488, "alpha": 0.45,
                "p_market": 0.999, "p_implied": 0.999}
        cal = calibrated_probs(cand)
        self.assertLess(cal["p_cal"], 0.15)
        self.assertGreater(cal["p_cal"], 0.08)

    def test_ranker_rejects_implausible_edge(self):
        bad = {"market": "HDC", "period": "H1", "selection": "away",
               "side": "away", "line": -1.0, "odd": 9.5,
               "p_raw": 0.95, "p_win": 0.95, "p_push": 0.01,
               "p_lose": 0.04, "alpha": 1.0, "p_market": 0.10,
               "engine": "goals", "bookmaker": "1xBet"}
        good = {"market": "OU", "period": "FT", "selection": "over",
                "side": "over", "line": 2.5, "odd": 1.95,
                "p_raw": 0.52, "p_win": 0.52, "p_push": 0.0,
                "p_lose": 0.48, "alpha": 0.45, "p_market": 0.50,
                "engine": "goals", "bookmaker": "SBOBET"}
        res = rank_candidates([bad, good], {"phase": "LINEUP_CONFIRMED"})
        pick = res.get("pick") or {}
        self.assertNotEqual(pick.get("odd"), 9.5)
        reasons = " ".join(f.get("reason", "")
                           for f in res.get("filtered", []))
        self.assertIn("phi lý", reasons)


if __name__ == "__main__":
    unittest.main()
