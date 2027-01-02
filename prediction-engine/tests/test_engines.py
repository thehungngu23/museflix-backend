"""Lane B tests: 3 independent engines + devig/calibration.

Run:  python3 -m unittest discover -s tests -v     (from engine root)
or:   python3 tests/test_engines.py
Stdlib only.
"""

import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from core import devig  # noqa: E402
from engines import cards_engine, corners_engine, goals_engine  # noqa: E402

GOALS_CTX = {
    "league": {"home_goals": 1.45, "away_goals": 1.15},
    "home": {
        "season": {"gf": 2.0, "ga": 0.9, "xgf": 1.9, "xga": 1.0, "n": 24},
        "venue": {"gf": 2.3, "ga": 0.7, "n": 12},
        "recent": {"gf": 1.8, "ga": 1.1, "n": 10},
        "elo": 1700, "ppda": 9.5, "possession": 58,
    },
    "away": {
        "season": {"gf": 1.0, "ga": 1.7, "xgf": 1.1, "xga": 1.6, "n": 24},
        "venue": {"gf": 0.8, "ga": 2.0, "n": 12},
        "recent": {"gf": 1.2, "ga": 1.5, "n": 10},
        "elo": 1550, "ppda": 13.0, "possession": 42,
    },
}

# Golden Norwich (home) vs Lincoln (away).
# Given fact (Sep, 01/01/2027): Lincoln concede 8.1 corners/match in the
# full-season away split; expected difference ~2.54, market line 2.5.
# The other rates below are scenario inputs chosen to represent that
# fixture, NOT claimed real team stats.  The old short-sample model
# produced diff ~0.5 and claimed W59%; the new engine must land near
# the market difference and near a coin-flip on the -2.5 line.
NORWICH_LINCOLN_CTX = {
    "league": {"home_corners": 5.5, "away_corners": 4.7},
    "home": {
        "season": {"cf": 6.4, "ca": 4.3, "n": 24},
        "venue": {"cf": 6.9, "ca": 4.0, "n": 12},
        "recent": {"cf": 6.1, "ca": 4.5, "n": 10},
    },
    "away": {
        "season": {"cf": 4.1, "ca": 6.6, "n": 24},
        "venue": {"cf": 3.7, "ca": 8.1, "n": 12},  # <- given: 8.1 away
        "recent": {"cf": 3.9, "ca": 6.9, "n": 10},
    },
    "market": {"corner_hdc_line": -2.5},
}

CARDS_CTX = {
    "home": {"season": {"cf": 1.7, "ca": 1.9, "ff": 10.5, "n": 24},
             "venue": {"cf": 1.5, "ca": 1.8, "ff": 10.0, "n": 12},
             "recent": {"cf": 1.9, "ca": 2.0, "ff": 11.0, "n": 10}},
    "away": {"season": {"cf": 2.3, "ca": 1.6, "ff": 12.5, "n": 24},
             "venue": {"cf": 2.5, "ca": 1.5, "ff": 13.0, "n": 12},
             "recent": {"cf": 2.2, "ca": 1.7, "ff": 12.0, "n": 10}},
    "referee": {"avg_cards": 5.0, "n": 16},
    "derby": True,
}


def assert_triple(case, triple):
    case.assertEqual(len(triple), 3)
    case.assertAlmostEqual(sum(triple), 1.0, places=9)
    for p in triple:
        case.assertGreaterEqual(p, -1e-12)
        case.assertLessEqual(p, 1.0 + 1e-12)


class TestGoalsEngine(unittest.TestCase):
    def setUp(self):
        self.f = goals_engine.forecast(GOALS_CTX)

    def test_dixon_coles_matrix_sums_to_one(self):
        for mat in (self.f.score_matrix_ft, self.f.score_matrix_h1):
            self.assertAlmostEqual(sum(sum(r) for r in mat), 1.0, places=9)

    def test_rho_lifts_low_score_draws_vs_independent_poisson(self):
        dc = goals_engine.score_matrix(1.3, 1.1, rho=-0.08)
        ind = goals_engine.score_matrix(1.3, 1.1, rho=0.0)
        self.assertGreater(dc[0][0] + dc[1][1], ind[0][0] + ind[1][1])

    def test_1x2_btts_sum_to_one(self):
        total = sum(self.f.prob_1x2(s)[0] for s in ("home", "draw", "away"))
        self.assertAlmostEqual(total, 1.0, places=9)
        yes = self.f.prob_btts("FT", "yes")[0]
        no = self.f.prob_btts("FT", "no")[0]
        self.assertAlmostEqual(yes + no, 1.0, places=9)
        self.assertGreater(self.f.prob_1x2("home")[0], self.f.prob_1x2("away")[0])

    def test_hdc_quarter_line_splits_into_two_half_stakes(self):
        quarter = self.f.prob_hdc("home", -0.25)
        lo = self.f.prob_hdc("home", -0.5)
        hi = self.f.prob_hdc("home", 0.0)
        for i in range(3):
            self.assertAlmostEqual(quarter[i], 0.5 * (lo[i] + hi[i]), places=12)
        # -0.25 with a draw = half push + half lose, so p_push > 0.
        self.assertGreater(quarter[1], 0.0)
        assert_triple(self, quarter)

    def test_integer_line_pushes_and_ou_quarter(self):
        self.assertGreater(self.f.prob_hdc("home", -1.0)[1], 0.0)  # win by 1 pushes
        self.assertGreater(self.f.prob_ou(3.0)[1], 0.0)            # exactly 3 pushes
        assert_triple(self, self.f.prob_ou(2.25))
        assert_triple(self, self.f.prob_ou(2.75, side="under"))
        over = self.f.prob_ou(2.5, side="over")
        under = self.f.prob_ou(2.5, side="under")
        self.assertAlmostEqual(over[0], under[2], places=12)

    def test_h1_mu_is_share_of_ft(self):
        self.assertAlmostEqual(self.f.mu_home_h1, 0.44 * self.f.mu_home_ft, places=9)
        self.assertLess(self.f.mu_home_h1 + self.f.mu_away_h1,
                        self.f.mu_home_ft + self.f.mu_away_ft)

    def test_missing_data_is_reported_not_hidden(self):
        f = goals_engine.forecast({"home": {}, "away": {}})
        self.assertEqual(f.data_quality, 0.0)
        self.assertTrue(any("thieu" in n for n in f.notes))
        self.assertIn("statistical", f.model_mode)  # no fake LightGBM claim

    def test_half_time_conditioning(self):
        ctx = dict(GOALS_CTX)
        ctx["phase"] = "HALF_TIME"
        ctx["live"] = {"minute": 45, "home_score": 1, "away_score": 0,
                       "ht_home_score": 1, "ht_away_score": 0,
                       "home_xg": 1.2, "away_xg": 0.2}
        f = goals_engine.forecast(ctx)
        self.assertEqual(f.mu_home_h1, 1.0)          # H1 settled
        self.assertGreater(f.mu_home_ft, 1.0)        # 2H still to come
        # Lane D: H1 da chot khong con ma tran suy bien de dinh gia.
        with self.assertRaises(ValueError):
            f.prob_1x2("home", "H1")
        self.assertGreater(f.prob_1x2("home", "FT")[0], 0.5)

    def test_run_goals_engine_demo_contract(self):
        # Contract code Sep gui 22:59 01/01/2027: Dixon-Coles,
        # candidates tuong thich BetCandidate, thieu opening thi None.
        ctx = {
            "phase": "LINEUP_CONFIRMED",
            "league": {"home_goals": 1.52, "away_goals": 1.22},
            "home": {
                "season": {"gf": 1.75, "ga": 1.10, "xgf": 1.82,
                           "xga": 1.05, "n": 22},
                "venue": {"gf": 2.00, "ga": 0.90, "xgf": 2.05,
                          "xga": 0.92, "n": 11},
                "recent": {"gf": 1.80, "ga": 1.00, "xgf": 1.90,
                           "xga": 0.95, "n": 5},
                "elo": 1640.0, "att_shock": 0.0, "def_shock": 0.0,
            },
            "away": {
                "season": {"gf": 1.15, "ga": 1.55, "xgf": 1.10,
                           "xga": 1.60, "n": 22},
                "venue": {"gf": 0.95, "ga": 1.75, "xgf": 0.92,
                          "xga": 1.78, "n": 11},
                "recent": {"gf": 1.00, "ga": 1.60, "xgf": 1.05,
                           "xga": 1.65, "n": 5},
                "elo": 1510.0, "att_shock": 0.12, "def_shock": 0.10,
            },
            "weather": {"heavy_rain": False, "wind_kmh": 17.0},
            "h2h": {"home_gf": 1.8, "away_gf": 1.2, "n": 5},
            "market": {"total_goals_line": 2.5, "goal_hdc_line": -0.75},
        }
        odds = [
            {"market_group": "HDC", "sub_type": "HDC", "period": "FT",
             "side": "HOME", "line": -0.75, "odds": 1.92,
             "opposite_odds": [1.98], "opening_odds": 2.00},
            {"market_group": "OU", "sub_type": "OU", "period": "H1",
             "side": "OVER", "line": 1.0, "odds": 1.86,
             "opposite_odds": [2.02]},
            {"market_group": "BTTS", "sub_type": "BTTS", "period": "FT",
             "side": "YES", "odds": 1.90, "opposite_odds": [1.90]},
        ]
        res = goals_engine.run_goals_engine(ctx, odds)
        self.assertEqual(res["engine"], "goals_engine")
        self.assertIn(res["model_mode"], ("statistical_dixon_coles",
                                          "hybrid_dixon_coles_lgb"))
        self.assertGreater(res["mu"]["home_ft"], res["mu"]["away_ft"])
        self.assertEqual(len(res["candidates"]), 3)
        self.assertTrue(res["candidates"][0]["is_quarter_line"])
        self.assertIsNone(res["candidates"][1]["opening_odds"])
        # BTTS Yes di cung Xiu 2.5 duoc (1-1): khong gan OVER_GOALS
        self.assertEqual(res["candidates"][2]["conflict_tags"], ["BTTS_YES"])
        ft = res["probabilities"]["FT"]
        self.assertAlmostEqual(
            ft["1x2_home"] + ft["1x2_draw"] + ft["1x2_away"], 1.0, places=3)
        self.assertAlmostEqual(ft["btts_yes"] + ft["btts_no"], 1.0, places=3)

    def test_run_goals_engine_half_time_settles_h1(self):
        ctx = dict(GOALS_CTX)
        ctx["phase"] = "HALF_TIME"
        ctx["live"] = {"minute": 45, "home_score": 1, "away_score": 0,
                       "ht_home_score": 1, "ht_away_score": 0,
                       "h1_home_xg": 1.2, "h1_away_xg": 0.2}
        res = goals_engine.run_goals_engine(ctx, [
            {"market_group": "OU", "sub_type": "OU", "period": "H1",
             "side": "OVER", "line": 0.5, "odds": 1.90,
             "opposite_odds": [1.90]},
            {"market_group": "OU", "sub_type": "OU", "period": "FT",
             "side": "OVER", "line": 2.5, "odds": 1.90,
             "opposite_odds": [1.90]}])
        self.assertIn("FT", res["probabilities"])
        self.assertNotIn("H1", res["probabilities"])  # H1 da chot
        self.assertEqual(len(res["candidates"]), 1)
        self.assertEqual(res["candidates"][0]["period"], "FT")

    def test_no_smart_quotes_in_goals_engine(self):
        path = os.path.join(os.path.dirname(__file__), "..", "src",
                            "engines", "goals_engine.py")
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        for ch in ("\u201c", "\u201d", "\u2018", "\u2019"):
            self.assertNotIn(ch, src)


class TestCornersEngine(unittest.TestCase):
    def test_bivariate_poisson_grid_sums_to_one(self):
        # Ban Sep gui 22:58 01/01/2027: Bivariate Poisson rho=-0.025
        # thay Negative Binomial ban cu.
        grid = corners_engine._build_bivariate_corner_grid(6.5, 4.2)
        self.assertAlmostEqual(sum(sum(r) for r in grid), 1.0, places=9)
        pmf = corners_engine.poisson_pmf(5.5)
        self.assertAlmostEqual(sum(pmf), 1.0, places=9)
        mean = sum(k * p for k, p in enumerate(pmf))
        self.assertAlmostEqual(mean, 5.5, delta=0.02)

    def test_golden_norwich_lincoln_diff_near_market_2p5(self):
        # Golden nay kiem statistical shrinkage (loi mau venue ngan cu).
        # Hybrid LightGBM train tren 12.212 tran that (01/01/2027) day
        # diff len ~3.08 vi a_cf thap; validation/test holdout ung ho
        # hybrid, nen khong ep blend weight theo mot kich ban don le.
        ctx = dict(NORWICH_LINCOLN_CTX)
        ctx["lgbm_schema_path"] = "/nonexistent/corners_lgb_schema.json"
        f = corners_engine.forecast(ctx)
        self.assertEqual(f.model_mode, "statistical_poisson")
        # Near the market's 2.5 (given expected ~2.54), nowhere near the
        # old short-sample ~0.5.
        self.assertAlmostEqual(f.expected_diff_ft, 2.5, delta=0.35)
        self.assertGreater(f.expected_diff_ft, 2.0)
        # On the market line it must be close to a coin flip, not W59%.
        p_win = f.prob_hdc("home", -2.5)[0]
        self.assertGreater(p_win, 0.40)
        self.assertLess(p_win, 0.56)
        assert_triple(self, f.prob_hdc("home", -2.5))
        assert_triple(self, f.prob_ou(10.5))
        assert_triple(self, f.prob_ou(10.0))  # integer line can push
        self.assertGreater(f.prob_ou(10.0)[1], 0.0)

    def test_small_venue_sample_is_shrunk_harder_than_full_season(self):
        base = {
            "home": {"season": {"cf": 5.5, "ca": 4.7, "n": 24}},
            "away": {"season": {"cf": 4.7, "ca": 5.5, "n": 24}},
        }
        small = {
            "home": {"season": {"cf": 5.5, "ca": 4.7, "n": 24},
                     "venue": {"cf": 9.0, "ca": 4.7, "n": 5}},
            "away": {"season": {"cf": 4.7, "ca": 5.5, "n": 24}},
        }
        big = {
            "home": {"season": {"cf": 5.5, "ca": 4.7, "n": 24},
                     "venue": {"cf": 9.0, "ca": 4.7, "n": 24}},
            "away": {"season": {"cf": 4.7, "ca": 5.5, "n": 24}},
        }
        d0 = corners_engine.forecast(base).expected_diff_ft
        d_small = corners_engine.forecast(small).expected_diff_ft
        d_big = corners_engine.forecast(big).expected_diff_ft
        self.assertGreater(d_small, d0)       # signal still moves it
        self.assertLess(d_small, d_big)       # but 5 matches << full season

    def test_run_corners_engine_norwich_demo_in_play(self):
        # Demo Sep gui: Norwich-Lincoln phut 14, mua phun gio 17km/h,
        # goc 1-0. Candidates tuong thich BetCandidate, market_group
        # tach OU/HDC, thieu opening thi None.
        ctx = {
            "phase": "IN_PLAY",
            "league": {"home_corners": 5.4, "away_corners": 4.4,
                       "crosses": 18.0, "shots_blocked": 3.3},
            "home": {
                "season": {"cf": 5.8, "ca": 4.2, "crosses": 20.5,
                           "shots_blocked": 3.8, "n": 22},
                "venue": {"cf": 6.4, "ca": 3.9, "crosses": 22.0,
                          "shots_blocked": 4.1, "n": 11},
                "recent": {"cf": 6.2, "ca": 4.0, "crosses": 21.4,
                           "shots_blocked": 3.9, "n": 5},
                "possession": 58.0, "ppda": 9.4, "xi_corner_boost": 0.75,
            },
            "away": {
                "season": {"cf": 4.5, "ca": 5.3, "crosses": 15.2,
                           "shots_blocked": 2.9, "n": 22},
                "venue": {"cf": 4.1, "ca": 5.7, "crosses": 14.0,
                          "shots_blocked": 2.6, "n": 11},
                "recent": {"cf": 4.3, "ca": 5.5, "crosses": 14.8,
                           "shots_blocked": 2.8, "n": 5},
                "possession": 42.0, "ppda": 12.1, "xi_corner_boost": 0.55,
            },
            "weather": {"rain": True, "wind_kmh": 17.0,
                        "bad_weather": True},
            "h2h": {"home_cf": 6.0, "away_cf": 4.5, "n": 4},
            "market": {"total_corners_line": 9.5, "corner_hdc_line": -1.5},
            "live": {"minute": 14, "home_score": 0, "away_score": 0,
                     "home_corners": 1, "away_corners": 0,
                     "ht_home_corners": 0, "ht_away_corners": 0},
            "h1_corner_share": 0.46,
        }
        odds = [
            {"market_group": "CORNERS", "sub_type": "CORNERS_OU",
             "period": "FT", "side": "OVER", "line": 9.5,
             "selection_name": "Tai Goc 9.5 Ca Tran", "odds": 1.88,
             "opposite_odds": [1.92], "opening_odds": 1.95},
            {"market_group": "CORNERS", "sub_type": "CORNERS_HDC",
             "period": "FT", "side": "HOME", "line": -1.5,
             "selection_name": "Norwich chap goc -1.5 FT", "odds": 1.91,
             "opposite_odds": [1.89]},
        ]
        res = corners_engine.run_corners_engine(ctx, odds)
        self.assertEqual(res["engine"], "corners_engine")
        self.assertIn(res["model_mode"], ("statistical_poisson",
                                          "hybrid_poisson_lgb"))
        self.assertGreater(res["mu"]["home_ft"], res["mu"]["away_ft"])
        self.assertEqual(len(res["candidates"]), 2)
        self.assertEqual(res["candidates"][0]["market_group"], "CORNERS_OU")
        self.assertEqual(res["candidates"][1]["market_group"], "CORNERS_HDC")
        self.assertIsNone(res["candidates"][1]["opening_odds"])
        over = res["probabilities"]["FT"]["over"]
        under = res["probabilities"]["FT"]["under"]
        self.assertAlmostEqual(over + under, 1.0, places=3)
        # forecast() cung ctx: mu FT gom goc da co 1-0 + phan con lai.
        f = corners_engine.forecast(ctx)
        self.assertGreater(f.mu_home_ft, 1.0)
        assert_triple(self, f.prob_ou(9.5))
        assert_triple(self, f.prob_hdc("home", -1.5))

    def test_half_time_settles_h1(self):
        ctx = dict(NORWICH_LINCOLN_CTX)
        ctx["phase"] = "HALF_TIME"
        ctx["live"] = {"minute": 45, "home_score": 1, "away_score": 0,
                       "home_corners": 4, "away_corners": 1,
                       "ht_home_corners": 4, "ht_away_corners": 1}
        res = corners_engine.run_corners_engine(ctx, [
            {"market_group": "CORNERS", "sub_type": "CORNERS_OU",
             "period": "H1", "side": "OVER", "line": 4.5, "odds": 1.90,
             "opposite_odds": [1.90]}])
        self.assertIn("FT", res["probabilities"])
        self.assertNotIn("H1", res["probabilities"])  # H1 da chot
        self.assertEqual(res["candidates"], [])
        f = corners_engine.forecast(ctx)
        self.assertEqual((f.mu_home_h1, f.mu_away_h1), (4.0, 1.0))
        self.assertGreater(f.mu_home_ft, 4.0)
        with self.assertRaises(ValueError):
            f.prob_ou(4.5, period="H1", side="over")

    def test_no_smart_quotes_in_corners_engine(self):
        path = os.path.join(os.path.dirname(__file__), "..", "src",
                            "engines", "corners_engine.py")
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        for ch in ("\u201c", "\u201d", "\u2018", "\u2019"):
            self.assertNotIn(ch, src)


class TestCardsEngine(unittest.TestCase):
    def setUp(self):
        self.f = cards_engine.forecast(CARDS_CTX)

    def test_second_half_share_is_0p56(self):
        self.assertAlmostEqual(self.f.second_half_share, 0.56, places=9)
        self.assertAlmostEqual(self.f.h1_card_share, 0.44, places=9)
        h1_total = self.f.mu_home_h1 + self.f.mu_away_h1
        ft_total = self.f.mu_home_ft + self.f.mu_away_ft
        self.assertAlmostEqual(h1_total / ft_total, 0.44, places=9)
        self.assertAlmostEqual((ft_total - h1_total) / ft_total, 0.56, places=9)

    def test_strict_referee_and_derby_lift_total(self):
        plain = dict(CARDS_CTX)
        plain.pop("referee")
        plain.pop("derby")
        f_plain = cards_engine.forecast(plain)
        self.assertGreater(self.f.mu_home_ft + self.f.mu_away_ft,
                           f_plain.mu_home_ft + f_plain.mu_away_ft)
        self.assertGreater(self.f.referee_factor, 1.0)
        self.assertTrue(any("trong tai" in n for n in f_plain.notes))

    def test_card_markets_triples(self):
        assert_triple(self, self.f.prob_ou(4.5))
        assert_triple(self, self.f.prob_ou(4.0, period="H1"))
        self.assertGreater(self.f.prob_ou(4.0)[1], 0.0)  # integer push
        assert_triple(self, self.f.prob_hdc("away", -0.25))
        total = sum(self.f.prob_1x2(s)[0] for s in ("home", "draw", "away"))
        self.assertAlmostEqual(total, 1.0, places=9)

    def test_run_cards_engine_half_time_contract(self):
        # Contract code Sep gui 22:55 01/01/2027: HT chi con FT,
        # candidates tuong thich BetCandidate, thieu opening thi None.
        ctx = dict(CARDS_CTX)
        ctx["phase"] = "HALF_TIME"
        ctx["live"] = {"minute": 45, "home_score": 0, "away_score": 1,
                       "home_cards": 1, "away_cards": 2,
                       "ht_home_cards": 1, "ht_away_cards": 2,
                       "home_fouls": 7, "away_fouls": 9}
        odds = [
            {"market_group": "CARDS", "sub_type": "CARDS_OU", "period": "FT",
             "side": "OVER", "line": 5.5, "odds": 1.90,
             "opposite_odds": [1.90], "opening_odds": 1.98},
            {"market_group": "CARDS", "sub_type": "CARDS_HDC", "period": "FT",
             "side": "AWAY", "line": -0.5, "odds": 1.85,
             "opposite_odds": [1.95]},
            {"market_group": "CARDS", "sub_type": "CARDS_OU", "period": "H1",
             "side": "OVER", "line": 1.5, "odds": 1.90,
             "opposite_odds": [1.90]},
        ]
        res = cards_engine.run_cards_engine(ctx, odds)
        self.assertEqual(res["engine"], "cards_engine")
        self.assertIn("FT", res["probabilities"])
        self.assertNotIn("H1", res["probabilities"])  # H1 da chot
        self.assertEqual(len(res["candidates"]), 2)
        self.assertEqual(res["candidates"][0]["market_group"], "CARDS_OU")
        self.assertEqual(res["candidates"][1]["market_group"], "CARDS_HDC")
        self.assertIsNone(res["candidates"][1]["opening_odds"])
        over = res["probabilities"]["FT"]["over"]
        under = res["probabilities"]["FT"]["under"]
        self.assertAlmostEqual(over + under, 1.0, places=3)
        # forecast() HT: H1 settled dung so the HT, FT gom the HT + H2.
        f = cards_engine.forecast(ctx)
        self.assertEqual((f.mu_home_h1, f.mu_away_h1), (1.0, 2.0))
        self.assertGreater(f.mu_home_ft, 1.0)
        with self.assertRaises(ValueError):
            f.prob_ou(2.5, period="H1", side="over")

    def test_no_smart_quotes_in_cards_engine(self):
        path = os.path.join(os.path.dirname(__file__), "..", "src",
                            "engines", "cards_engine.py")
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        for ch in ("\u201c", "\u201d", "\u2018", "\u2019"):
            self.assertNotIn(ch, src)

    def test_missing_lgb_model_falls_back_statistical(self):
        # Schema mac dinh co san nhung chua co model train that:
        # engine phai chay statistical va ghi ro, khong bia hybrid.
        f = cards_engine.forecast(CARDS_CTX)
        if f.model_mode != "hybrid_poisson_lgb":
            self.assertEqual(f.model_mode, "statistical_poisson")
            self.assertTrue(any("LightGBM" in n for n in f.notes))

    @unittest.skipUnless(cards_engine._HAS_LGB, "lightgbm chua cai")
    def test_lightgbm_inference_hybrid(self):
        # Model nho train trong test chi de kiem plumbing inference,
        # khong phai model production.
        import lightgbm as lgb
        import numpy as np
        rows, y_home, y_away = [], [], []
        for i in range(160):
            cf = 1.2 + (i % 20) * 0.1
            ctx = {
                "home": {"season": {"cf": cf, "ca": 1.8, "ff": 10 + i % 5,
                                    "n": 22}},
                "away": {"season": {"cf": 2.8 - (i % 20) * 0.05,
                                    "ca": 1.7, "ff": 12.0, "n": 22}},
                "referee": {"avg_cards": 3.5 + (i % 4) * 0.4, "n": 15},
            }
            mu_info = cards_engine._compute_card_mu(ctx)
            feats = cards_engine.cards_lgb_features(ctx, mu_info)
            rows.append([feats[k] for k in cards_engine.CARDS_LGB_FEATURES])
            y_home.append(round(mu_info["mu_h_ft"] * 1.15))
            y_away.append(round(mu_info["mu_a_ft"] * 0.9))
        with tempfile.TemporaryDirectory() as tmp:
            for name, y in (("cards_lgb_home.txt", y_home),
                            ("cards_lgb_away.txt", y_away)):
                booster = lgb.train(
                    {"objective": "poisson", "verbose": -1,
                     "min_data_in_leaf": 10, "num_leaves": 7, "seed": 1},
                    lgb.Dataset(np.asarray(rows, dtype=float), label=y,
                                feature_name=cards_engine.CARDS_LGB_FEATURES),
                    num_boost_round=40)
                booster.save_model(os.path.join(tmp, name))
            schema = {
                "features": cards_engine.CARDS_LGB_FEATURES,
                "model_files": {"home": "cards_lgb_home.txt",
                                "away": "cards_lgb_away.txt"},
                "blend_weight": 0.35,
            }
            schema_path = os.path.join(tmp, "cards_lgb_schema.json")
            with open(schema_path, "w", encoding="utf-8") as fh:
                json.dump(schema, fh)
            ctx = dict(CARDS_CTX)
            ctx["lgbm_schema_path"] = schema_path
            f = cards_engine.forecast(ctx)
            self.assertEqual(f.model_mode, "hybrid_poisson_lgb")
            self.assertTrue(any("Hybrid Poisson + LightGBM" in n
                                for n in f.notes))
            assert_triple(self, f.prob_ou(4.5))


class TestEngineIndependenceAndCandidates(unittest.TestCase):
    def test_engines_do_not_import_each_other(self):
        here = os.path.join(os.path.dirname(__file__), "..", "src", "engines")
        for name in ("goals_engine.py", "corners_engine.py", "cards_engine.py"):
            with open(os.path.join(here, name), encoding="utf-8") as fh:
                src = fh.read()
            for other in ("goals_engine", "corners_engine", "cards_engine"):
                if other not in name:
                    self.assertNotIn(f"import {other}", src, f"{name} imports {other}")
                    self.assertNotIn(f"from .{other}", src)
                    self.assertNotIn(f"from engines.{other}", src)

    def test_candidates_tagged_with_engine_and_script(self):
        forecasts = [
            goals_engine.forecast(GOALS_CTX),
            corners_engine.forecast(NORWICH_LINCOLN_CTX),
            cards_engine.forecast(CARDS_CTX),
        ]
        engines_seen = set()
        for f in forecasts:
            cands = f.candidates()
            self.assertGreaterEqual(len(cands), 30)
            for c in cands:
                self.assertEqual(c["engine"], f.engine)
                self.assertTrue(c["script_tag"])
                self.assertEqual(c["script_tag"], f.script_tag)
                self.assertAlmostEqual(c["p_raw_win"], c["p_win"], places=12)
                assert_triple(self, (c["p_win"], c["p_push"], c["p_lose"]))
            engines_seen.add(f.engine)
        self.assertEqual(engines_seen, {"goals", "corners", "cards"})


class TestDevigAndCalibration(unittest.TestCase):
    def test_devig_methods_sum_to_one_and_remove_overround(self):
        odds = [2.10, 3.40, 3.60]  # 1X2 with overround
        self.assertGreater(devig.overround(odds), 0.0)
        for method in ("proportional", "power", "shin"):
            probs = devig.devig(odds, method)
            self.assertAlmostEqual(sum(probs), 1.0, places=9, msg=method)
            self.assertGreater(probs[0], probs[2])  # favourite stays favourite
            for p, o in zip(probs, odds):
                self.assertLess(p, 1.0 / o)  # margin removed

    def test_fair_odds_and_ev_with_push(self):
        triple = (0.5, 0.2, 0.3)
        self.assertAlmostEqual(devig.fair_odds(*triple), 1.6, places=9)
        self.assertAlmostEqual(devig.expected_value(triple, 1.6), 0.0, places=9)
        self.assertGreater(devig.expected_value(triple, 1.8), 0.0)

    def test_prematch_alpha_pulls_strongly_to_market(self):
        # Lane D alpha EARLY 0.40 (mu hybrid hieu chuan tren valid/test
        # lane A; alpha 0.18 lam cong nhan khong the dat, audit P0-2).
        # Van shrink manh ve thi truong: p_raw 0.59 -> p_cal ~0.536.
        p_cal = devig.calibrate(0.59, 0.50, phase="EARLY")
        self.assertLess(abs(p_cal - 0.50), abs(0.59 - 0.50) * 0.5)
        self.assertGreater(p_cal, 0.50)
        self.assertEqual(devig.PHASE_ALPHA["EARLY"], 0.40)
        # Half-time: model has seen 45', alpha kept higher.
        self.assertGreater(devig.PHASE_ALPHA["HALF_TIME"], devig.PHASE_ALPHA["EARLY"])
        p_ht = devig.calibrate(0.59, 0.50, phase="HALF_TIME")
        self.assertGreater(p_ht, p_cal)

    def test_calibration_is_monotonic_and_bounded(self):
        market = 0.50
        raws = [0.05, 0.2, 0.4, 0.5, 0.6, 0.8, 0.95]
        cals = [devig.calibrate(p, market, phase="EARLY") for p in raws]
        self.assertEqual(cals, sorted(cals))  # monotonic non-decreasing
        for raw, cal in zip(raws, cals):
            self.assertGreaterEqual(cal, min(raw, market))
            self.assertLessEqual(cal, max(raw, market))

    def test_shadow_record_schema(self):
        rec = devig.shadow_record(
            match_id="m1", engine="corners", market="CORNER_HDC", period="FT",
            selection="home", line=-2.5, p_raw=0.59, p_market=0.50,
            phase="EARLY", odds=1.95, round_id="R19",
        )
        for key in ("p_raw", "alpha", "p_market", "p_cal", "outcome", "engine"):
            self.assertIn(key, rec)
        self.assertIsNone(rec["outcome"])  # filled after the match
        # Mot dinh nghia calibration duy nhat: logit blend (lane D).
        self.assertAlmostEqual(
            rec["p_cal"], devig.calibrate(0.59, 0.50, alpha=rec["alpha"]),
            places=12)

    def test_brier_and_ece_on_known_records(self):
        # Hand-checkable: p=0.568 for all, 40% win (vong-18 aggregate shape,
        # used here only as arithmetic fixture, not as real per-pick data).
        records = [
            devig.shadow_record(match_id=f"m{i}", engine="goals", market="OU",
                                period="FT", selection="over", line=2.5,
                                p_raw=0.568, p_market=0.52,
                                outcome=1.0 if i < 40 else 0.0)
            for i in range(100)
        ]
        expected_brier_raw = 0.4 * (1 - 0.568) ** 2 + 0.6 * 0.568 ** 2
        self.assertAlmostEqual(devig.brier_score(records, "p_raw"),
                               expected_brier_raw, places=9)
        self.assertAlmostEqual(devig.ece(records, "p_raw"), abs(0.568 - 0.40), places=9)
        # Calibrated towards market must score better than raw here.
        self.assertLess(devig.brier_score(records, "p_cal"),
                        devig.brier_score(records, "p_raw"))
        report = devig.calibration_report(records)
        self.assertEqual(report["n"], 100)
        self.assertIn("p_market", report)

    def test_platt_isotonic_refuse_small_samples(self):
        few = [
            devig.shadow_record(match_id=f"m{i}", engine="goals", market="OU",
                                period="FT", selection="over", line=2.5,
                                p_raw=0.6, p_market=0.5, outcome=1.0)
            for i in range(20)
        ]
        with self.assertRaises(ValueError):
            devig.fit_platt(few, rounds_observed=1)
        with self.assertRaises(ValueError):
            devig.fit_isotonic(few, rounds_observed=2)

    def test_platt_and_isotonic_fit_when_sample_is_enough(self):
        # Overconfident raw model: says 0.7, wins 55% of the time.
        records = []
        for i in range(400):
            p_raw = 0.7 if i % 2 == 0 else 0.3
            win_rate = 0.55 if p_raw == 0.7 else 0.45
            outcome = 1.0 if (i // 2) % 20 < win_rate * 20 else 0.0
            records.append(devig.shadow_record(
                match_id=f"m{i}", engine="goals", market="OU", period="FT",
                selection="over", line=2.5, p_raw=p_raw, p_market=0.5,
                outcome=outcome))
        a, b = devig.fit_platt(records, rounds_observed=4)
        self.assertLess(a, 1.0)  # shrinks overconfident logits
        self.assertLess(devig.platt_apply(0.7, a, b), 0.7)
        self.assertGreater(devig.platt_apply(0.7, a, b), devig.platt_apply(0.3, a, b))
        breaks = devig.fit_isotonic(records, rounds_observed=4)
        values = [v for _, v in breaks]
        self.assertEqual(values, sorted(values))  # monotonic
        self.assertLessEqual(devig.isotonic_apply(0.3, breaks),
                             devig.isotonic_apply(0.7, breaks))


if __name__ == "__main__":
    unittest.main(verbosity=2)
