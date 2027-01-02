"""Regression test lane D — sửa P0 audit lane C (01/01/2027).

Bao phủ: HT/IN_PLAY fail-closed không bịa 0-0, lọc H1 đã chốt, một
đường production ranker duy nhất, calibration một định nghĩa + nhãn
đạt được về toán học, trace missing đúng field, W/p_win/p_push tách
rõ, Conflict Filter khớp script_tag thật, candidate universe cảnh báo
hụt, odd>=1.8 là điểm cộng ưu tiên (chốt Sếp 23:12) + filter min_odd
chỉ khi người dùng bật riêng.
"""
import copy
import math
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.adapter import build_engine_inputs  # noqa: E402
from src.core import devig  # noqa: E402
from src.core.confidence_scorer import BetCandidate  # noqa: E402
from src.core.ranker import (  # noqa: E402
    pair_conflict, rank_candidates, score_candidate, script_conflict,
    select_top_picks)
from src.engines import cards_engine, corners_engine, goals_engine  # noqa: E402
from src.pipeline import MusePredictionPipeline, predict_context  # noqa: E402

REPORTS = Path.home() / "workspace/rapnha-tv/ai-team/reports"
EPL = REPORTS / "du-doan-epl-vong19-20270101" / "snapshot-prematch.json"

CTX = {
    "phase": "LINEUP_CONFIRMED",
    "league": {"home_goals": 1.52, "away_goals": 1.22,
               "home_corners": 5.4, "away_corners": 4.4, "crosses": 18.0,
               "shots_blocked": 3.3, "home_cards": 1.85, "away_cards": 2.05,
               "fouls": 11.0},
    "home": {"season": {"gf": 1.75, "ga": 1.10, "xgf": 1.82, "xga": 1.05,
                        "cf": 5.8, "ca": 4.2, "ff": 11.5, "n": 22},
             "venue": {"gf": 2.0, "ga": 0.9, "cf": 6.4, "ca": 3.9, "n": 11},
             "recent": {"gf": 1.8, "ga": 1.0, "cf": 6.2, "ca": 4.0, "n": 5},
             "elo": 1640.0, "possession": 58.0, "ppda": 9.4},
    "away": {"season": {"gf": 1.15, "ga": 1.55, "xgf": 1.10, "xga": 1.60,
                        "cf": 4.5, "ca": 5.3, "ff": 12.6, "n": 22},
             "venue": {"gf": 0.95, "ga": 1.75, "cf": 4.1, "ca": 5.7, "n": 11},
             "recent": {"gf": 1.0, "ga": 1.6, "cf": 4.3, "ca": 5.5, "n": 5},
             "elo": 1510.0, "possession": 42.0, "ppda": 12.1},
    "referee": {"avg_cards": 4.4, "avg_fouls": 23.5, "n": 18},
    "weather": {"rain": True, "wind_kmh": 17.0},
}
ODDS = [
    {"market_group": "OU", "sub_type": "OU", "period": "H1", "side": "UNDER",
     "line": 1.0, "selection_name": "Xỉu 1.0 Hiệp 1", "odds": 1.90,
     "opposite_odds": [1.90], "opening_odds": 1.90},
    {"market_group": "OU", "sub_type": "OU", "period": "FT", "side": "OVER",
     "line": 2.5, "selection_name": "Tài 2.5 Cả Trận", "odds": 1.95,
     "opposite_odds": [1.85], "opening_odds": 2.00},
    {"market_group": "CORNERS", "sub_type": "CORNERS_OU", "period": "FT",
     "side": "OVER", "line": 9.5, "selection_name": "Tài Góc 9.5",
     "odds": 1.88, "opposite_odds": [1.92], "opening_odds": 1.95},
]


def cand(**kw):
    c = {"match_id": "m", "market": "OU", "period": "FT", "side": "over",
         "line": 2.5, "odd": 1.95, "engine": "goals",
         "p_win": 0.58, "p_push": 0.0, "p_lose": 0.42,
         "mu_model": 2.8, "mu_market": 2.5, "uncertainty": 0.2,
         "consensus": 0.8, "consensus_known": True,
         "stale_sec": 30, "stale_known": True, "alt_distance": 0,
         "script_tag": "high_total+home_edge"}
    c.update(kw)
    return c


class TestHTFailClosed(unittest.TestCase):
    def test_engines_ht_without_live_no_candidates_no_degenerate(self):
        for eng in (goals_engine, corners_engine, cards_engine):
            f = eng.forecast({"phase": "HALF_TIME", "home": {}, "away": {},
                              "live": {}})
            self.assertTrue(f.live_missing, eng)
            self.assertIsNone(f.mu_home_h1)
            with self.assertRaises(ValueError):
                f.prob_ou(1.0, "H1", "under")
            with self.assertRaises(ValueError):
                f.prob_ou(2.5, "FT", "under")

    def test_engines_in_play_without_live_fail_closed(self):
        for eng in (goals_engine, corners_engine, cards_engine):
            f = eng.forecast({"phase": "IN_PLAY", "home": {}, "away": {},
                              "live": {}})
            self.assertTrue(f.live_missing, eng)

    @unittest.skipUnless(EPL.exists(), "thieu snapshot EPL that")
    def test_predict_context_ht_without_live_no_fabricated_pick(self):
        # Probe lane C P0-1: Leeds HALF_TIME không live từng pick
        # OU H1 under W=0.924 với HT bịa 0-0.
        from src.collectors.pre_match_api import load_snapshot
        ctx = load_snapshot(EPL, state="HALF_TIME")[0]
        ctx.live = {}
        ctx.score = {}
        res = predict_context(ctx, "HALF_TIME")
        self.assertIsNone(res["pick"])
        self.assertTrue(res["fail_closed"])
        self.assertTrue(any("live" in w.lower() or "Fail-closed" in w
                            for w in res["warnings"]))

    def test_pipeline_ht_without_live_keeps_previous_swr(self):
        pipe = MusePredictionPipeline(max_picks=2)
        first = pipe.run_match("m1", copy.deepcopy(CTX),
                               copy.deepcopy(ODDS))
        self.assertTrue(first["top_picks"])
        ht = {**copy.deepcopy(CTX), "phase": "HALF_TIME", "live": {}}
        res = pipe.run_match("m1", ht, copy.deepcopy(ODDS))
        self.assertTrue(res["fail_closed"])
        self.assertTrue(res["kept_previous_picks"])
        self.assertTrue(all(p["period"] != "H1" for p in res["top_picks"]))
        self.assertIsNone(res["score"])  # không bịa 0-0
        self.assertIn("không bịa", res["ui_status"]["note"])

    def test_pipeline_ht_without_history_empty_not_fabricated(self):
        pipe = MusePredictionPipeline(max_picks=2)
        ht = {**copy.deepcopy(CTX), "phase": "HALF_TIME", "live": {}}
        res = pipe.run_match("new", ht, copy.deepcopy(ODDS))
        self.assertEqual(res["top_picks"], [])
        self.assertTrue(res["fail_closed"])

    def test_ranker_filters_h1_at_ht_and_minute43(self):
        for ctx in ({"phase": "HALF_TIME"}, {"phase": "IN_PLAY", "minute": 44}):
            res = rank_candidates(
                [cand(period="H1", line=1.0, side="under", p_win=0.92,
                      p_lose=0.08),
                 cand()], ctx)
            self.assertEqual(res["pick"]["period"], "FT")
            self.assertTrue(any(f.get("filter") == "period_closed"
                                for f in res["filtered"]))

    def test_adapter_live_presence_aware(self):
        ctx, _, _ = build_engine_inputs(
            {"status": "HT", "minute": 45, "home": {}, "away": {}}, [])
        self.assertNotIn("home_score", ctx["live"])
        self.assertNotIn("ht_home_corners", ctx["live"])
        self.assertNotIn("h1_home_xg", ctx["live"])


class TestOneProductionPath(unittest.TestCase):
    def test_select_top_picks_utility_not_max_score(self):
        # Kèo score cao nhưng W/utility thấp không được thắng chỉ vì score.
        picks = select_top_picks([
            BetCandidate("OU", "FT", "Tài 2.5", 1.90, [1.90], 1.90,
                         0.58, 0.57, "LINEUP", True, 0.01, True),
            BetCandidate("CORNERS", "FT", "Tài Góc 9.5", 1.88, [1.92], 1.95,
                         0.62, 0.61, "LINEUP", True, 0.01, True),
        ], max_picks=2)
        self.assertEqual(len(picks), 2)
        self.assertGreaterEqual(picks[0]["utility"], picks[1]["utility"])
        for p in picks:
            self.assertIn("W", p)
            self.assertIn("p_push", p)

    def test_preferred_odd_bonus_and_optional_filter(self):
        low = BetCandidate("OU", "FT", "Tài 2.5", 1.65, [2.20], 1.70,
                           0.68, 0.67, "LINEUP", True, 0.01, True)
        # Mặc định không chặn cứng: cửa ngon 1.65 vẫn chọn được.
        self.assertEqual(len(select_top_picks([low])), 1)
        # Người dùng bật filter riêng mới loại.
        self.assertEqual(select_top_picks([low], min_odd=1.8), [])

    def test_top2_not_conflicting(self):
        res = rank_candidates([
            cand(),
            cand(side="under", p_win=0.57, p_lose=0.43,
                 conflict_tags=["UNDER_GOALS"]),
            cand(market="Corner", line=9.5, engine="corners",
                 script_tag="home_pressure+high_total",
                 conflict_tags=["OVER_CORNERS"]),
        ], {"phase": "EARLY"})
        # Gắn tag cho kèo chính để pair_conflict có dữ kiện hướng.
        self.assertLessEqual(len(res["top_picks"]), 2)
        if len(res["top_picks"]) == 2:
            a, b = res["top_picks"]
            self.assertIsNone(pair_conflict(a["candidate"],
                                            b["candidate"], {}))


class TestCalibrationAndLabels(unittest.TestCase):
    def test_one_calibration_definition(self):
        # ranker p_cal == devig.calibrate cùng input (không 2 định nghĩa).
        s = score_candidate(cand(p_win=0.70, p_raw=0.70, alpha=0.40,
                                 p_market=0.52, p_lose=0.30))
        self.assertAlmostEqual(
            s["p_cal"], devig.calibrate(0.70, 0.52, alpha=0.40), places=4)

    def test_label_gates_mathematically_reachable(self):
        # Alpha EARLY 0.40: p_cal>=0.58 cần p_raw ~0.67 ở odd 1.8
        # (alpha cũ 0.18 cần 0.807; TÍN CAO 0.65 cần 0.956).
        p_market = 0.52
        for target, max_raw in ((0.58, 0.70), (0.65, 0.85)):
            lo, hi = 0.5, 0.999
            for _ in range(60):
                mid = (lo + hi) / 2
                if devig.calibrate(mid, p_market, phase="EARLY") < target:
                    lo = mid
                else:
                    hi = mid
            self.assertLess(hi, max_raw, (target, hi))

    def test_strong_candidate_can_reach_tin_cao(self):
        s = score_candidate(
            cand(p_win=0.82, p_raw=0.82, alpha=0.45, p_market=0.52,
                 p_lose=0.18, odd=1.88, opening_odd=1.95,
                 lineup_confirmed=True, lineup_shock=0.01,
                 context_matched=True),
            {"phase": "LINEUP_CONFIRMED", "official_lineup": True,
             "has_xg_10": True, "has_corners": True})
        self.assertGreaterEqual(s["p_cal"], 0.65)
        self.assertEqual(s["confidence_label"], "TÍN CAO")

    def test_w_split_from_p_win_push(self):
        s = score_candidate(cand(p_win=0.45, p_push=0.30, p_lose=0.25,
                                 line=4.0, market="Card", engine="cards",
                                 script_tag="normal_ref+mid_cards"))
        self.assertAlmostEqual(s["W"], s["p_win"] + 0.5 * s["p_push"],
                               places=3)
        self.assertLess(s["p_win"], s["W"])
        self.assertIn("không phải tỷ lệ thắng thuần", s["W_definition"])


class TestTraceAndConflict(unittest.TestCase):
    def test_trace_missing_fields_exact(self):
        res = rank_candidates([cand()], {
            "phase": "EARLY",
            "missing_fields": ["home.xg_layers", "referee_stats"]})
        trace = res["trace"]["thang_hoa_thua_va_thieu"]
        self.assertIn("home.xg_layers", trace)
        self.assertIn("referee_stats", trace)
        self.assertNotIn("không ghi nhận thiếu", trace)

    def test_trace_unknown_consensus_stale_mu_not_faked(self):
        res = rank_candidates([cand(consensus_known=False,
                                    stale_known=False, mu_market=None)],
                              {"phase": "EARLY", "missing_fields": []})
        text = " ".join(res["trace"].values())
        self.assertIn("consensus chưa rõ", text)
        self.assertIn("tuổi odds chưa rõ", text)
        self.assertIn("chưa có mu thị trường", text)
        self.assertNotIn("mu thị trường 0.00", text)

    def test_conflict_real_script_tags(self):
        # high_total + Xỉu line <= mu: ngược kịch bản.
        self.assertIsNotNone(script_conflict(
            cand(side="under", line=2.5, mu_model=3.1), {}))
        # Xỉu line cao hơn mu vẫn hợp kịch bản.
        self.assertIsNone(script_conflict(
            cand(side="under", line=3.5, mu_model=3.1), {}))
        self.assertIsNotNone(script_conflict(
            cand(market="Corner", side="away", line=-1.0, engine="corners",
                 script_tag="home_pressure+high_total"), {}))
        self.assertIsNotNone(pair_conflict(
            cand(market="Corner", side="home", line=-1.0, engine="corners",
                 conflict_tags=["HOME_MORE_CORNERS"]),
            cand(market="Corner", side="away", line=-1.0, engine="corners",
                 conflict_tags=["AWAY_MORE_CORNERS"]), {}))

    def test_universe_shortfall_warning(self):
        res = rank_candidates([cand()], {"phase": "EARLY"})
        self.assertEqual(res["candidate_universe"]["candidate_count"], 1)
        self.assertEqual(res["candidate_universe"]["shortfall"], 49)
        self.assertTrue(res["warnings"])
        self.assertIn("không bịa alt-line", res["warnings"][0])


if __name__ == "__main__":
    unittest.main()
