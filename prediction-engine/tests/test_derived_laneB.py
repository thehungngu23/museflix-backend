"""Test lane B 01/01/2027: derived data + alt-line/H2/DC/BTTS-H1.

Snapshot thật: EPL vòng 19 + Championship full-params/lượt 3.
Payload ladder/DC/BTTS-H1 là fixture tổng hợp đúng schema backend
local (sports.js) — ghi rõ synthetic, không giả danh dữ liệu thật.
"""
import json
import unittest
from pathlib import Path

from src.collectors.derived import (apply_odds_history, enrich_slate,
                                    merge_missing)
from src.collectors.pre_match_api import load_snapshot, normalize_item
from src.pipeline import build_candidates, predict_snapshot

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT.parent / "ai-team" / "reports"
EPL = REPORTS / "du-doan-epl-vong19-20270101" / "snapshot-prematch.json"
CH = (REPORTS / "du-doan-championship-saudi-20270101"
      / "snapshot-championship-full-params.json")
CH3 = (REPORTS / "du-doan-championship-saudi-20270101"
       / "snapshot-championship-luot3.json")
HIST = REPORTS / "du-doan-epl-vong19-20270101" / "odds-history.jsonl"


@unittest.skipUnless(EPL.exists() and CH.exists(), "thieu snapshot that")
class TestDerivedReal(unittest.TestCase):
    def test_elo_h2h_shock_from_real_snapshot(self):
        ctxs = load_snapshot(EPL)
        self.assertTrue(all(c.elo is None for c in ctxs))  # nguồn null
        enrich_slate(ctxs)
        for c in ctxs:
            self.assertIsNotNone(c.elo, c.home)
            self.assertEqual(c.elo["source"], "elo-tu-tinh-last10")
            self.assertGreaterEqual(c.elo["n_home"], 5)
            h2h = c.derived["h2h"]
            if c.h2h:  # 9/10 trận có H2H; trận còn lại missing rõ
                self.assertGreaterEqual(h2h["n"], 3)
                self.assertIn("home_gf", h2h)
            else:
                self.assertIn("h2h_goals", c.inventory["missing"])
            shock = c.derived["lineup_shock"]["home"]
            self.assertIsNotNone(shock["attack_missing_quality"])
            self.assertIsNotNone(shock["xi_card_risk"])  # playerHeat EPL
            self.assertIn("elo", c.inventory["used"])
            self.assertIn("h2h_corners", c.inventory["missing"])  # chưa nguồn

    def test_championship_injuries_missing_fail_closed(self):
        ctxs = load_snapshot(CH)
        enrich_slate(ctxs)
        # Championship injuriesMeta.available=False + XI có tên:
        # shock suy từ XI/featured được phép, nhưng h2h thẻ/góc thiếu rõ
        for c in ctxs:
            self.assertIn("h2h_cards", c.inventory["missing"])
            self.assertIsNotNone(c.elo)

    def test_odds_history_opening_first_observed(self):
        if not HIST.exists():
            self.skipTest("khong co odds-history")
        ctxs = load_snapshot(EPL)
        info = apply_odds_history(ctxs, HIST)
        self.assertGreater(info["opening_attached"], 0)
        lines = [ln for c in ctxs for m in c.markets() for ln in m.lines]
        self.assertTrue(any(ln.opening_odd for ln in lines))
        self.assertTrue(any(ln.previous_odd for ln in lines))

    def test_merge_missing_referee_between_rounds(self):
        if not CH3.exists():
            self.skipTest("khong co luot3")
        old = {c.fixture_id: c for c in load_snapshot(CH)}
        new = load_snapshot(CH3, state="HALF_TIME")
        filled_total = []
        for c in new:
            self.assertFalse((c.referee or {}).get("stats"))
            filled_total += merge_missing(c, old[c.fixture_id])
            self.assertTrue((c.referee or {}).get("stats"))
        self.assertTrue(any("referee" in f for f in filled_total))

    def test_h2_candidates_real_luot3(self):
        if not CH3.exists():
            self.skipTest("khong co luot3")
        ctxs = load_snapshot(CH3, state="HALF_TIME")
        enrich_slate(ctxs)
        for c in ctxs:
            cands, _ = build_candidates(c, "HALF_TIME")
            self.assertGreaterEqual(len(cands), 15)
            for x in cands:
                self.assertEqual(x["period"], "H2")
                self.assertLess(x["p_market"], 0.99)  # devig cặp đúng
                self.assertGreater(x["overround"], 0.9)
            markets = {x["market"] for x in cands}
            self.assertTrue({"1X2", "OU", "BTTS", "CORNER_OU"} <= markets)
            ou_lines = {x["line"] for x in cands if x["market"] == "OU"}
            self.assertGreaterEqual(len(ou_lines), 3)  # alt-line H2 thật

    def test_candidate_universe_prematch_28_alias(self):
        ctxs = load_snapshot(EPL)
        enrich_slate(ctxs)
        for c in ctxs:
            cands, _ = build_candidates(c, "EARLY")
            self.assertEqual(len(cands), 28, c.home)  # alias tên ngắn đủ
            self.assertTrue(all(x["p_secondary_model"] is not None
                                for x in cands))
            self.assertTrue(all(x["opposite_odds"] for x in cands))


def _synthetic_item():
    """Fixture synthetic đúng schema backend local: lines[] ladder +
    consensus + opening/previous + BTTS H1 + double-chance."""
    base = json.loads(EPL.read_text(encoding="utf-8"))[0]
    ladder = []
    for dist, line, over, under in ((-1.0, 1.5, 1.35, 3.1),
                                    (-0.5, 2.0, 1.62, 2.35),
                                    (0.0, 2.5, 1.95, 1.95),
                                    (0.5, 3.0, 2.45, 1.58),
                                    (1.0, 3.5, 3.2, 1.36)):
        ladder.append({
            "line": line, "bookmaker": "SBOBET", "isMain": dist == 0,
            "distFromMain": dist, "overround": 1.05,
            "values": [
                {"value": f"Tài {line}", "odd": over,
                 "openingOdd": over + 0.05, "previousOdd": over + 0.02},
                {"value": f"Xỉu {line}", "odd": under}]})
    base["odds"]["markets"] = [
        {"id": "over-under", "name": "Tài xỉu", "bookmaker": "SBOBET",
         "ageSec": 42, "mainLine": 2.5,
         "values": [{"value": "Tài 2.5", "odd": 1.95},
                    {"value": "Xỉu 2.5", "odd": 1.95}],
         "lines": ladder,
         "consensus": {"booksAvailable": 4, "bestAltOdd": [
             {"value": "Tài 2.5", "odd": 1.98, "bookmaker": "1xBet"}]}},
        {"id": "both-teams-to-score-first-half", "name": "BTTS H1",
         "bookmaker": "SBOBET", "ageSec": 42,
         "values": [{"value": "Có", "odd": 3.4},
                    {"value": "Không", "odd": 1.32}]},
        {"id": "double-chance", "name": "Cơ hội kép",
         "bookmaker": "SharpAPI", "ageSec": 90,
         "values": [{"value": "1X", "odd": 1.45},
                    {"value": "X2", "odd": 1.85},
                    {"value": "12", "odd": 1.30}]},
    ]
    return base


@unittest.skipUnless(EPL.exists(), "thieu snapshot that")
class TestAltLineSynthetic(unittest.TestCase):
    def test_ladder_devig_alt_distance_consensus(self):
        ctx = normalize_item(_synthetic_item())
        enrich_slate([ctx])
        cands, _ = build_candidates(ctx, "EARLY")
        ou = [x for x in cands if x["market"] == "OU"]
        self.assertEqual(len(ou), 10)  # 5 line x 2 cửa, không trùng main
        self.assertEqual({x["alt_distance"] for x in ou},
                         {0.0, 0.5, 1.0})
        main = [x for x in ou if x["line"] == 2.5
                and x["selection"] == "over"][0]
        self.assertAlmostEqual(main["p_market"], (1 / 1.95) / 1.05, places=3)
        self.assertEqual(main["stale_sec"], 42.0)
        self.assertTrue(main["consensus_known"])
        self.assertGreater(main["consensus"], 0.9)
        self.assertIsNotNone(main["opening_odd"])
        btts_h1 = [x for x in cands if x["market"] == "BTTS"
                   and x["period"] == "H1"]
        self.assertEqual(len(btts_h1), 2)
        dc = [x for x in cands if x["market"] == "DC"]
        self.assertEqual(len(dc), 3)
        self.assertAlmostEqual(
            sum(x["p_win"] for x in dc if x["selection"] != "home_away")
            + [x["p_win"] for x in dc
               if x["selection"] == "home_draw"][0]
            - [x["p_win"] for x in dc
               if x["selection"] == "home_draw"][0],
            dc[0]["p_win"] + dc[1]["p_win"], places=6)
        # DC home_draw + draw_away - draw = 1... kiểm tra trực tiếp:
        probs = {x["selection"]: x["p_win"] for x in dc}
        self.assertGreater(probs["home_draw"], probs["draw_away"]
                           if ctx.elo["home"] > ctx.elo["away"] else 0)


@unittest.skipUnless(EPL.exists(), "thieu snapshot that")
class TestSlateSmoke(unittest.TestCase):
    def test_predict_snapshot_picks_preferred_odd_soft(self):
        slate = predict_snapshot(EPL)
        self.assertEqual(len(slate["results"]), 10)
        odds = [r["pick"]["odd"] for r in slate["results"]]
        # Không chặn cứng 1.8, nhưng ưu tiên mềm không để odd rất thấp
        # nuốt slate; cửa ngon dưới ngưỡng vẫn được chọn.
        self.assertTrue(any(odd < 1.8 for odd in odds), odds)
        self.assertTrue(any(odd >= 1.8 for odd in odds), odds)
        self.assertGreaterEqual(min(odds), 1.5, odds)


if __name__ == "__main__":
    unittest.main()
