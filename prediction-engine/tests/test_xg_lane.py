"""Lane xG: map xG/xGA thật (xgLayers {n,sum,avg}/flat avgXg) +
estimated từ shots_on_target+big_chances ghi rõ estimated.

Shape thật đối chiếu: sports.js xgLayers.recent5For={n,sum,avg},
season={for,against}; snapshot Brighton-Man Utd vòng 19 teamStats
chỉ avgShots/avgOnTarget (không avgXg/xgLayers/avgOnTargetAgainst);
enriched espn_eng_1_401878728 statistics không có xG/SOT.
Chạy: python3 -m unittest tests.test_xg_lane -v
"""
import copy
import unittest
from pathlib import Path

from src.adapter import build_engine_inputs
from src.collectors.derived import (enrich_context, estimate_xg,
                                    xg_from_enriched_statistics,
                                    xg_from_team_stats)
from src.collectors.pre_match_api import load_snapshot, normalize_item
from src.pipeline import _engine_ctx, _live_ctx

ROOT = Path(__file__).resolve().parents[1]
EPL = (ROOT.parent / "ai-team" / "reports"
       / "du-doan-epl-vong19-20270101" / "snapshot-prematch.json")

ITEM = {
    "fixture": {"id": "espn:1", "home": {"name": "Brighton"},
                "away": {"name": "Man Utd"}},
    "info": {"homeName": "Brighton", "awayName": "Man Utd",
             "standings": {
                 "home": {"played": 18, "goalsFor": 37, "goalsAgainst": 12},
                 "away": {"played": 18, "goalsFor": 23, "goalsAgainst": 35}},
             "lastTen": {"home": [{"gf": 2, "ga": 1}] * 5,
                         "away": [{"gf": 1, "ga": 2}] * 5},
             "teamStats": {
                 # Đúng shape Brighton thật: SOT có, xG/against không.
                 "home": {"matches": 10, "avgShots": 19.0,
                          "avgOnTarget": 5.8, "avgBigChances": 2.5},
                 "away": {"matches": 10, "avgShots": 17.2,
                          "avgOnTarget": 5.9,
                          "avgOnTargetAgainst": 4.0,
                          "avgBigChancesAgainst": 1.5}}},
    "odds": {"markets": []},
}


class TestXgMapping(unittest.TestCase):
    def test_real_xg_layers_dict_shape(self):
        meta = xg_from_team_stats(
            {"avgXg": 9.9},  # flat thua xgLayers thật
            {"recent5For": {"n": 5, "sum": 5.8, "avg": 1.16},
             "recent5Against": {"n": 5, "sum": 4.0, "avg": 0.8},
             "season": None})
        self.assertEqual((meta["xgf"], meta["xga"]), (1.16, 0.8))
        self.assertFalse(meta["estimated"])
        self.assertEqual(meta["layer"], "recent")

    def test_season_xg_preferred(self):
        meta = xg_from_team_stats({}, {
            "recent5For": {"n": 5, "avg": 1.0},
            "season": {"for": {"n": 18, "avg": 1.9},
                       "against": {"n": 18, "avg": 0.9}}})
        self.assertEqual((meta["xgf"], meta["xga"], meta["layer"]),
                         (1.9, 0.9, "season"))

    def test_estimated_from_sot_and_big_chances_labelled(self):
        meta = xg_from_team_stats(
            {"matches": 10, "avgOnTarget": 5.8, "avgBigChances": 2.5,
             "avgOnTargetAgainst": 3.0}, None)
        self.assertEqual(meta["xgf"], round(0.22 * 5.8 + 0.18 * 2.5, 3))
        self.assertEqual(meta["xga"], 0.9)  # chỉ SOT: 0.30*3.0
        self.assertTrue(meta["estimated"] and meta["xgf_estimated"])
        self.assertIn("estimated", meta["source"])
        self.assertIn("khong phai xG that", meta["source"])

    def test_no_sot_no_estimate_fail_closed(self):
        self.assertIsNone(estimate_xg(None, 3))
        meta = xg_from_team_stats({"avgBigChances": 3}, None)
        self.assertIsNone(meta["xgf"])
        self.assertFalse(meta["estimated"])

    def test_enriched_statistics_real_and_estimated(self):
        real = xg_from_enriched_statistics(
            [{"name": "Expected goals", "home": 1.42, "away": 0.87},
             {"name": "Shots on target", "home": 6, "away": 3}])
        self.assertEqual((real["home_xg"], real["away_xg"]), (1.42, 0.87))
        self.assertFalse(real["estimated"])
        est = xg_from_enriched_statistics(
            [{"name": "Shots on target", "home": 3, "away": 1},
             {"name": "Big chances", "home": 2, "away": 0}])
        self.assertEqual(est["home_xg"], round(0.22 * 3 + 0.18 * 2, 3))
        self.assertTrue(est["estimated"])
        self.assertEqual(xg_from_enriched_statistics(None), {})
        self.assertEqual(xg_from_enriched_statistics(
            [{"name": "Possession", "home": 60, "away": 40}]), {})

    def test_pipeline_brighton_estimated_not_real_inventory(self):
        ctx = normalize_item(copy.deepcopy(ITEM))
        self.assertIn("home.xg_layers", ctx.inventory["missing"])
        enrich_context(ctx)
        # estimated vào engine ctx nhưng inventory xG thật vẫn missing
        self.assertIn("home.xg_layers", ctx.inventory["missing"])
        self.assertIn("home.xg_estimated", ctx.inventory["used"])
        eng = _engine_ctx(ctx, "EARLY")
        self.assertEqual(eng["home"]["recent"]["xgf"],
                         round(0.22 * 5.8 + 0.18 * 2.5, 3))
        self.assertTrue(eng["home"]["recent"]["xg_estimated"])
        # away có SOT-against -> xga estimated; home không có -> None
        self.assertIsNotNone(eng["away"]["recent"]["xga"])
        self.assertNotIn("xga", eng["home"]["recent"])

    def test_live_ht_enriched_xg_and_zero_kept(self):
        item = copy.deepcopy(ITEM)
        item["info"]["statistics"] = [
            {"name": "Shots on target", "home": 3, "away": 1},
            {"name": "Big chances", "home": 2, "away": 0}]
        ctx = normalize_item(item, state="HALF_TIME")
        live = _live_ctx(ctx, "HALF_TIME")
        self.assertEqual(live["h1_home_xg"], round(0.22 * 3 + 0.18 * 2, 3))
        self.assertTrue(live["xg_estimated"])
        item2 = copy.deepcopy(ITEM)
        item2["info"]["liveStats"] = {"home": {"xg": 0.0},
                                      "away": {"xg": 0.4}}
        live2 = _live_ctx(normalize_item(item2, state="HALF_TIME"),
                          "HALF_TIME")
        self.assertEqual(live2["h1_home_xg"], 0.0)  # 0 thật không bị `or` nuốt

    def test_adapter_estimated_and_real_kept(self):
        ctx, _, _ = build_engine_inputs({
            "status": "NS",
            "home": {"season": {"gf": 2.0, "ga": 0.7},
                     "recent": {"gf": 2.2, "ga": 0.4},
                     "shots_on_target": 5.8, "big_chances": 2.5},
            "away": {"season": {"gf": 1.3, "ga": 1.9, "xgf": 1.1,
                                "xga": 1.8},
                     "recent": {"gf": 1.0, "ga": 2.0},
                     "shots_on_target": 5.9}}, [])
        self.assertTrue(ctx["home"]["recent"]["xg_estimated"])
        self.assertEqual(ctx["home"]["recent"]["xgf"],
                         round(0.22 * 5.8 + 0.18 * 2.5, 3))
        # away đã có xgf thật ở season: không ghi estimated đè
        self.assertNotIn("xgf", ctx["away"]["recent"])
        self.assertEqual(ctx["away"]["season"]["xgf"], 1.1)

    @unittest.skipUnless(EPL.exists(), "thieu snapshot EPL that")
    def test_real_brighton_snapshot(self):
        ctxs = load_snapshot(EPL)
        ctx = next(c for c in ctxs if "Brighton" in c.home)
        flat = ctx.teams["home"]["stats"].flat
        self.assertEqual(flat.get("avgOnTarget"), 5.8)
        self.assertIsNone(flat.get("avgXg"))  # đúng thực tế nguồn
        enrich_context(ctx)
        eng = _engine_ctx(ctx, "EARLY")
        self.assertEqual(eng["home"]["recent"]["xgf"], round(0.30 * 5.8, 3))
        self.assertTrue(eng["home"]["recent"]["xg_estimated"])
        self.assertIn("home.xg_layers", ctx.inventory["missing"])
        self.assertIn("home.xg_estimated", ctx.inventory["used"])


if __name__ == "__main__":
    unittest.main()
