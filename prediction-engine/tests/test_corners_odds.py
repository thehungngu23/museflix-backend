import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.adapter import build_engine_inputs
from src.collectors.data_booster import DataBooster
from src.pipeline import MusePredictionPipeline

try:
    import prediction_cron as pc
except Exception:  # chạy từ engine local không có cron ở parent
    pc = None


def _layers():
    def layer(n, cf, ca):
        return {"n": n, "cornersFor": {"avg": cf},
                "cornersAgainst": {"avg": ca}}
    return {
        "season": layer(18, 5.33, 3.94),
        "seasonHome": layer(8, 6.25, 3.88),
        "seasonAway": layer(10, 4.60, 4.00),
        "recent10": layer(10, 4.90, 4.00),
        "recent5": layer(5, 5.20, 3.40),
    }


class TestCornersOdds(unittest.TestCase):
    def test_adapter_maps_corner_layers(self):
        raw = {
            "home": {"name": "Arsenal"},
            "away": {"name": "Ipswich Town"},
            "teamStats": {
                "home": {"layers": _layers(), "source": "fotmob"},
                "away": {"layers": _layers(), "source": "365"},
            },
            "league": "eng.1", "status": "NS",
        }
        ctx, odds, _ = build_engine_inputs(raw, [])
        self.assertEqual(ctx["home"]["season"]["cf"], 5.33)
        self.assertEqual(ctx["home"]["season"]["ca"], 3.94)
        self.assertEqual(ctx["home"]["venue"]["cf"], 6.25)
        self.assertEqual(ctx["home"]["recent"]["cf"], 4.90)
        self.assertEqual(ctx["home"]["recent"]["ca"], 4.00)
        self.assertEqual(ctx["home"]["recent"]["n"], 10)
        self.assertEqual(ctx["home"]["recent5"]["cf"], 5.20)
        self.assertEqual(ctx["away"]["venue"]["cf"], 4.60)

    def test_booster_corners_from_finished_ledger(self):
        booster = DataBooster(":memory:", supabase=False)
        for i in range(6):
            booster.process_finished_match({
                "match_id": "m%d" % i, "league": "eng.1",
                "home": "Arsenal", "away": "Team %d" % i,
                "home_goals": 2, "away_goals": 0,
                "home_corners": 6, "away_corners": 3,
                "status": "FINISHED",
                "played_at": "2026-12-%02d" % (i + 1),
            })
        stats = booster.get_team_corner_stats("Arsenal", "eng.1", "home")
        self.assertEqual(stats["season"], {"n": 6, "cf": 6.0, "ca": 3.0})
        self.assertEqual(stats["recent5"]["n"], 5)
        ctx = {"league_slug": "eng.1",
               "home": {"name": "Arsenal", "season": {}, "venue": {},
                        "recent": {}},
               "away": {"name": "Ipswich Town", "season": {},
                        "venue": {}, "recent": {}}}
        booster.boost_context(ctx)
        self.assertEqual(ctx["home"]["recent"]["cf"], 6.0)
        self.assertEqual(ctx["home"]["recent"]["ca"], 3.0)
        self.assertIn("finished-ledger", ctx["home"]["corner_source"])

    @unittest.skipIf(pc is None, "prediction_cron không ở parent")
    def test_cron_corners_and_full_odds_no_cap(self):
        info = {"teamStats": {
            "home": {"layers": _layers(), "source": "espn",
                     "avgCorners": 5.4, "avgCornersAgainst": 3.7},
            "away": {"layers": _layers(), "source": "espn"}}}
        md = pc.match_data_from_info(
            info, {"home": "Arsenal", "away": "Ipswich Town",
                   "league": "eng.1"})
        self.assertEqual(md["home"]["season"]["cf"], 5.33)
        self.assertEqual(md["home"]["season"]["ca"], 3.94)
        self.assertEqual(md["home"]["venue"]["cf"], 6.25)
        self.assertEqual(md["home"]["recent"]["cf"], 4.90)
        self.assertEqual(md["home"]["recent"]["ca"], 4.00)
        self.assertEqual(md["home"]["recent5"]["cf"], 5.20)

        markets = []
        ids = ["1x2", "asian-handicap", "over-under",
               "both-teams-to-score", "total-corners", "corners-spread",
               "total-cards", "double-chance"]
        for suffix in ("", "-first-half"):
            for mid in ids:
                if mid == "1x2":
                    values = [{"value": "Arsenal", "odd": 1.5},
                              {"value": "Hòa", "odd": 4.0},
                              {"value": "Ipswich Town", "odd": 6.0}]
                elif mid == "double-chance":
                    values = [{"value": "1X", "odd": 1.2},
                              {"value": "X2", "odd": 2.4},
                              {"value": "12", "odd": 1.3}]
                elif mid == "both-teams-to-score":
                    values = [{"value": "Có", "odd": 1.9},
                              {"value": "Không", "odd": 1.9}]
                elif "handicap" in mid or "spread" in mid:
                    values = [{"value": "Arsenal -1.5", "odd": 1.9},
                              {"value": "Ipswich Town +1.5", "odd": 1.9}]
                else:
                    values = [{"value": "Tài 2.5", "odd": 1.9},
                              {"value": "Xỉu 2.5", "odd": 1.9}]
                # Ladder alt-line thật: thêm 2 line nữa mỗi market OU/HDC
                lines = []
                if mid in ("over-under", "total-corners", "total-cards",
                           "asian-handicap", "corners-spread"):
                    for line in (1.5, 3.5):
                        if "handicap" in mid or "spread" in mid:
                            vals = [{"value": "Arsenal -%s" % line,
                                     "odd": 2.1},
                                    {"value": "Ipswich Town +%s" % line,
                                     "odd": 1.7}]
                        else:
                            vals = [{"value": "Tài %s" % line, "odd": 2.1},
                                    {"value": "Xỉu %s" % line, "odd": 1.7}]
                        lines.append({"line": line, "bookmaker": "Pinnacle",
                                      "values": vals})
                markets.append({"id": mid + suffix, "bookmaker": "SBOBET",
                                "values": values, "lines": lines})
        feed = pc.odds_to_feed(markets, "Arsenal", "Ipswich Town")
        # 16 market chính (36 cửa) + ladder 10 market x 4 = 76, không cắt
        self.assertGreater(len(feed), 24)
        self.assertEqual(len(feed), 76)
        groups = {(f["sub_type"], f["period"]) for f in feed}
        for period in ("FT", "H1"):
            for sub in ("1X2", "HDC", "OU", "BTTS", "CORNERS_OU",
                        "CORNERS_HDC", "CARDS_OU", "DC"):
                self.assertIn((sub, period), groups)

        ctx, odds, _ = build_engine_inputs(md, feed)
        result = MusePredictionPipeline().run_match("ars-test", ctx, odds)
        self.assertNotIn("home.corners", result["missing_fields"])
        self.assertNotIn("away.corners", result["missing_fields"])
        universe = result["candidate_universe"]
        self.assertFalse(universe["capped"])
        self.assertEqual(universe["odds_feed_count"], 76)
        self.assertGreater(universe["candidate_count"], 24)
        self.assertIn("DC.FT", universe["candidates_by_market_period"])
        self.assertIn("BTTS.H1", universe["candidates_by_market_period"])
        self.assertEqual(
            result["data_quality"]["corners"]["home"]["layers"]
            ["season"]["cf"], 5.33)


if __name__ == "__main__":
    unittest.main()
