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
                "home": "Ledger United", "away": "Team %d" % i,
                "home_goals": 2, "away_goals": 0,
                "home_corners": 6, "away_corners": 3,
                "status": "FINISHED",
                "played_at": "2026-12-%02d" % (i + 1),
            })
        stats = booster.get_team_corner_stats("Ledger United", "eng.1", "home")
        self.assertEqual(stats["season"], {"n": 6, "cf": 6.0, "ca": 3.0})
        self.assertEqual(stats["recent5"]["n"], 5)
        ctx = {"league_slug": "eng.1",
               "home": {"name": "Ledger United", "season": {},
                        "venue": {}, "recent": {}},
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
        # Booster memory: layers synthetic không persist vào DB thật.
        result = MusePredictionPipeline(
            booster=DataBooster(":memory:", supabase=False)
        ).run_match("ars-test", ctx, odds)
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


class TestCornersPersistSeed(unittest.TestCase):
    def test_seed_fills_live_teamstats_null_production_shape(self):
        # Payload production 02/01: recent={n:5,cf} dở, không ca,
        # không season/venue -> missing home/away.corners cả 5 trận.
        booster = DataBooster(":memory:", supabase=False)
        ctx = {"league_slug": "eng.1", "phase": "HALF_TIME",
               "home": {"name": "Arsenal", "season": {}, "venue": {},
                        "recent": {"n": 5, "cf": 5.4}},
               "away": {"name": "Ipswich Town", "season": {},
                        "venue": {}, "recent": {"n": 5, "cf": 3.3}}}
        booster.boost_context(ctx)
        for side, season_cf, venue_cf in (("home", 5.33, 6.25),
                                          ("away", 3.11, 3.67)):
            team = ctx[side]
            self.assertEqual(team["season"]["cf"], season_cf)
            self.assertIsNotNone(team["season"]["ca"])
            self.assertEqual(team["venue"]["cf"], venue_cf)
            self.assertIsNotNone(team["venue"]["ca"])
            self.assertIsNotNone(team["recent"]["ca"])
            self.assertEqual(team["recent"]["n"], 10)
            self.assertIsNotNone(team["recent5"]["cf"])
            self.assertIsNotNone(team["recent5"]["ca"])
            for key in ("season", "venue", "recent", "recent10",
                        "recent5"):
                self.assertIn(key, team["corner_layers"])
                self.assertIsNotNone(team["corner_layers"][key]["ca"])
        missing = MusePredictionPipeline._ctx_missing(ctx, "HALF_TIME")
        self.assertNotIn("home.corners", missing)
        self.assertNotIn("away.corners", missing)
        dq = MusePredictionPipeline._data_quality(ctx)["corners"]
        self.assertEqual(dq["home"]["layers"]["season"]["cf"], 5.33)
        self.assertEqual(dq["home"]["layers"]["recent10"]["cf"], 5.4)
        self.assertEqual(dq["home"]["layers"]["recent10"]["ca"], 4.0)
        self.assertEqual(dq["away"]["layers"]["venue"]["ca"], 5.89)
        self.assertIn("snapshot-t15", dq["home"]["source"])

    def test_persist_enriched_then_live_null_retrieves(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "booster.db")
            booster = DataBooster(db, supabase=False)
            ctx = {"league_slug": "test.1",
                   "home": {"name": "Persist FC"},
                   "away": {"name": "Other FC"},
                   "teamStats": {
                       "home": {"layers": _layers(),
                                "source": "fotmob"},
                       "away": {"layers": _layers(),
                                "source": "365"}}}
            booster.boost_context(ctx)
            booster.close()
            # Instance mới (redeploy/restart): SQLite persist còn đó,
            # match-info live teamStats=null vẫn lấy đủ lịch sử.
            booster2 = DataBooster(db, supabase=False)
            live = {"league_slug": "test.1",
                    "home": {"name": "Persist FC", "season": {},
                             "venue": {}, "recent": {}},
                    "away": {"name": "Other FC", "season": {},
                             "venue": {}, "recent": {}},
                    "teamStats": {"home": None, "away": None}}
            booster2.boost_context(live)
            self.assertEqual(live["home"]["season"]["cf"], 5.33)
            self.assertEqual(live["home"]["venue"]["cf"], 6.25)
            self.assertEqual(live["away"]["venue"]["cf"], 4.60)
            self.assertEqual(live["home"]["recent5"]["ca"], 3.40)
            self.assertIn("fotmob", live["home"]["corner_source"])
            booster2.close()

    def test_supabase_mirror_and_lookup(self):
        class FakeSupabase:
            def __init__(self):
                self.rows = {}

            def upsert_team_corners(self, row):
                self.rows[(row["league_key"], row["team_key"])] = row

            def get_team_corners(self, team_key, league_key=None):
                return self.rows.get((league_key, team_key))

            def list_finished(self):
                return []

            def list_team_ratings(self, limit=5000):
                return []

            def list_team_rating_applied(self, limit=10000):
                return []

        fake = FakeSupabase()
        booster = DataBooster(":memory:", supabase=fake)
        self.assertTrue(booster.persist_team_corners(
            "Supa FC", "test.1", _layers(), source="365",
            side="home"))
        self.assertIn(("test 1", "supa fc"), fake.rows)
        # Booster mới DB trống: tra thẳng Supabase muse_team_corner_stats.
        booster2 = DataBooster(":memory:", supabase=fake)
        stats = booster2.get_team_corner_stats("Supa FC", "test.1",
                                               "home")
        self.assertEqual(stats["season"]["cf"], 5.33)
        self.assertEqual(stats["venue"]["ca"], 3.88)
        self.assertEqual(stats["recent10"]["cf"], 4.90)

    @unittest.skipIf(pc is None, "prediction_cron không ở parent")
    def test_cron_teamstats_null_and_flat_ca(self):
        md = pc.match_data_from_info(
            {"teamStats": {"home": None, "away": None}},
            {"home": "Arsenal", "away": "Ipswich Town",
             "league": "eng.1"})
        self.assertEqual(md["home"]["name"], "Arsenal")
        booster = DataBooster(":memory:", supabase=False)
        booster.boost_context(md)
        self.assertEqual(md["home"]["season"]["cf"], 5.33)
        self.assertIsNotNone(md["away"]["recent"]["ca"])
        # Flat-only: avgCornersAgainst phải đi kèm avgCorners.
        md2 = pc.match_data_from_info(
            {"teamStats": {
                "home": {"avgCorners": 5.4, "cornerMatches": 10,
                         "avgCornersAgainst": 3.7,
                         "cornerAgainstMatches": 10},
                "away": {"avgCorners": 3.3, "cornerMatches": 10,
                         "avgCornersAgainst": 6.2,
                         "cornerAgainstMatches": 10}}},
            {"home": "Arsenal", "away": "Ipswich Town",
             "league": "eng.1"})
        self.assertEqual(md2["home"]["recent"]["cf"], 5.4)
        self.assertEqual(md2["home"]["recent"]["ca"], 3.7)


if __name__ == "__main__":
    unittest.main()
