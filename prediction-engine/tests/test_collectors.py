"""Chạy: cd muse-prediction-engine && python3 -m unittest discover -s tests -v
(pytest không có trên VM 01/01/2027 nên dùng unittest stdlib.)"""
import copy, json, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.collectors import load_snapshot, normalize_item, load_yaml_config, merge_odds
from src.schema import MARKET_GROUPS

ROOT = Path(__file__).resolve().parents[1]
REAL = [Path.home() / "workspace/rapnha-tv/ai-team/reports/du-doan-epl-vong19-20270101/snapshot-prematch.json",
        Path.home() / "workspace/rapnha-tv/ai-team/reports/du-doan-championship-saudi-20270101/snapshot-championship-full-params.json"]

ITEM = {  # mô phỏng đúng format thật đã inspect
 "fixture": {"id": "espn:123", "date": "2027-01-02T15:00Z", "kickoffMs": 1798902000000,
             "home": {"name": "Sunderland"}, "away": {"name": "Hull City"},
             "status": "STATUS_SCHEDULED", "homeScore": "0", "awayScore": "0"},
 "fetchedAt": "2027-01-01T13:58:06+0000",
 "info": {"available": True, "league": "eng.1", "leagueName": "English Premier League",
   "homeName": "Sunderland", "awayName": "Hull City", "venue": "Stadium of Light",
   "homeTeam": {"id": "366", "name": "Sunderland", "rank": 16},
   "awayTeam": {"id": "306", "name": "Hull City", "rank": 11},
   "standings": {"home": {"rank": 16, "points": 17, "played": 18, "goalsFor": 16, "goalsAgainst": 27},
                 "away": {"rank": 11, "points": 25, "played": 18, "goalsFor": 23, "goalsAgainst": 22}},
   "form": {"home": ["D", "L"], "away": ["W", "W"]},
   "lastFive": {"home": [{"result": "D", "gf": 2, "ga": 2}], "away": []},
   "lastTen": {"home": [{"result": "D"}], "away": [{"result": "W"}]},
   "venueForm": {"homeHome": ["D"], "awayAway": ["W"]},
   "venueLastFive": {"homeHome": [{"result": "D"}], "awayAway": [{"result": "W"}]},
   "teamStats": {"home": {"matches": 10, "avgCorners": 3.1, "avgFouls": 13.1, "ppda": 14.29,
                          "layers": {"season": {"n": 18}, "seasonHome": {"n": 9}, "recent10": {"n": 10}},
                          "xgLayers": {"recent5For": None, "season": None}},
                 "away": {"matches": 10, "avgCorners": 4.1, "ppda": 15.91}},
   "lineup": {"predicted": True,
     "home": {"formation": "3-4-2-1", "startXI": [{"name": "Robin Roefs", "pos": "G", "officialStarter": False}],
              "substitutes": [{"name": "Sub A"}], "unavailable": [], "doubtful": []},
     "away": {"formation": "4-2-3-1", "startingXI": [{"name": "Keeper B"}], "substitutes": []}},
   "injuries": {"home": [{"name": "Granit Xhaka", "status": "Chấn thương", "chance": 0}], "away": []},
   "injuriesMeta": {"source": "Premier League FPL", "available": True, "missing": False},
   "elo": None, "h2h": [{"date": "2026-01-01", "home": "Hull City", "away": "Sunderland",
                          "homeScore": 1, "awayScore": 1, "cardPoints": 4}],
   "referee": "Samuel Barrott",
   "refereeStats": {"name": "Samuel Barrott", "matches": 12, "avgYellow": 3.5, "avgCardPoints": 3.8},
   "weather": {"tempC": 2, "condition": "Trời quang", "windKmh": 16, "rainChance": 0},
   "featured": {"home": [{"name": "Wilson Isidor", "goals": 3}], "away": []},
   "liveStats": None, "footballLive": None},
 "odds": {"available": True, "bookmaker": "SBOBET", "source": "propline",
   "fetchedAt": "2027-01-01T13:58:06.580Z", "ageSec": 2, "oddsStatus": "fresh", "phase": "pre",
   "markets": [
     {"id": "1x2", "name": "1X2", "bookmaker": "SBOBET", "values": [
        {"value": "Sunderland", "odd": "2.06"}, {"value": "Hòa", "odd": "3.52"},
        {"value": "Hull City", "odd": "4.09"}]},
     {"id": "over-under", "name": "Tài/Xỉu", "values": [  # alt-line ladder 2 line
        {"value": "Tài 2.5", "odd": "2.32"}, {"value": "Xỉu 2.5", "odd": "1.71"},
        {"value": "Tài 2.75", "odd": "2.60"}, {"value": "Xỉu 2.75", "odd": "1.55"}]},
     {"id": "cards-first-half", "name": "Thẻ H1", "unit": "card-points", "values": [
        {"value": "Tài 1.5", "odd": "1.72"}, {"value": "Xỉu 1.5", "odd": "1.85"}]}]},
 "oddsMoveObserved": {"1x2": {"from": {"Sunderland": "2.20"}, "to": {"Sunderland": "2.06"},
                              "at": "2027-01-01T13:58:06Z"}}}


class TestNormalize(unittest.TestCase):
    def setUp(self):
        self.ctx = normalize_item(copy.deepcopy(ITEM))

    def test_keeps_everything_and_raw(self):
        c = self.ctx
        self.assertEqual((c.home, c.away, c.state), ("Sunderland", "Hull City", "EARLY"))
        self.assertEqual(c.teams["home"]["standing"]["points"], 17)
        self.assertEqual(c.teams["home"]["stats"].flat["ppda"], 14.29)
        self.assertEqual(c.teams["home"]["stats"].layers["season"]["n"], 18)
        self.assertEqual(c.referee["name"], "Samuel Barrott")
        self.assertEqual(c.weather["tempC"], 2)
        self.assertEqual(c.injuries["home"][0]["name"], "Granit Xhaka")
        self.assertEqual(c.lineup["home"]["start_xi"][0]["name"], "Robin Roefs")
        self.assertEqual(c.lineup["away"]["start_xi"][0]["name"], "Keeper B")  # startingXI
        self.assertTrue(c.raw_info and c.raw_odds and c.raw_fixture)
        json.dumps(c.to_dict(), ensure_ascii=False)  # JSON chuẩn hoá được

    def test_markets_groups_alt_lines_movement(self):
        ms = {m.id: m for m in self.ctx.markets()}
        self.assertEqual((ms["1x2"].group, ms["1x2"].period), ("1X2", "FT"))
        self.assertEqual((ms["cards-first-half"].group, ms["cards-first-half"].period), ("Card", "H1"))
        self.assertEqual(len(ms["over-under"].lines), 4)  # ladder giữ hết
        self.assertEqual(ms["over-under"].lines[0].line, 2.5)
        self.assertEqual(ms["1x2"].lines[0].previous_odd, 2.20)  # biến động kèo
        self.assertIsNone(ms["1x2"].lines[0].opening_odd)  # không bịa opening

    def test_inventory_used_missing_no_fabrication(self):
        inv = self.ctx.inventory
        self.assertIn("elo", inv["missing"])                    # elo null thật
        self.assertIn("market.BTTS.H1", inv["missing"])         # không có trong odds thật
        self.assertIn("home.xg_layers", inv["missing"])         # xgLayers toàn null
        self.assertIn("referee_stats", inv["used"])
        self.assertIn("away.layers_season_venue_recent", inv["missing"])

    def test_swr_keeps_old_odds_and_previous(self):
        merge_odds(self.ctx, {"available": False, "error": "locked", "markets": []})
        self.assertEqual(self.ctx.odds["status"], "stale-kept")
        self.assertEqual(len(self.ctx.markets()), 3)  # không trắng
        merge_odds(self.ctx, {"available": True, "fetchedAt": "t2", "markets": [
            {"id": "1x2", "values": [{"value": "Sunderland", "odd": "1.95"}]}]})
        self.assertEqual(self.ctx.markets()[0].lines[0].previous_odd, 2.06)


class TestConfig(unittest.TestCase):
    def test_settings_and_12_markets(self):
        s = load_yaml_config(ROOT / "config/settings.yaml")
        self.assertEqual(s["engine"]["preferred_odd"], 1.8)
        self.assertEqual(s["engine"]["min_odd"], 1.8)
        self.assertFalse(s["engine"]["min_odd_filter_enabled"])
        self.assertEqual(s["states"], ["EARLY", "LINEUP_CONFIRMED", "IN_PLAY", "HALF_TIME"])
        cs=s["confidence_score"]; self.assertEqual(cs["S_prob_max"]+cs["S_edge_max"]+cs["S_market_max"]+cs["S_context_max"],100); self.assertEqual(cs["labels"]["TIN_CAO_from"],75)
        m = load_yaml_config(ROOT / "config/markets.yaml")["markets"]
        # Lane B 01/01/2027: +H2 (lượt 3) +double-chance = 7 nhóm x 3 pha
        self.assertEqual(len(m), 21)
        self.assertEqual({(x["group"], x["period"]) for x in m},
                         {(g, p) for g in MARKET_GROUPS
                          for p in ("FT", "H1", "H2")})


@unittest.skipUnless(any(p.exists() for p in REAL), "khong co snapshot that tren may nay")
class TestRealSnapshots(unittest.TestCase):
    def test_real_snapshots_normalize(self):
        for p in REAL:
            if not p.exists():
                continue
            ctxs = load_snapshot(p)
            self.assertGreaterEqual(len(ctxs), 1, p)
            for c in ctxs:
                self.assertTrue(c.home and c.away)
                self.assertTrue(c.inventory["used"] and c.inventory["missing"])
                json.dumps(c.to_dict(), ensure_ascii=False)
            with_odds = [c for c in ctxs if c.markets()]
            self.assertTrue(with_odds, p)
            groups = {(m.group, m.period) for c in with_odds for m in c.markets()}
            self.assertIn(("Card", "H1"), groups)
            self.assertNotIn(("BTTS", "H1"), groups)  # đúng thực tế nguồn


if __name__ == "__main__":
    unittest.main()
