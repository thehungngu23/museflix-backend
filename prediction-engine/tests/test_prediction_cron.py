"""Test prediction_cron + worker sửa lỗi cron bắn 0 mốc 02/01/2027.

Active chỉ date-ngày -> không bắn; fixtures thật gắn kickoff/status ->
EARLY bắn evaluate kèm odds_data/match_data; trùng espn/s365 khử 1;
FT bắn finished kèm tỉ số; thiếu odds fail-closed không evaluate chay.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import prediction_cron as pc  # noqa: E402
from src.worker import dedupe_matches, due_triggers, parse_kickoff  # noqa: E402

KICK = parse_kickoff("2027-01-02T12:30:00+00:00")  # Brighton 19:30 VN
NOW = KICK - 3 * 3600

ACTIVE = [
    {"web_match_id": "espn_eng_1_401878728", "sport": "football",
     "home": "Brighton & Hove Albion", "away": "Manchester United",
     "date": "2027-01-02"},
    {"web_match_id": "s365_7_4741918", "sport": "football",
     "home": "Brighton", "away": "Manchester United", "date": "2027-01-02"},
]
EVENTS = [{
    "id": "espn:401878728", "league": "eng.1", "sport": "soccer",
    "home": {"name": "Brighton & Hove Albion"},
    "away": {"name": "Manchester United"},
    "date": "2027-01-02T12:30Z", "kickoffMs": int(KICK * 1000),
    "status": "scheduled", "phase": "scheduled", "clock": "",
    "homeScore": "0", "awayScore": "0",
}]
ODDS = {"available": True, "markets": [
    {"id": "asian-handicap", "bookmaker": "SBOBET", "values": [
        {"value": "Brighton & Hove Albion -0.5", "odd": "1.83"},
        {"value": "Manchester United +0.5", "odd": "2.11"}]},
    {"id": "total-corners", "bookmaker": "Pinnacle", "values": [
        {"value": "Tài 9.5", "odd": "1.86"},
        {"value": "Xỉu 9.5", "odd": "1.98"}]},
]}
INFO = {"available": True, "leagueName": "English Premier League",
        "standings": {
            # Shape thật Brighton-Man Utd vòng 19: rank/points có,
            # teamStats chỉ avgOnTarget(+bigChances), KHÔNG avgXg.
            "home": {"rank": 3, "points": 34, "played": 18,
                     "goalsFor": 37, "goalsAgainst": 12,
                     "group": "2026-27 English Premier League"},
            "away": {"rank": 15, "points": 17, "played": 18,
                     "goalsFor": 25, "goalsAgainst": 35,
                     "group": "2026-27 English Premier League"}},
        "form": {"home": ["W", "D", "W", "W", "D"],
                 "away": ["D", "L", "L", "W", "W"]},
        "lastFive": {"home": [{"gf": 2, "ga": 0}] * 5,
                     "away": [{"gf": 1, "ga": 2}] * 5},
        "teamStats": {"home": {"avgCorners": 6.0, "avgFouls": 14.5,
                               "avgOnTarget": 5.8, "avgBigChances": 2.5,
                               "avgPossession": 59.21},
                      "away": {"avgCorners": 5.1, "avgFouls": 12.4,
                               "avgOnTarget": 5.9}},
        "referee": "P. Tierney",
        "refereeStats": {"name": "Paul Tierney", "matches": 20,
                         "cardsPerMatch": 3.85},
        "lineup": {"predicted": True,
                   "home": {"startXI": [{}] * 11},
                   "away": {"startXI": [{}] * 11}},
        "weather": {"windKmh": 16, "rainChance": 0}}


def fetcher_factory(odds=ODDS, events=EVENTS):
    def fetch(url, timeout=60):
        if "/fixtures" in url:
            return {"events": events}
        if "/odds-pl" in url:
            return odds
        if "/match-info" in url:
            return INFO
        raise AssertionError(url)
    return fetch


class TestPredictionCron(unittest.TestCase):
    def test_date_only_kickoff_fail_closed(self):
        self.assertIsNone(parse_kickoff("2027-01-02"))
        items = due_triggers(ACTIVE[0], NOW, {})
        self.assertEqual(items[0]["due"], False)
        self.assertIn("thiếu kickoff", items[0]["reason"])

    def test_brighton_dedupe_espn_wins(self):
        merged, matched = pc.merge_fixtures(ACTIVE, EVENTS)
        self.assertEqual(matched, 2)
        deduped = dedupe_matches(merged)
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0]["web_match_id"], "espn_eng_1_401878728")
        self.assertEqual(deduped[0]["kickoff"], "2027-01-02T12:30:00+00:00")
        self.assertEqual(deduped[0]["league"], "eng.1")

    def test_early_fires_with_odds_and_match_data(self):
        calls = []

        def poster(payload):
            calls.append(payload)
            return 200, {"top_picks": [{"selection": "x"}]}

        summary = pc.run_prediction_cycle(
            ACTIVE, NOW, poster, fetcher=fetcher_factory(), fired={})
        self.assertEqual(summary["due"], 1)
        self.assertEqual(summary["fired"], 1)
        self.assertEqual(len(calls), 1)
        payload = calls[0]
        self.assertEqual(payload["match_id"], "espn_eng_1_401878728")
        self.assertEqual(payload["endpoint"], "/api/predictions/evaluate")
        self.assertEqual(len(payload["odds_data"]), 4)
        hdc = [o for o in payload["odds_data"] if o["sub_type"] == "HDC"][0]
        self.assertEqual(hdc["side"], "HOME")
        self.assertEqual(hdc["line"], -0.5)
        self.assertIn("SBOBET", hdc["selection_name"])
        self.assertEqual(hdc["opposite_odds"], [2.11])
        md = payload["match_data"]
        self.assertAlmostEqual(md["home"]["season"]["gf"], 37 / 18)
        self.assertEqual(md["home"]["recent"]["cf"], 6.0)
        # Wiring xG/Elo: cron phải truyền avgOnTarget/bigChances/rank.
        self.assertEqual(md["home"]["avgOnTarget"], 5.8)
        self.assertEqual(md["home"]["avgBigChances"], 2.5)
        self.assertEqual(md["away"]["avgOnTarget"], 5.9)
        self.assertEqual(md["home"]["rank"], 3)
        self.assertEqual(md["away"]["standing"]["points"], 17)
        self.assertEqual(md["league_slug"], "eng.1")
        self.assertEqual(md["referee"]["avg_cards"], 3.85)
        # Lineup predicted không được khẳng định đã chốt XI.
        self.assertFalse(md["has_lineup"])

    def test_brighton_payload_no_missing_xg_elo_estimated_labelled(self):
        """Production wiring: cron match_data -> adapter(rating_store)
        -> run_match. Brighton không xG thật/elo nguồn: xG estimated
        từ avgOnTarget+bigChances, Elo seed BXH rank/points; payload
        hết missing xg/elo và estimated ghi rõ, không giả xG thật."""
        from src.adapter import build_engine_inputs
        from src.pipeline import MusePredictionPipeline
        from src.team_ratings import TeamRatingStore

        calls = []
        pc.run_prediction_cycle(
            ACTIVE, NOW,
            lambda p: calls.append(p) or (200, {"top_picks": []}),
            fetcher=fetcher_factory(), fired={})
        payload = calls[0]
        store = TeamRatingStore(":memory:", supabase=False)
        ctx, odds, suspended = build_engine_inputs(
            payload["match_data"], payload["odds_data"],
            rating_store=store)
        self.assertFalse(suspended)
        self.assertTrue(ctx["home"]["recent"]["xg_estimated"])
        self.assertAlmostEqual(ctx["home"]["recent"]["xgf"],
                               round(0.22 * 5.8 + 0.18 * 2.5, 3))
        self.assertAlmostEqual(ctx["away"]["recent"]["xgf"],
                               round(0.30 * 5.9, 3))
        self.assertGreater(ctx["home"]["elo"], ctx["away"]["elo"])
        self.assertEqual(ctx["elo"]["source"],
                         "elo-dong-team-ratings")
        pipe = MusePredictionPipeline(rating_store=store)
        result = pipe.run_match(payload["match_id"], ctx, odds)
        missing = result["missing_fields"]
        self.assertNotIn("home.xg_layers", missing)
        self.assertNotIn("away.xg_layers", missing)
        self.assertNotIn("home.elo", missing)
        self.assertNotIn("away.elo", missing)
        dq = result["data_quality"]
        self.assertTrue(dq["xg"]["home"]["estimated"])
        self.assertTrue(dq["xg"]["away"]["estimated"])
        self.assertIn("estimated", dq["xg"]["home"]["source"])
        self.assertGreater(dq["elo"]["home"], dq["elo"]["away"])
        self.assertIn("ước tính", result["ui_status"]["note"])
        self.assertTrue(result["top_picks"])

    def test_odds_to_feed_dc_cards_spread_all_books_ladder(self):
        """odds-lane: DC + chap the + ladder moi nha khong roi o cron."""
        markets = [
            {"id": "double-chance-first-half", "bookmaker": "SBOBET",
             "provider": "PropLine", "source": "propline",
             "values": [
                 {"value": "Brighton & Hove Albion hoặc Hòa", "odd": 1.4},
                 {"value": "Manchester United hoặc Hòa", "odd": 1.55},
                 {"value": "Brighton & Hove Albion hoặc "
                           "Manchester United", "odd": 1.3}]},
            {"id": "cards-spread-second-half", "bookmaker": "Pinnacle",
             "values": [
                 {"value": "Brighton & Hove Albion -0.5", "odd": 2.1},
                 {"value": "Manchester United +0.5", "odd": 1.75}],
             "lines": [
                 {"line": -0.5, "bookmaker": "Pinnacle", "isMain": True,
                  "distFromMain": 0, "overround": 1.048,
                  "values": [
                      {"value": "Brighton & Hove Albion -0.5",
                       "odd": 2.1, "openingOdd": 2.2},
                      {"value": "Manchester United +0.5", "odd": 1.75}]},
                 {"line": -0.5, "bookmaker": "SBOBET", "isMain": True,
                  "distFromMain": 0,
                  "values": [
                      {"value": "Brighton & Hove Albion -0.5",
                       "odd": 2.05},
                      {"value": "Manchester United +0.5", "odd": 1.8}]}]},
        ]
        feed = pc.odds_to_feed(markets, "Brighton & Hove Albion",
                               "Manchester United")
        self.assertEqual(len(feed), 3 + 4)
        dc = [f for f in feed if f["sub_type"] == "DC"]
        self.assertEqual({f["side"] for f in dc},
                         {"HOME_DRAW", "DRAW_AWAY", "HOME_AWAY"})
        self.assertTrue(all(f["period"] == "H1" for f in dc))
        cards = [f for f in feed if f["sub_type"] == "CARDS_HDC"]
        self.assertEqual({f["bookmaker"] for f in cards},
                         {"Pinnacle", "SBOBET"})
        self.assertTrue(all(f["period"] == "H2" for f in cards))
        pin_home = [f for f in cards if f["bookmaker"] == "Pinnacle"
                    and f["side"] == "HOME"][0]
        self.assertEqual(pin_home["opening_odds"], 2.2)
        self.assertEqual(pin_home["opposite_odds"], [1.75])

    def test_no_odds_fail_closed_no_evaluate(self):
        calls = []
        summary = pc.run_prediction_cycle(
            ACTIVE, NOW, lambda p: calls.append(p) or (200, {}),
            fetcher=fetcher_factory(odds={"available": False, "markets": []}),
            fired={})
        self.assertEqual(summary["fired"], 0)
        self.assertEqual(calls, [])
        self.assertEqual(summary["skipped"].get("no_odds"), 1)

    def test_finished_fires_with_score_no_odds_needed(self):
        events = [dict(EVENTS[0], status="post", phase="post",
                       homeScore="2", awayScore="1")]
        calls = []

        def poster(payload):
            calls.append(payload)
            return 200, {"status": "recorded", "settled": 0}

        summary = pc.run_prediction_cycle(
            ACTIVE, KICK + 3 * 3600, poster,
            fetcher=fetcher_factory(events=events), fired={})
        self.assertEqual(summary["fired"], 1)
        self.assertEqual(calls[0]["endpoint"], "/api/predictions/finished")
        self.assertEqual(calls[0]["match_data"]["home_score"], 2)
        self.assertEqual(calls[0]["match_data"]["away_score"], 1)
        self.assertEqual(calls[0]["match_data"]["status"], "FT")

    def test_ht_brighton_status_in_phase_halftime_fires_luot3(self):
        # Fixtures that 20:33 VN 02/01/2027: status=in phase=halftime
        # statusDetail=HT clock tieng Viet, ti so 1-0, Brighton -1.5.
        events = [dict(EVENTS[0], status="in", phase="halftime",
                       statusDetail="HT", period=1,
                       clock="Nghỉ giữa hiệp",
                       homeScore="1", awayScore="0")]
        odds = {"available": True, "markets": [
            {"id": "asian-handicap", "bookmaker": "Unibet", "values": [
                {"value": "Brighton -1.5", "odd": "1.94"},
                {"value": "Manchester United +1.5", "odd": "1.78"}]}]}
        calls = []
        summary = pc.run_prediction_cycle(
            ACTIVE, KICK + 63 * 60,
            lambda p: calls.append(p) or (200, {"top_picks": [{}]}),
            fetcher=fetcher_factory(odds=odds, events=events),
            fired={}, triggers_only={"HALF_TIME", "FINISHED"})
        self.assertEqual(summary["fired"], 1)
        self.assertEqual(calls[0]["trigger"], "HALF_TIME")
        self.assertEqual(calls[0]["endpoint"], "/api/predictions/evaluate")
        md = calls[0]["match_data"]
        self.assertEqual(md["status"], "HT")
        self.assertEqual(md["minute"], 45)
        self.assertEqual(md["home_score"], 1)
        self.assertEqual(md["away_score"], 0)
        self.assertEqual(calls[0]["odds_data"][0]["line"], -1.5)

    def test_triggers_only_ht_skips_early_refresh(self):
        calls = []
        summary = pc.run_prediction_cycle(
            ACTIVE, NOW, lambda p: calls.append(p) or (200, {}),
            fetcher=fetcher_factory(), fired={},
            triggers_only={"HALF_TIME", "FINISHED"})
        self.assertEqual(summary["due"], 0)
        self.assertEqual(calls, [])

    def test_lineup_supersedes_early_same_cycle(self):
        calls = []
        summary = pc.run_prediction_cycle(
            ACTIVE, KICK - 35 * 60,
            lambda p: calls.append(p) or (200, {"top_picks": []}),
            fetcher=fetcher_factory(), fired={})
        self.assertEqual(summary["fired"], 1)
        self.assertEqual(len(calls), 1)
        # XI còn predicted ở T-35: refresh EARLY, chưa khẳng định LINEUP.
        self.assertEqual(calls[0]["trigger"], "EARLY")
        calls.clear()
        summary = pc.run_prediction_cycle(
            ACTIVE, KICK - 9 * 60,
            lambda p: calls.append(p) or (200, {"top_picks": []}),
            fetcher=fetcher_factory(), fired={})
        self.assertEqual(summary["fired"], 1)
        self.assertEqual(calls[0]["trigger"], "LINEUP_CONFIRMED")
        self.assertFalse(calls[0]["match_data"]["has_lineup"])


if __name__ == "__main__":
    unittest.main()
