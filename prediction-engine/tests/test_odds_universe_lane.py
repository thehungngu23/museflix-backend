"""Odds-lane 02/01/2027: candidate universe khong cat 15 cua.

Ladder moi nha cai/moi moc x 1X2/HDC/OU/BTTS/DC/goc/the H1+FT+H2
tu payload shape that (gia mau) phai vao du candidate production
(cron odds_data -> adapter -> run_match) va snapshot
(normalize_item -> build_candidates). Khong bia alt: chi value
payload co.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.adapter import build_engine_inputs  # noqa: E402
from src.collectors.pre_match_api import normalize_item  # noqa: E402
from src.pipeline import MusePredictionPipeline, build_candidates  # noqa: E402
from src.collectors.derived import enrich_context  # noqa: E402

BOOKS = ["SBOBET", "Pinnacle", "Bet365"]


def _feed():
    """odds_data dang cron: moi nha/moi moc/period, gia mau hop le."""
    feed = []

    def add(group, sub, period, side, line, name, odd, book, opp):
        feed.append({
            "market_group": group, "sub_type": sub, "period": period,
            "side": side, "line": line,
            "selection_name": "%s (%s)" % (name, book), "odds": odd,
            "bookmaker": book, "provider": "PropLine",
            "source": "propline", "opposite_odds": opp,
            "opening_odds": odd + 0.05, "is_main_line": True,
            "dist_from_main": 0.0, "consensus_books": 42})

    for period in ("FT", "H1", "H2"):
        for i, book in enumerate(BOOKS):
            d = i * 0.02
            add("1X2", "1X2", period, "HOME", 0, "Arsenal", 2.0 + d, book,
                [3.4, 3.6])
            add("1X2", "1X2", period, "DRAW", 0, "Hòa", 3.4, book,
                [2.0 + d, 3.6])
            add("1X2", "1X2", period, "AWAY", 0, "Chelsea", 3.6, book,
                [2.0 + d, 3.4])
            for line in (-0.5, -1.0, -1.5):
                add("HDC", "HDC", period, "HOME", line,
                    "Arsenal %s" % line, 1.9 + d, book, [1.95])
                add("HDC", "HDC", period, "AWAY", -line,
                    "Chelsea +%s" % abs(line), 1.95, book, [1.9 + d])
            for line in (1.5, 2.5, 3.5):
                add("OU", "OU", period, "OVER", line,
                    "Tài %s" % line, 1.9 + d, book, [1.95])
                add("OU", "OU", period, "UNDER", line,
                    "Xỉu %s" % line, 1.95, book, [1.9 + d])
            add("BTTS", "BTTS", period, "YES", 0, "Có", 1.85 + d, book,
                [1.95])
            add("BTTS", "BTTS", period, "NO", 0, "Không", 1.95, book,
                [1.85 + d])
            add("DC", "DC", period, "HOME_DRAW", 0, "Arsenal hoặc Hòa",
                1.30 + d, book, [1.65, 1.28])
            add("DC", "DC", period, "DRAW_AWAY", 0, "Chelsea hoặc Hòa",
                1.65, book, [1.30 + d, 1.28])
            add("DC", "DC", period, "HOME_AWAY", 0,
                "Arsenal hoặc Chelsea", 1.28, book, [1.30 + d, 1.65])
            for line in (8.5, 9.5, 10.5):
                add("CORNERS", "CORNERS_OU", period, "OVER", line,
                    "Tài góc %s" % line, 1.9 + d, book, [1.95])
                add("CORNERS", "CORNERS_OU", period, "UNDER", line,
                    "Xỉu góc %s" % line, 1.95, book, [1.9 + d])
            add("CORNERS", "CORNERS_HDC", period, "HOME", -1.5,
                "Arsenal chấp góc -1.5", 1.95 + d, book, [1.9])
            add("CORNERS", "CORNERS_HDC", period, "AWAY", 1.5,
                "Chelsea chấp góc +1.5", 1.9, book, [1.95 + d])
            for line in (3.5, 4.5, 5.5):
                add("CARDS", "CARDS_OU", period, "OVER", line,
                    "Tài thẻ %s" % line, 1.9 + d, book, [1.95])
                add("CARDS", "CARDS_OU", period, "UNDER", line,
                    "Xỉu thẻ %s" % line, 1.95, book, [1.9 + d])
            add("CARDS", "CARDS_HDC", period, "HOME", -0.5,
                "Arsenal chấp thẻ -0.5", 2.1 + d, book, [1.75])
            add("CARDS", "CARDS_HDC", period, "AWAY", 0.5,
                "Chelsea chấp thẻ +0.5", 1.75, book, [2.1 + d])
    return feed


MATCH = {
    "status": "NS", "home_name": "Arsenal", "away_name": "Chelsea",
    "league": "eng.1",
    "home": {"name": "Arsenal",
             "season": {"gf": 2.0, "ga": 0.9, "cf": 6.5, "ca": 3.8,
                        "ff": 10.5, "n": 20},
             "recent": {"gf": 2.2, "ga": 0.8, "cf": 6.8, "ca": 3.5,
                        "ff": 10.0, "n": 5}},
    "away": {"name": "Chelsea",
             "season": {"gf": 1.5, "ga": 1.3, "cf": 5.2, "ca": 4.8,
                        "ff": 12.0, "n": 20},
             "recent": {"gf": 1.4, "ga": 1.4, "cf": 5.0, "ca": 5.0,
                        "ff": 12.5, "n": 5}},
    "referee": {"name": "Ref", "avg_cards": 4.2, "n": 15},
    "weather": {"windKmh": 10, "rainChance": 0},
}


class TestOddsUniverseLane(unittest.TestCase):
    def test_production_candidate_over_15_all_books_periods(self):
        feed = _feed()
        self.assertGreater(len(feed), 15)
        ctx, odds, suspended = build_engine_inputs(MATCH, feed)
        self.assertFalse(suspended)
        # Adapter giu bookmaker/provider, khong cat list.
        self.assertEqual(len(odds), len(feed))
        self.assertEqual({o["bookmaker"] for o in odds}, set(BOOKS))
        pipe = MusePredictionPipeline()
        result = pipe.run_match("odds-lane-test", ctx, odds)
        universe = result["candidate_universe"]
        self.assertGreater(universe["candidate_count"], 15)
        self.assertEqual(universe["candidate_count"], len(feed))
        by_mp = universe["candidates_by_market_period"]
        for period in ("FT", "H1", "H2"):
            for market in ("1X2", "HDC", "OU", "BTTS", "DC",
                           "CORNERS_OU", "CORNERS_HDC",
                           "CARDS_OU", "CARDS_HDC"):
                self.assertIn("%s.%s" % (market, period), by_mp,
                              "%s %s thieu candidate" % (market, period))
        self.assertTrue(result["top_picks"])
        self.assertIn(result["top_picks"][0].get("bookmaker"), BOOKS)

    def test_snapshot_candidate_over_15_all_books(self):
        markets = []
        for mid, vals in (
                ("over-under", [("Tài 2.5", 1.9), ("Xỉu 2.5", 1.9)]),
                ("double-chance-first-half",
                 [("Arsenal hoặc Hòa", 1.25), ("Chelsea hoặc Hòa", 1.8),
                  ("Arsenal hoặc Chelsea", 1.35)]),
                ("cards-spread-second-half",
                 [("Arsenal -0.5", 2.1), ("Chelsea +0.5", 1.75)])):
            lines = []
            for book in BOOKS:
                lines.append({
                    "line": 2.5 if mid == "over-under" else -0.5,
                    "bookmaker": book, "isMain": True, "distFromMain": 0,
                    "overround": 1.05,
                    "values": [{"value": v, "odd": o} for v, o in vals]})
            markets.append({"id": mid, "bookmaker": "SBOBET",
                            "provider": "PropLine", "source": "propline",
                            "values": [{"value": v, "odd": o}
                                       for v, o in vals],
                            "mainLine": lines[0]["line"],
                            "lines": lines,
                            "consensus": {"booksAvailable": 42}})
        item = {"fixture": {"id": "fx1", "date": "2027-01-03",
                            "home": {"name": "Arsenal"},
                            "away": {"name": "Chelsea"}},
                "info": {"homeName": "Arsenal", "awayName": "Chelsea",
                         "league": "eng.1"},
                "odds": {"available": True, "markets": markets}}
        ctx = normalize_item(item)
        enrich_context(ctx)
        candidates, _forecasts = build_candidates(ctx, "EARLY")
        # 3 market x 3 nha: OU 2 cua, DC H1 3 cua, chap the H2 2 cua
        self.assertEqual(len(candidates), 3 * (2 + 3 + 2))
        self.assertEqual({c["bookmaker"] for c in candidates}, set(BOOKS))
        self.assertTrue(any(c["market"] == "DC" and c["period"] == "H1"
                            for c in candidates))
        self.assertTrue(any(c["market"] == "CARD_HDC"
                            and c["period"] == "H2" for c in candidates))


if __name__ == "__main__":
    unittest.main()
