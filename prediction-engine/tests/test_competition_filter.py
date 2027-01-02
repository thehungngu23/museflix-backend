"""Test lọc đa giải (Sếp 19:27 02/01/2027): Elo/xG chỉ Domestic
League + UCL/UEL/UECL, Carabao/FA/Copa/giao hữu không đè giải chính;
rest_days đếm mọi giải, <=3 ngày giảm nhẹ thể lực; cúp quốc nội
Lượt 1 luôn THAM KHẢO, Lượt 2 sau XI chính thức mới nâng tin cậy.

Chạy: python3 -m unittest tests.test_competition_filter -v
"""
import copy
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.adapter import build_engine_inputs  # noqa: E402
from src.collectors.data_booster import DataBooster  # noqa: E402
from src.collectors.derived import (apply_elo, elo_from_last_ten,  # noqa: E402
                                    enrich_context, fatigue_factor,
                                    goals_layer_fallback, rest_detail)
from src.competitions import classify_competition, entry_eligible  # noqa: E402
from src.core.confidence_scorer import (BetCandidate,  # noqa: E402
                                        calculate_confidence_score)
from src.core.ranker import score_candidate  # noqa: E402
from src.engines.goals_engine import forecast as goals_forecast  # noqa: E402
from src.schema import MatchContext, TeamStatsLayers  # noqa: E402
from src.team_ratings import TeamRatingStore  # noqa: E402

FULL = [
    {"name": "Arsenal", "group": "2026-27 English Premier League",
     "played": 17, "points": 38, "goalsFor": 29, "goalsAgainst": 15},
    {"name": "Chelsea", "group": "2026-27 English Premier League",
     "played": 17, "points": 28, "goalsFor": 26, "goalsAgainst": 20},
]


def make_ctx(league="eng.1", league_name="English Premier League",
             last_ten_home=None, kickoff="2027-01-10T17:30Z",
             coverage=None, flat=None):
    by_name = {r["name"]: r for r in FULL}
    stats = TeamStatsLayers(flat=flat or {}, season_coverage=coverage)
    return MatchContext(
        fixture_id="fx1", home="Arsenal", away="Chelsea",
        league=league, league_name=league_name, kickoff_iso=kickoff,
        teams={
            "home": {"name": "Arsenal", "standing": by_name["Arsenal"],
                     "form": ["W", "W", "D", "W", "L"],
                     "last_ten": last_ten_home or [],
                     "venue_last_five": last_ten_home or [],
                     "stats": stats},
            "away": {"name": "Chelsea", "standing": by_name["Chelsea"],
                     "form": ["D", "L", "W", "D", "L"],
                     "last_ten": [], "venue_last_five": [],
                     "stats": TeamStatsLayers()},
        },
        raw_info={"standings": {"full": FULL}})


class TestClassify(unittest.TestCase):
    def test_slugs_real(self):
        for slug in ("eng.1", "eng.2", "ksa.1", "esp.1"):
            c = classify_competition(slug)
            self.assertEqual(c["kind"], "domestic_league", slug)
            self.assertTrue(c["elo_xg_eligible"])
        for slug, label in (("uefa.champions", "UCL"),
                            ("uefa.europa", "UEL"),
                            ("uefa.europa.conf", "UECL")):
            c = classify_competition(slug)
            self.assertEqual((c["kind"], c["label"]),
                             ("uefa_club", label))
            self.assertTrue(c["elo_xg_eligible"])
        for slug in ("eng.fa", "eng.league_cup", "esp.copa_del_rey"):
            c = classify_competition(slug)
            self.assertEqual(c["kind"], "domestic_cup", slug)
            self.assertFalse(c["elo_xg_eligible"])
            self.assertTrue(c["confidence_cap_tham_khao"])
        self.assertEqual(classify_competition(
            "fifa.friendly")["kind"], "friendly")
        # AFC Champions không thuộc UCL/UEL/UECL: loại, không cap.
        afc = classify_competition("afc.champions")
        self.assertFalse(afc["elo_xg_eligible"])
        self.assertFalse(afc["confidence_cap_tham_khao"])
        self.assertEqual(classify_competition(
            None, "FA Cup")["kind"], "domestic_cup")
        self.assertEqual(classify_competition(
            None, "Carabao Cup")["kind"], "domestic_cup")
        self.assertEqual(classify_competition(
            None, "Championship")["kind"], "domestic_league")
        self.assertFalse(classify_competition(
            None, None)["elo_xg_eligible"])

    def test_entry_filter(self):
        self.assertFalse(entry_eligible(
            {"leagueSlug": "eng.league_cup"}, "eng.1"))
        self.assertTrue(entry_eligible(
            {"leagueSlug": "uefa.champions"}, "eng.1"))
        # Thiếu slug: thừa hưởng giải trận sắp đá.
        self.assertTrue(entry_eligible({}, "eng.1"))
        self.assertFalse(entry_eligible({}, "eng.fa"))


class TestEloFilter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = TeamRatingStore(
            os.path.join(self.tmp.name, "r.db"), supabase=False)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_cup_finished_does_not_move_domestic_elo(self):
        booster = DataBooster(
            db_path=os.path.join(self.tmp.name, "b.db"),
            supabase=False)
        booster.ratings.seed_league("eng.1", FULL,
                                    as_of="2027-01-03T17:30Z")
        before = booster.get_elo("Arsenal", "Chelsea", "eng.1")
        # Thua đậm Carabao đội hình B: sổ booster vẫn ghi (H2H/trọng
        # tài), Elo giải chính không đổi, không tạo bucket cúp.
        self.assertTrue(booster.process_finished_match({
            "match_id": "cup1", "league": "eng.league_cup",
            "league_name": "Carabao Cup", "home": "Arsenal",
            "away": "Chelsea", "home_goals": 0, "away_goals": 4,
            "date": "2027-01-06", "status": "FINISHED",
            "referee": "Ref A"}))
        self.assertFalse(booster.last_elo_update["applied"])
        self.assertIn("loc-da-giai", booster.last_elo_update["note"])
        self.assertEqual(
            booster.get_elo("Arsenal", "Chelsea", "eng.1"), before)
        self.assertEqual(booster.ratings.list_ratings(
            "eng.league_cup"), [])
        self.assertEqual(booster.get_h2h("Arsenal", "Chelsea")["n"], 1)
        # Trận cúp sắp đá mượn Elo giải chính.
        cup_elo = booster.get_elo("Arsenal", "Chelsea", "eng.fa")
        self.assertEqual(cup_elo["home"], before["home"])
        booster.close()

    def test_uefa_finished_updates_uefa_bucket(self):
        out = self.store.apply_finished({
            "match_key": "id:ucl1", "league": "uefa.champions",
            "home": "Arsenal", "away": "Bayern", "home_goals": 2,
            "away_goals": 1, "played_at": "2027-01-20"})
        self.assertTrue(out["applied"])
        self.assertGreater(out["delta"], 0)

    def test_seed_cup_league_refused(self):
        self.assertIsNone(self.store.ensure_team(
            "eng.fa", "Arsenal", standing=FULL[0]))
        self.assertEqual(self.store.seed_league("eng.fa", FULL), {})

    def test_last_ten_graph_excludes_cup(self):
        rows_home, rows_away = [], []
        for i in range(6):
            date = "2026-12-%02d" % (i + 1)
            rows_home.append({"date": date, "homeAway": "home",
                              "opponent": "Chelsea", "gf": 2, "ga": 0,
                              "leagueSlug": "eng.1"})
            rows_away.append({"date": date, "homeAway": "away",
                              "opponent": "Arsenal", "gf": 0, "ga": 2,
                              "leagueSlug": "eng.1"})
        # Thêm trận Carabao Arsenal thua 0-5: không được kéo Elo.
        rows_home.append({"date": "2026-12-20", "homeAway": "home",
                          "opponent": "Chelsea", "gf": 0, "ga": 5,
                          "leagueSlug": "eng.league_cup"})
        rows_away.append({"date": "2026-12-20", "homeAway": "away",
                          "opponent": "Arsenal", "gf": 5, "ga": 0,
                          "leagueSlug": "eng.league_cup"})
        ctx = make_ctx(last_ten_home=rows_home)
        ctx.teams["away"]["last_ten"] = rows_away
        table = elo_from_last_ten([ctx])
        self.assertEqual(table["Arsenal"]["n"], 6)
        self.assertGreater(table["Arsenal"]["elo"], 1500)

    def test_cup_ctx_uses_domestic_rating(self):
        self.store.seed_league("eng.1", FULL,
                               as_of="2027-01-03T17:30Z")
        ctx = make_ctx(league="eng.fa", league_name="FA Cup")
        apply_elo([ctx], rating_store=self.store)
        self.assertEqual(ctx.elo["source"], "elo-dong-team-ratings")
        self.assertGreater(ctx.elo["home"], ctx.elo["away"])
        self.assertEqual(self.store.list_ratings("eng.fa"), [])


class TestXgAndRestFilter(unittest.TestCase):
    def test_recent_venue_layers_exclude_cup(self):
        rows = [
            {"date": "2027-01-03", "gf": 2, "ga": 0,
             "leagueSlug": "eng.1"},
            {"date": "2027-01-06", "gf": 0, "ga": 4,
             "leagueSlug": "eng.league_cup"},
            {"date": "2026-12-28", "gf": 3, "ga": 1,
             "leagueSlug": "uefa.champions"},
        ]
        ctx = make_ctx(last_ten_home=rows)
        layers = goals_layer_fallback(ctx, "home")
        self.assertEqual(layers["recent"]["n"], 2)
        self.assertEqual(layers["recent"]["gf"], 2.5)
        self.assertEqual(layers["venue"]["n"], 2)

    def test_xg_coverage_scope_filter(self):
        flat = {"avgXg": 1.8, "avgXgAgainst": 0.9, "xgMatches": 5}
        # Coverage scope cúp: bỏ xG dù số đẹp.
        ctx = make_ctx(coverage={"league": "eng.league_cup"},
                       flat=flat)
        meta = goals_layer_fallback(ctx, "home")["_xg"]
        self.assertIsNone(meta["xgf"])
        self.assertIn("bi loc", meta["source"])
        # Trận cúp, coverage xác nhận scope giải chính: giữ xG.
        ctx = make_ctx(league="eng.fa", league_name="FA Cup",
                       coverage={"league": "eng.1"}, flat=flat)
        meta = goals_layer_fallback(ctx, "home")["_xg"]
        self.assertEqual(meta["xgf"], 1.8)
        # Trận cúp, không coverage: fail-closed bỏ xG.
        ctx = make_ctx(league="eng.fa", league_name="FA Cup",
                       flat=flat)
        meta = goals_layer_fallback(ctx, "home")["_xg"]
        self.assertIsNone(meta["xgf"])

    def test_rest_counts_all_competitions_fatigue(self):
        rows = [
            {"date": "2027-01-03T17:30Z", "gf": 2, "ga": 0,
             "leagueSlug": "eng.1"},
            {"date": "2027-01-08T20:00Z", "gf": 0, "ga": 1,
             "leagueSlug": "eng.league_cup"},
        ]
        ctx = make_ctx(last_ten_home=rows,
                       kickoff="2027-01-10T17:30Z")
        detail = rest_detail(ctx, "home")
        # Trận gần nhất là Carabao 08/01: nghỉ ~1.9 ngày, vẫn đếm.
        self.assertLessEqual(detail["rest_days"], 3)
        self.assertTrue(detail["congested"])
        self.assertEqual(detail["last_match_league"],
                         "eng.league_cup")
        self.assertEqual(detail["fatigue_factor"], 0.965)
        self.assertEqual(fatigue_factor(3), 0.98)
        self.assertEqual(fatigue_factor(7), 1.0)
        self.assertEqual(fatigue_factor(None), 1.0)
        enrich_context(ctx)
        shock = ctx.derived["lineup_shock"]["home"]
        self.assertEqual(shock["fatigue_factor"], 0.965)
        self.assertEqual(ctx.derived["competition"]["kind"],
                         "domestic_league")

    def test_goals_mu_fatigue_reduces_tired_team(self):
        base = {
            "phase": "EARLY",
            "home": {"season": {"gf": 2.0, "ga": 1.0, "n": 18},
                     "recent": {"gf": 2.0, "ga": 1.0, "n": 10},
                     "elo": 1600},
            "away": {"season": {"gf": 1.2, "ga": 1.5, "n": 18},
                     "recent": {"gf": 1.2, "ga": 1.5, "n": 10},
                     "elo": 1500},
            "league": {"home_goals": 1.5, "away_goals": 1.2},
        }
        rested = goals_forecast(copy.deepcopy(base))
        tired_ctx = copy.deepcopy(base)
        tired_ctx["home"]["rest_days"] = 2
        tired = goals_forecast(tired_ctx)
        self.assertLess(tired.mu_home_ft, rested.mu_home_ft)
        self.assertAlmostEqual(
            tired.mu_home_ft / rested.mu_home_ft, 0.965, places=2)
        self.assertEqual(tired.mu_away_ft, rested.mu_away_ft)


def strong_bet(**kw):
    base = dict(market_group="HDC", period="FT",
                selection="Arsenal -0.5", odds=1.95,
                opposite_odds=[1.95], opening_odds=2.05,
                p_calibrated=0.72, p_secondary_model=0.70,
                phase="EARLY", has_lineup=False, lineup_shock=0.0,
                context_matched=True, has_xg=True, has_corners=True)
    base.update(kw)
    return BetCandidate(**base)


class TestCupConfidenceCap(unittest.TestCase):
    def test_cup_luot1_always_tham_khao(self):
        out = calculate_confidence_score(strong_bet(
            competition_kind="domestic_cup"))
        self.assertEqual(out["tier"], "LOW")
        self.assertIn("THAM KHẢO", out["badge"])
        self.assertLessEqual(out["confidence_score"], 59.0)
        self.assertTrue(out["domestic_cup_cap"])
        # Cùng kèo ở giải chính Lượt 1 đủ XI/xG/góc: không cap cúp
        # (lane nhãn L1/L2: thiếu XI thì giải chính cũng Tham khảo).
        league_out = calculate_confidence_score(strong_bet(
            competition_kind="domestic_league",
            has_lineup=True, official_lineup=True))
        self.assertGreater(league_out["confidence_score"], 59.0)
        self.assertFalse(league_out["domestic_cup_cap"])

    def test_cup_luot2_official_xi_lifts_cap(self):
        out = calculate_confidence_score(strong_bet(
            competition_kind="domestic_cup", phase="LINEUP_CONFIRMED",
            has_lineup=True, official_lineup=True))
        self.assertFalse(out["domestic_cup_cap"])
        self.assertGreater(out["confidence_score"], 59.0)
        # Pha LINEUP nhưng XI chưa chính thức: vẫn cap.
        out2 = calculate_confidence_score(strong_bet(
            competition_kind="domestic_cup", phase="LINEUP_CONFIRMED",
            has_lineup=False, official_lineup=False))
        self.assertTrue(out2["domestic_cup_cap"])
        self.assertEqual(out2["tier"], "LOW")

    def test_ranker_cap_from_context_league(self):
        cand = {"market": "HDC", "period": "FT",
                "selection": "Arsenal -0.5", "side": "Arsenal",
                "line": -0.5, "odd": 1.95, "p_win": 0.72,
                "p_market": 0.5, "p_implied": 0.5,
                "opening_odd": 2.05, "uncertainty": 0.1,
                "phase": "EARLY"}
        scored = score_candidate(
            dict(cand), {"phase": "EARLY", "league": "eng.fa",
                         "league_name": "FA Cup",
                         "lineup_confirmed": False,
                         "official_lineup": False,
                         "context_matched": True})
        self.assertTrue(scored["domestic_cup_cap"])
        self.assertEqual(scored["confidence_label"], "THAM KHẢO")
        self.assertLessEqual(scored["score"], 59.0)
        scored2 = score_candidate(
            dict(cand, phase="LINEUP_CONFIRMED"),
            {"phase": "LINEUP_CONFIRMED", "league": "eng.fa",
             "league_name": "FA Cup", "lineup_confirmed": True,
             "official_lineup": True, "context_matched": True})
        self.assertFalse(scored2["domestic_cup_cap"])

    def test_adapter_preserves_competition_and_gates_xg(self):
        raw = {"league": "eng.league_cup",
               "league_name": "Carabao Cup", "status": "NS",
               "home": {"avgOnTarget": 5.0, "avgBigChances": 2.0},
               "away": {"avgOnTarget": 4.0}}
        ctx, _, _ = build_engine_inputs(raw, [])
        self.assertEqual(ctx["league_slug"], "eng.league_cup")
        self.assertEqual(ctx["competition"]["kind"], "domestic_cup")
        # xG estimated bị gate khi scope không xác nhận giải chính.
        self.assertNotIn("xgf", ctx["home"].get("recent") or {})
        raw2 = dict(raw, league="eng.1",
                    league_name="English Premier League")
        ctx2, _, _ = build_engine_inputs(raw2, [])
        self.assertIn("xgf", ctx2["home"]["recent"])


if __name__ == "__main__":
    unittest.main()
