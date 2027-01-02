"""Test Elo động team_ratings (02/01/2027): seed BXH/phong độ, prior
blending 10 trận cuối mùa trước khi mùa mới <5, cập nhật FINISHED
idempotent qua DataBooster, mirror/hydrate Supabase (migration 018).

Chạy: python3 -m unittest tests.test_team_ratings -v
"""
import copy
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.collectors.data_booster import DataBooster  # noqa: E402
from src.collectors.derived import apply_elo, enrich_slate  # noqa: E402
from src.schema import MatchContext  # noqa: E402
from src.storage import PredictionStorage  # noqa: E402
from src.supabase_store import SupabaseStore  # noqa: E402
from src.team_ratings import (TeamRatingStore, blend_prior,  # noqa: E402
                              elo_delta, parse_season_label,
                              seed_elo_from_form,
                              seed_elo_from_standing)
from tests.test_supabase_storage import FakePostgrest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MIGRATION_018 = (ROOT.parent / "supabase-migrations"
                 / "018_muse_team_ratings.sql")

# BXH synthetic đúng shape standings.full thật (ESPN): group mang nhãn
# mùa, played/points/goalsFor/goalsAgainst.
FULL_MID_SEASON = [
    {"name": "Arsenal", "group": "2026-27 English Premier League",
     "rank": 1, "played": 17, "points": 38, "goalsFor": 29,
     "goalsAgainst": 15},
    {"name": "Chelsea", "group": "2026-27 English Premier League",
     "rank": 5, "played": 17, "points": 28, "goalsFor": 26,
     "goalsAgainst": 20},
    {"name": "Hull City", "group": "2026-27 English Premier League",
     "rank": 9, "played": 17, "points": 25, "goalsFor": 23,
     "goalsAgainst": 17},
    {"name": "Wolves", "group": "2026-27 English Premier League",
     "rank": 20, "played": 17, "points": 8, "goalsFor": 10,
     "goalsAgainst": 35},
]

FINISHED = {
    "match_id": "m-elo-1", "league": "eng.1", "season": "2026-27",
    "home": "Arsenal", "away": "Chelsea", "date": "2027-01-02",
    "home_goals": 2, "away_goals": 0, "status": "FINISHED",
    "referee": "Ref A",
}


def make_ctx(home="Arsenal", away="Chelsea", played=17,
             last_ten_home=None, last_ten_away=None, full=None,
             kickoff="2027-01-03T17:30Z"):
    full = FULL_MID_SEASON if full is None else full
    by_name = {r["name"]: r for r in full}
    return MatchContext(
        fixture_id="fx1", home=home, away=away, league="eng.1",
        kickoff_iso=kickoff,
        teams={
            "home": {"name": home, "standing": by_name.get(home),
                     "form": ["W", "W", "D", "W", "L"],
                     "last_ten": last_ten_home or []},
            "away": {"name": away, "standing": by_name.get(away),
                     "form": ["D", "L", "W", "D", "L"],
                     "last_ten": last_ten_away or []},
        },
        raw_info={"standings": {"full": full}})


class TestSeedFormulas(unittest.TestCase):
    def test_standing_seed_order_and_shrink(self):
        top, played = seed_elo_from_standing(FULL_MID_SEASON[0])
        bottom, _ = seed_elo_from_standing(FULL_MID_SEASON[3])
        self.assertEqual(played, 17)
        self.assertGreater(top, 1600)
        self.assertLess(bottom, 1400)
        # played=0: BXH chưa nói gì -> trung tính, prior gánh.
        self.assertEqual(seed_elo_from_standing(
            {"played": 0, "points": 0}), (1500.0, 0))
        self.assertIsNone(seed_elo_from_standing({"played": 3}))
        self.assertIsNone(seed_elo_from_standing(None))

    def test_form_seed(self):
        hot, n = seed_elo_from_form(["W", "W", "W", "D", "W"])
        cold, _ = seed_elo_from_form(["L", "L", "D", "L", "L"])
        self.assertEqual(n, 5)
        self.assertGreater(hot, 1550)
        self.assertLess(cold, 1450)
        self.assertIsNone(seed_elo_from_form([]))
        self.assertIsNone(seed_elo_from_form(None, []))

    def test_blend_prior_weights(self):
        prior = {"elo": 1700.0, "n": 10, "season": "2025-26"}
        elo, w = blend_prior(1500.0, 0, prior)
        self.assertEqual((elo, w), (1600.0, 0.5))
        elo, w = blend_prior(1500.0, 4, prior)
        self.assertAlmostEqual(w, 0.1)
        self.assertAlmostEqual(elo, 1520.0)
        # Mùa mới đủ 5 trận: hết blend. Prior mẫu quá ít: không dùng.
        self.assertEqual(blend_prior(1500.0, 5, prior), (1500.0, 0.0))
        self.assertEqual(blend_prior(1500.0, 1, {"elo": 1700, "n": 2}),
                         (1500.0, 0.0))
        self.assertEqual(blend_prior(1500.0, 1, None), (1500.0, 0.0))

    def test_delta_zero_sum_home_adv(self):
        # Đội bằng nhau, nhà thắng 1-0: delta dương nhưng < K/2 vì
        # kỳ vọng sân nhà đã >0.5.
        d = elo_delta(1500, 1500, 1, 0)
        self.assertTrue(0 < d < 10)
        # Khách thắng trên sân nhà bị kỳ vọng cao: mất nhiều hơn.
        self.assertLess(elo_delta(1500, 1500, 0, 1), -10)
        self.assertEqual(parse_season_label(
            "2026-27 English Premier League"), "2026-27")
        self.assertEqual(parse_season_label(2026), "2026-27")
        self.assertIsNone(parse_season_label("Premier League"))


class TestTeamRatingStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "pred.db")
        self.store = TeamRatingStore(self.db, supabase=False)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_seed_league_from_standings_and_form(self):
        seeded = self.store.seed_league(
            "eng.1", FULL_MID_SEASON,
            form_by_team={"Arsenal": ["W"] * 5},
            as_of="2027-01-03T17:30Z")
        self.assertEqual(len(seeded), 4)
        arsenal = self.store.get("eng.1", "Arsenal")
        wolves = self.store.get("eng.1", "Wolves")
        self.assertGreater(arsenal["elo"], wolves["elo"] + 200)
        self.assertEqual(arsenal["season"], "2026-27")
        self.assertEqual(arsenal["season_played"], 17)
        self.assertEqual(arsenal["matches"], 0)
        self.assertIn("standings", arsenal["seed_source"])
        # Seed lại cùng mùa không reseed/xóa cập nhật động.
        self.store.apply_finished({
            "match_key": "id:x1", "league": "eng.1",
            "home": "Arsenal", "away": "Chelsea", "home_goals": 3,
            "away_goals": 0, "played_at": "2027-01-04",
            "season": "2026-27"})
        elo_after = self.store.get("eng.1", "Arsenal")["elo"]
        self.store.seed_league("eng.1", FULL_MID_SEASON,
                               as_of="2027-01-05T00:00Z")
        again = self.store.get("eng.1", "Arsenal")
        self.assertEqual(again["elo"], elo_after)
        self.assertEqual(again["matches"], 1)

    def test_insufficient_seed_data_fail_closed(self):
        self.assertIsNone(self.store.ensure_team("eng.1", "Unknown FC"))
        self.assertIsNone(self.store.get("eng.1", "Unknown FC"))
        self.assertEqual(self.store.list_ratings("eng.1"), [])

    def test_prior_blending_early_season(self):
        early = [dict(r, played=2, points=6 if r["name"] == "Arsenal"
                      else 0, goalsFor=5, goalsAgainst=1)
                 for r in FULL_MID_SEASON[:2]]
        prior = {"elo": 1750.0, "n": 10, "season": "2025-26"}
        row = self.store.ensure_team(
            "eng.1", "Arsenal", standing=early[0],
            season="2026-27", as_of="2026-08-20T19:00Z", prior=prior)
        self.assertAlmostEqual(row["prior_weight"], 0.3)  # (5-2)/10
        self.assertEqual(row["prior_n"], 10)
        self.assertIn("prior-last10", row["seed_source"])
        seed_only, _ = seed_elo_from_standing(early[0])
        self.assertGreater(row["elo"], seed_only)

    def test_rollover_new_season_regresses_old_elo_as_prior(self):
        self.store.seed_league("eng.1", FULL_MID_SEASON,
                               as_of="2027-05-20T00:00Z")
        old = self.store.get("eng.1", "Arsenal")["elo"]
        new_season = {"name": "Arsenal",
                      "group": "2027-28 English Premier League",
                      "played": 1, "points": 3, "goalsFor": 2,
                      "goalsAgainst": 0}
        row = self.store.ensure_team(
            "eng.1", "Arsenal", standing=new_season,
            as_of="2027-08-15T16:30Z")
        self.assertEqual(row["season"], "2027-28")
        self.assertEqual(row["season_played"], 1)
        self.assertEqual(row["prior_season"], "2026-27")
        self.assertAlmostEqual(row["prior_elo"],
                               1500 + 0.75 * (old - 1500), places=1)
        self.assertAlmostEqual(row["prior_weight"], 0.4)

    def test_apply_finished_idempotent_and_pre_seed_guard(self):
        self.store.seed_league("eng.1", FULL_MID_SEASON,
                               as_of="2027-01-03T17:30Z")
        before_h = self.store.get("eng.1", "Arsenal")["elo"]
        before_a = self.store.get("eng.1", "Chelsea")["elo"]
        match = {"match_key": "id:m1", "league": "eng.1",
                 "home": "Arsenal", "away": "Chelsea",
                 "home_goals": 2, "away_goals": 0,
                 "played_at": "2027-01-03T17:30Z", "season": "2026-27"}
        # Đá đúng mốc seed (trận sắp đá lúc seed): áp được.
        out = self.store.apply_finished(dict(match))
        self.assertTrue(out["applied"])
        self.assertGreater(out["delta"], 0)
        h = self.store.get("eng.1", "Arsenal")
        a = self.store.get("eng.1", "Chelsea")
        self.assertAlmostEqual(h["elo"] - before_h,
                               -(a["elo"] - before_a), places=1)
        self.assertEqual((h["matches"], h["season_played"]), (1, 18))
        # Gọi lại: không cộng delta lần hai.
        out2 = self.store.apply_finished(dict(match))
        self.assertFalse(out2["applied"])
        self.assertEqual(self.store.get("eng.1", "Arsenal")["elo"],
                         h["elo"])
        # Trận cũ trước mốc seed (đã trong BXH): delta 0, ghi sổ.
        old = dict(match, match_key="id:old", played_at="2026-12-20")
        out3 = self.store.apply_finished(old)
        self.assertFalse(out3["applied"])
        self.assertEqual(out3["delta"], 0.0)
        self.assertEqual(self.store.get("eng.1", "Arsenal")["elo"],
                         h["elo"])
        self.assertEqual(self.store.get("eng.1", "Arsenal")["matches"],
                         1)


class TestDataBoosterElo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "pred.db")
        self.booster = DataBooster(db_path=self.db, supabase=False)

    def tearDown(self):
        self.booster.close()
        self.tmp.cleanup()

    def test_finished_updates_elo_once(self):
        self.assertTrue(self.booster.process_finished_match(
            copy.deepcopy(FINISHED)))
        elo = self.booster.get_elo("Arsenal", "Chelsea", "eng.1")
        self.assertEqual(elo["source"], "elo-dong-team-ratings")
        self.assertGreater(elo["home"], 1500)
        self.assertLess(elo["away"], 1500)
        self.assertEqual(elo["n_home"], 1)
        # POST lại cùng trận: booster duplicate + Elo không đổi.
        self.assertFalse(self.booster.process_finished_match(
            copy.deepcopy(FINISHED)))
        self.assertEqual(
            self.booster.get_elo("Arsenal", "Chelsea", "eng.1"), elo)
        # Instance mới cùng DB: rating bền, vẫn idempotent.
        reopened = DataBooster(db_path=self.db, supabase=False)
        self.assertFalse(reopened.process_finished_match(
            copy.deepcopy(FINISHED)))
        self.assertEqual(
            reopened.get_elo("Arsenal", "Chelsea", "eng.1"), elo)
        reopened.close()

    def test_get_elo_missing_team_none(self):
        self.assertIsNone(self.booster.get_elo("A", "B", "eng.1"))
        self.assertIsNone(self.booster.get_team_rating("eng.1", "A"))


class TestDerivedDynamicElo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = TeamRatingStore(
            os.path.join(self.tmp.name, "pred.db"), supabase=False)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_apply_elo_with_store_seeds_whole_table(self):
        ctx = make_ctx()
        table = apply_elo([ctx], rating_store=self.store)
        self.assertEqual(ctx.elo["source"], "elo-dong-team-ratings")
        self.assertGreater(ctx.elo["home"], ctx.elo["away"])
        self.assertEqual(table["Arsenal"]["source"],
                         "elo-dong-team-ratings")
        # Cả BXH được seed (đối thủ tương lai có base).
        self.assertEqual(len(self.store.list_ratings("eng.1")), 4)
        enrich_slate([make_ctx()], rating_store=self.store)

    def test_apply_elo_without_store_legacy_last10(self):
        rows = []
        for i in range(6):
            rows.append({"date": "2026-12-%02d" % (i + 1),
                         "homeAway": "home", "opponent": "Chelsea",
                         "gf": 2, "ga": 0})
        ctx = make_ctx(last_ten_home=rows, last_ten_away=[
            {"date": r["date"], "homeAway": "away",
             "opponent": "Arsenal", "gf": 0, "ga": 2} for r in rows])
        apply_elo([ctx])  # không store: hành vi cũ nguyên vẹn
        self.assertEqual(ctx.elo["source"], "elo-tu-tinh-last10")

    def test_prior_from_prev_season_last10_early_season(self):
        # Mùa mới played=2; lastTen chứa 8 trận mùa trước (trước
        # 01/07/2026) Arsenal thắng đậm + 2 trận mùa mới.
        early_full = [
            {"name": "Arsenal",
             "group": "2026-27 English Premier League", "played": 2,
             "points": 3, "goalsFor": 3, "goalsAgainst": 2},
            {"name": "Chelsea",
             "group": "2026-27 English Premier League", "played": 2,
             "points": 3, "goalsFor": 2, "goalsAgainst": 2},
        ]
        prev_home, prev_away = [], []
        for i in range(8):
            date = "2026-0%d-10T16:30Z" % (i % 5 + 1)
            prev_home.append({"date": date, "homeAway": "home",
                              "opponent": "Chelsea", "gf": 3, "ga": 0})
            prev_away.append({"date": date, "homeAway": "away",
                              "opponent": "Arsenal", "gf": 0, "ga": 3})
        ctx = make_ctx(full=early_full, kickoff="2026-08-29T16:30Z",
                       last_ten_home=prev_home,
                       last_ten_away=prev_away)
        apply_elo([ctx], rating_store=self.store)
        self.assertEqual(ctx.elo["source"], "elo-dong-team-ratings")
        self.assertAlmostEqual(ctx.elo["prior_weight_home"], 0.3)
        self.assertIn("prior-last10", ctx.elo["seed_source_home"])
        # Prior thắng đậm mùa trước kéo Arsenal lên trên Chelsea rõ.
        self.assertGreater(ctx.elo["home"], ctx.elo["away"] + 40)
        rating = self.store.get("eng.1", "Arsenal")
        self.assertEqual(rating["prior_season"], "2025-26")
        self.assertGreaterEqual(rating["prior_n"], 3)


class TestSupabaseMirrorRatings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fake = FakePostgrest()

    def tearDown(self):
        self.tmp.cleanup()

    def client(self):
        return SupabaseStore("https://example.supabase.co",
                             "service-key", transport=self.fake)

    def test_mirror_then_hydrate_after_sqlite_loss(self):
        db_a = os.path.join(self.tmp.name, "a.db")
        booster = DataBooster(db_path=db_a, supabase=self.client())
        booster.ratings.seed_league("eng.1", FULL_MID_SEASON,
                                    as_of="2027-01-03T17:30Z")
        self.assertTrue(booster.process_finished_match(
            copy.deepcopy(FINISHED)))
        elo = booster.get_elo("Arsenal", "Chelsea", "eng.1")
        self.assertIn(("eng 1", "arsenal"),
                      self.fake.tables["muse_team_ratings"])
        self.assertIn("id:m-elo-1",
                      self.fake.tables["muse_team_rating_applied"])
        booster.close()

        # Redeploy: SQLite mới, hydrate từ Supabase lấy lại rating +
        # sổ applied nên finished cũ không áp delta lần hai.
        db_b = os.path.join(self.tmp.name, "b.db")
        storage = PredictionStorage(db_path=db_b,
                                    supabase=self.client())
        self.assertGreaterEqual(
            storage.supabase_hydrated["team_ratings"], 4)
        self.assertEqual(
            storage.supabase_hydrated["team_rating_applied"], 1)
        reopened = DataBooster(db_path=db_b, supabase=self.client())
        self.assertEqual(
            reopened.get_elo("Arsenal", "Chelsea", "eng.1"), elo)
        self.assertFalse(reopened.process_finished_match(
            copy.deepcopy(FINISHED)))
        self.assertEqual(
            reopened.get_elo("Arsenal", "Chelsea", "eng.1"), elo)
        reopened.close()

    def test_reconcile_when_rating_mirror_missing(self):
        db_a = os.path.join(self.tmp.name, "a.db")
        booster = DataBooster(db_path=db_a, supabase=self.client())
        booster.process_finished_match(copy.deepcopy(FINISHED))
        elo = booster.get_elo("Arsenal", "Chelsea", "eng.1")
        booster.close()
        # Crash sau mirror applied, trước mirror ratings: xóa rating
        # phía Supabase, hydrate phải khôi phục elo_after từ applied
        # (seed lại 1500 rồi đối soát) thay vì mất cập nhật/đếm trùng.
        self.fake.tables["muse_team_ratings"].clear()
        db_b = os.path.join(self.tmp.name, "b.db")
        store = TeamRatingStore(db_b, supabase=self.client())
        # Chưa có rating local: applied một mình không bịa đội.
        self.assertIsNone(store.get("eng.1", "Arsenal"))
        store.ensure_team("eng.1", "Arsenal", standing={
            "played": 0, "points": 0,
            "group": "2026-27 English Premier League"},
            as_of="2026-08-01T00:00Z")
        # Rating seed cũ hơn applied (bản trước trận); ensure_team
        # vừa mirror bản mới lên fake nên xóa để mô phỏng đúng
        # crash sau mirror applied, trước mirror ratings.
        self.fake.tables["muse_team_ratings"].clear()
        import sqlite3
        conn = sqlite3.connect(db_b)
        conn.execute("UPDATE team_ratings SET updated_at="
                     "'2026-08-01T00:00:00+00:00'")
        conn.commit(); conn.close()
        store.hydrate_from_supabase()
        rating = store.get("eng.1", "Arsenal")
        self.assertEqual(rating["elo"], elo["home"])
        self.assertEqual(rating["matches"], 1)
        store.close()

    def test_migration_018_file(self):
        sql = MIGRATION_018.read_text(encoding="utf-8")
        self.assertIn("create table if not exists "
                      "public.muse_team_ratings", sql)
        self.assertIn("create table if not exists "
                      "public.muse_team_rating_applied", sql)
        self.assertIn("primary key (league_key, team_key)", sql)
        self.assertEqual(sql.count("enable row level security"), 2)
        self.assertNotIn("create policy", sql.lower())


if __name__ == "__main__":
    unittest.main()
