"""Test lớp bền Supabase + health LightGBM + hardening 422.

Fake transport mô phỏng PostgREST upsert/select trên dict trong RAM:
không chạm Supabase thật, không cần env. Kiểm đúng vòng đời Railway
ephemeral: ghi ở instance 1 -> SQLite mất -> instance 2 hydrate từ
Supabase lấy lại SWR picks/pick_history/finished/referee/H2H.
Chạy: PYTHONPATH=.deps python3 -m unittest tests.test_supabase_storage -v
"""
import copy
import json
import os
import sys
import tempfile
import unittest
import urllib.parse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".deps"))

from src.collectors.data_booster import DataBooster  # noqa: E402
from src.storage import PredictionStorage  # noqa: E402
from src.supabase_store import SupabaseStore  # noqa: E402

try:
    from fastapi.testclient import TestClient  # noqa: E402
    from src.api import create_app, lightgbm_status  # noqa: E402
    _HAS_FASTAPI = True
except ImportError:
    _HAS_FASTAPI = False

from tests.test_adapter import RAW_MATCH, RAW_ODDS  # noqa: E402


class FakePostgrest:
    """PostgREST giả: upsert merge theo khóa, select trả mọi dòng."""

    KEYS = {"muse_predictions": "match_id",
            "muse_finished_ledger": "match_key",
            "muse_team_ratings": ("league_key", "team_key"),
            "muse_team_rating_applied": "match_key"}

    def __init__(self, fail=False):
        self.tables = {name: {} for name in self.KEYS}
        self.fail = fail
        self.calls = []

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url))
        if self.fail:
            return 404, json.dumps({
                "code": "42P01",
                "message": 'relation "public.muse_predictions" '
                           'does not exist'}).encode()
        parsed = urllib.parse.urlparse(url)
        table = parsed.path.rsplit("/", 1)[-1]
        if method == "GET":
            return 200, json.dumps(
                list(self.tables[table].values())).encode()
        rows = json.loads(body.decode())
        key = self.KEYS[table]
        for row in rows:
            row_key = tuple(row[k] for k in key) \
                if isinstance(key, tuple) else row[key]
            existing = self.tables[table].get(row_key, {})
            existing.update(copy.deepcopy(row))
            self.tables[table][row_key] = existing
        return 201, b""


def make_store(fake):
    return SupabaseStore("https://example.supabase.co", "service-key",
                         transport=fake)


PAYLOAD = {
    "phase": "EARLY", "minute": 0, "score": "0-0",
    "updated_at": "2027-01-02T10:00:00+00:00",
    "top_picks": [{
        "rank": 1, "market_group": "CORNER", "period": "FT",
        "selection": "Tài Góc 9.5", "odds": 1.88, "model_prob": 0.5883,
        "edge": 0.106, "confidence_score": 65.0, "tier": "MEDIUM",
    }],
}

FINISHED = {
    "match_id": "m-fin-1", "web_match_id": "web-1",
    "home": "Norwich", "away": "Lincoln", "league": "Championship",
    "date": "2027-01-01", "home_score": 2, "away_score": 1,
    "referee": "Ref A", "home_yellow": 2, "away_yellow": 1,
    "home_red": 0, "away_red": 1, "home_fouls": 10, "away_fouls": 12,
    "home_corners": 7, "away_corners": 3, "status": "FINISHED",
}


class TestSupabaseStorage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fake = FakePostgrest()

    def tearDown(self):
        self.tmp.cleanup()

    def db(self, name):
        return os.path.join(self.tmp.name, name)

    def test_prediction_mirror_then_hydrate_after_sqlite_loss(self):
        store = PredictionStorage(db_path=self.db("a.db"),
                                  supabase=make_store(self.fake))
        store.save_state("m1", copy.deepcopy(PAYLOAD))
        self.assertIn("m1", self.fake.tables["muse_predictions"])
        pick_id = store.get_pick_history("m1")[0]["id"]
        store.settle_pick(pick_id, "WIN")

        # Redeploy: SQLite mới tinh, chỉ Supabase còn dữ kiện.
        reopened = PredictionStorage(db_path=self.db("b.db"),
                                     supabase=make_store(self.fake))
        state = reopened.get_latest_state("m1")
        self.assertEqual(state["top_picks"][0]["selection"],
                         "Tài Góc 9.5")
        history = reopened.get_pick_history("m1")
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["id"], pick_id)
        self.assertEqual(history[0]["result"], "WIN")
        stats = reopened.get_winrate_stats()
        self.assertEqual(stats["overall"]["graded_picks"], 1)
        self.assertEqual(stats["overall"]["win_rate"], 1.0)
        self.assertEqual(reopened.supabase_hydrated["predictions"], 1)

    def test_supabase_error_falls_back_to_sqlite_with_verbatim(self):
        fake = FakePostgrest(fail=True)
        client = make_store(fake)
        store = PredictionStorage(db_path=self.db("a.db"),
                                  supabase=client)
        store.save_state("m1", copy.deepcopy(PAYLOAD))
        self.assertIsNotNone(store.get_latest_state("m1"))
        self.assertEqual(store.supabase_status, "error")
        self.assertIn("42P01", store.supabase_error)
        self.assertIn("does not exist", store.supabase_error)

    def test_booster_mirror_then_hydrate_referee_h2h(self):
        booster = DataBooster(db_path=self.db("a.db"),
                              supabase=make_store(self.fake))
        self.assertTrue(booster.process_finished_match(
            copy.deepcopy(FINISHED)))
        row = self.fake.tables["muse_finished_ledger"]["id:m-fin-1"]
        self.assertEqual(row["referee"], "Ref A")
        self.assertTrue(row["booster_done"])

        reopened = DataBooster(db_path=self.db("b.db"),
                               supabase=make_store(self.fake))
        ref = reopened.get_referee_stats("Ref A")
        self.assertEqual(ref["n"], 1)
        h2h = reopened.get_h2h("Norwich", "Lincoln")
        self.assertEqual(h2h["n"], 1)
        self.assertEqual(h2h["home_wins"], 1)
        # Idempotent sau hydrate: ghi lại không nhân đôi.
        self.assertFalse(reopened.process_finished_match(
            copy.deepcopy(FINISHED)))
        self.assertEqual(reopened.get_h2h("Norwich", "Lincoln")["n"], 1)


@unittest.skipUnless(_HAS_FASTAPI, "fastapi/httpx chưa cài (.deps)")
class TestHealthAnd422(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "pred.db")
        self.fake = FakePostgrest()
        self.client = TestClient(create_app(
            db_path=self.db, supabase=make_store(self.fake)))

    def tearDown(self):
        self.tmp.cleanup()

    def test_health_reports_lightgbm_and_supabase(self):
        body = self.client.get("/health").json()
        self.assertTrue(body["ok"])
        self.assertIn("lightgbm", body)
        self.assertEqual(body["lightgbm"]["models_present"], 6)
        self.assertEqual(body["storage"]["backend"], "supabase+sqlite")
        self.assertIn(body["storage"]["supabase_status"],
                      ("configured", "connected"))

    def test_lightgbm_import_error_verbatim(self):
        def boom():
            raise OSError("libgomp.so.1: cannot open shared object file")
        status = lightgbm_status(loader=boom)
        self.assertFalse(status["installed"])
        self.assertEqual(
            status["import_error"],
            "OSError: libgomp.so.1: cannot open shared object file")

    def test_validation_422_structured(self):
        res = self.client.post("/api/predictions/evaluate",
                               json={"match_id": "x"})
        self.assertEqual(res.status_code, 422)
        self.assertEqual(res.json()["error"], "validation_error")
        res = self.client.post("/api/predictions/evaluate", json={
            "match_id": "   ", "match_data": {}})
        self.assertEqual(res.status_code, 422)
        res = self.client.post("/api/matches", json=["not", "dict"])
        self.assertEqual(res.status_code, 422)
        res = self.client.post(
            "/api/predictions/evaluate",
            content="{not json",
            headers={"Content-Type": "application/json"})
        self.assertEqual(res.status_code, 422)

    def test_evaluate_wrong_shape_not_500(self):
        match = copy.deepcopy(RAW_MATCH)
        match["stats"] = "sai-shape"
        res = self.client.post("/api/predictions/evaluate", json={
            "match_id": "bad-shape", "match_data": match,
            "odds_data": copy.deepcopy(RAW_ODDS)})
        self.assertIn(res.status_code, (200, 422), res.text)
        self.assertNotEqual(res.status_code, 500)

    def test_finished_mirrors_ledger_and_booster_same_row(self):
        res = self.client.post("/api/predictions/finished",
                               json=copy.deepcopy(FINISHED))
        self.assertEqual(res.status_code, 200, res.text)
        row = self.fake.tables["muse_finished_ledger"]["id:m-fin-1"]
        self.assertEqual(row["web_match_id"], "web-1")
        self.assertEqual(row["home"], "Norwich")
        self.assertEqual(row["referee"], "Ref A")
        self.assertTrue(row["booster_done"])
        self.assertEqual(row["payload"]["match_id"], "m-fin-1")

        # Instance mới + SQLite mới: finished vẫn already_recorded.
        client2 = TestClient(create_app(
            db_path=os.path.join(self.tmp.name, "fresh.db"),
            supabase=make_store(self.fake)))
        res2 = client2.post("/api/predictions/finished",
                            json=copy.deepcopy(FINISHED))
        self.assertEqual(res2.status_code, 200, res2.text)
        self.assertEqual(res2.json()["status"], "already_recorded")
        self.assertFalse(res2.json()["booster_called"])


if __name__ == "__main__":
    unittest.main()
