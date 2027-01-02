"""Test POST /api/predictions/finished (ghi sổ finished + booster + chấm).

DataBooster thật do lane song song làm (src/collectors/data_booster);
ở đây tiêm module giả qua sys.modules, và mô phỏng chưa có module
bằng sys.modules[...] = None. Chạy từ gốc muse-prediction-engine:
PYTHONPATH=.deps python3 -m unittest tests.test_finished_api -v
"""
import os
import sys
import tempfile
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".deps"))

os.environ["MUSE_PREDICTIONS_DB"] = os.path.join(
    tempfile.mkdtemp(prefix="muse-finished-module-"), "module.db")
try:
    from fastapi.testclient import TestClient  # noqa: E402
    from src.api import create_app  # noqa: E402
    _HAS_FASTAPI = True
except ImportError:
    _HAS_FASTAPI = False
finally:
    os.environ.pop("MUSE_PREDICTIONS_DB", None)

BOOSTER_MODULE = "src.collectors.data_booster"


def pick(rank, odds=2.0, selection="Tài 2.5"):
    return {"rank": rank, "market_group": "OU", "period": "FT",
            "selection": selection, "odds": odds, "model_prob": 0.55,
            "edge": 0.05, "confidence_score": 80.0, "tier": "HIGH"}


class FakeBooster:
    calls = []
    result = {"processed": True}
    error = None

    def __init__(self, db_path=None):
        self.db_path = db_path

    def process_finished_match(self, match):
        type(self).calls.append((self.db_path, dict(match)))
        if type(self).error is not None:
            raise type(self).error
        return type(self).result


@unittest.skipUnless(_HAS_FASTAPI, "fastapi/httpx chưa cài (.deps)")
class TestFinishedApi(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "pred.db")
        self.app = create_app(db_path=self.db)
        self.client = TestClient(self.app)
        self.storage = self.app.state.storage
        FakeBooster.calls = []
        FakeBooster.result = {"processed": True}
        FakeBooster.error = None
        self._saved_module = sys.modules.get(BOOSTER_MODULE, "ABSENT")
        self._install_booster()

    def tearDown(self):
        if self._saved_module == "ABSENT":
            sys.modules.pop(BOOSTER_MODULE, None)
        else:
            sys.modules[BOOSTER_MODULE] = self._saved_module
        self.tmp.cleanup()

    def _install_booster(self):
        module = types.ModuleType(BOOSTER_MODULE)
        module.DataBooster = FakeBooster
        sys.modules[BOOSTER_MODULE] = module

    def _seed_picks(self, match_id="m1"):
        self.storage.save_state(match_id, {
            "match_id": match_id, "phase": "LINEUP_CONFIRMED",
            "minute": 0, "score": "0-0",
            "updated_at": "2027-01-02T10:00:00+00:00",
            "top_picks": [pick(1), pick(2, selection="Xỉu 2.5")]})
        return [row["id"] for row in
                reversed(self.storage.get_pick_history(match_id))]

    def test_record_once_settle_supplied_and_duplicate(self):
        ids = self._seed_picks()
        body = {"match_id": "m1", "web_match_id": "web-9",
                "home_team": "Arsenal", "away_team": "Chelsea",
                "score": "2-1", "ht_score": "1-0",
                "settlements": [{"pick_id": ids[0], "result": "WIN"},
                                {"pick_id": ids[1], "result": "LOSE"}]}
        res = self.client.post("/api/predictions/finished", json=body)
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual((data["status"], data["recorded"],
                          data["duplicate"]),
                         ("recorded", True, False))
        self.assertEqual(data["booster_status"], "processed")
        self.assertEqual(data["settled_count"], 2)
        self.assertEqual(data["pending_picks"], 0)
        # Booster nhận đúng DB của app + alias/score đã chuẩn hóa.
        self.assertEqual(len(FakeBooster.calls), 1)
        db_path, match = FakeBooster.calls[0]
        self.assertEqual(db_path, self.db)
        self.assertEqual((match["match_id"], match["web_match_id"],
                          match["home"], match["away"],
                          match["home_score"], match["away_score"],
                          match["ht_home_score"], match["status"]),
                         ("m1", "web-9", "Arsenal", "Chelsea",
                          2, 1, 1, "FINISHED"))
        history = {row["id"]: row for row in
                   self.storage.get_pick_history("m1")}
        self.assertEqual(history[ids[0]]["result"], "WIN")
        self.assertAlmostEqual(history[ids[0]]["profit_units"], 1.0)
        self.assertEqual(history[ids[1]]["result"], "LOSE")

        again = self.client.post("/api/predictions/finished", json=body)
        self.assertEqual(again.status_code, 200, again.text)
        dup = again.json()
        self.assertEqual((dup["status"], dup["recorded"],
                          dup["duplicate"], dup["booster_called"]),
                         ("already_recorded", False, True, False))
        self.assertEqual(len(FakeBooster.calls), 1)

    def test_web_match_id_only_nested_no_settlements_pending(self):
        self._seed_picks("web-7")
        res = self.client.post("/api/predictions/finished", json={
            "web_match_id": "web-7",
            "match": {"home": "A", "away": "B", "home_score": 0,
                      "away_score": 0, "corners_home": 5,
                      "corners_away": 3}})
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual((data["match_id"], data["web_match_id"]),
                         ("web-7", "web-7"))
        self.assertEqual(data["settled_count"], 0)
        self.assertEqual(data["pending_picks"], 2)
        self.assertEqual(
            data["auto_settlement"],
            "not_attempted_no_settlements_supplied")
        _, match = FakeBooster.calls[0]
        self.assertEqual((match["score"], match["corners_home"]),
                         ("0-0", 5))

    def test_missing_booster_records_then_retry_completes(self):
        ids = self._seed_picks()
        sys.modules[BOOSTER_MODULE] = None  # chưa có module
        body = {"match_id": "m1", "home": "A", "away": "B",
                "home_score": 1, "away_score": 0,
                "settlements": [{"pick_id": ids[0], "result": "WIN"}]}
        res = self.client.post("/api/predictions/finished", json=body)
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual((data["status"], data["booster_status"],
                          data["retryable"], data["settled_count"],
                          data["pending_picks"]),
                         ("recorded", "unavailable", True, 1, 1))

        self._install_booster()  # lane booster xong, POST lại
        retry = self.client.post("/api/predictions/finished", json=body)
        self.assertEqual(retry.status_code, 200, retry.text)
        data = retry.json()
        self.assertEqual((data["status"], data["booster_status"],
                          data["booster_called"], data["retryable"]),
                         ("already_recorded", "processed", True, False))
        self.assertEqual(len(FakeBooster.calls), 1)

    def test_invalid_settlements_no_side_effects(self):
        ids = self._seed_picks()
        self._seed_picks("m2")
        base = {"match_id": "m1", "home": "A", "away": "B",
                "home_score": 1, "away_score": 0}
        unknown = self.client.post(
            "/api/predictions/finished",
            json={**base, "settlements": [
                {"pick_id": 999999, "result": "WIN"}]})
        self.assertEqual(unknown.status_code, 404)
        bad_result = self.client.post(
            "/api/predictions/finished",
            json={**base, "settlements": [
                {"pick_id": ids[0], "result": "MAYBE"}]})
        self.assertEqual(bad_result.status_code, 422)
        other_match_pick = self.storage.get_pick_history("m2")[0]["id"]
        wrong_match = self.client.post(
            "/api/predictions/finished",
            json={**base, "settlements": [
                {"pick_id": other_match_pick, "result": "WIN"}]})
        self.assertEqual(wrong_match.status_code, 422)
        no_id = self.client.post("/api/predictions/finished",
                                 json={"home": "A", "away": "B"})
        self.assertEqual(no_id.status_code, 422)
        # Chưa ghi sổ, chưa gọi booster, chưa chấm dòng nào.
        self.assertEqual(FakeBooster.calls, [])
        self.assertTrue(all(
            row["result"] is None
            for row in self.storage.get_pick_history("m1")))
        ok = self.client.post("/api/predictions/finished", json=base)
        self.assertEqual(ok.json()["status"], "recorded")

    def test_booster_error_502_then_retry(self):
        ids = self._seed_picks()
        FakeBooster.error = RuntimeError("booster boom")
        body = {"match_id": "m1", "home": "A", "away": "B",
                "home_score": 3, "away_score": 3,
                "settlements": [{"pick_id": ids[0], "result": "PUSH"}]}
        res = self.client.post("/api/predictions/finished", json=body)
        self.assertEqual(res.status_code, 502, res.text)
        data = res.json()
        self.assertEqual((data["ok"], data["retryable"],
                          data["status"], data["booster_status"],
                          data["settled_count"]),
                         (False, True, "recorded", "error", 1))

        FakeBooster.error = None
        retry = self.client.post("/api/predictions/finished", json=body)
        self.assertEqual(retry.status_code, 200, retry.text)
        self.assertEqual((retry.json()["status"],
                          retry.json()["booster_status"]),
                         ("already_recorded", "processed"))
        self.assertEqual(len(FakeBooster.calls), 2)

    def test_real_booster_if_present(self):
        sys.modules.pop(BOOSTER_MODULE, None)
        try:
            import importlib
            module = importlib.import_module(BOOSTER_MODULE)
        except ImportError:
            self.skipTest("data_booster chưa có")
        if not hasattr(module, "DataBooster"):
            self.skipTest("data_booster chưa có DataBooster")
        body = {"match_id": "real-1", "web_match_id": "web-real-1",
                "home": "Arsenal", "away": "Chelsea",
                "league": "Premier League", "score": "2-1",
                "referee": "Ref A", "home_corners": 6,
                "away_corners": 4, "home_yellow": 1, "away_yellow": 2}
        res = self.client.post("/api/predictions/finished", json=body)
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(res.json()["booster_status"], "processed")
        again = self.client.post("/api/predictions/finished", json=body)
        self.assertEqual(again.json()["status"], "already_recorded")
        self.assertFalse(again.json()["booster_called"])
        booster = module.DataBooster(db_path=self.db)
        self.assertFalse(booster.process_finished_match(body))

    def test_booster_bool_false_is_already_processed(self):
        FakeBooster.result = False
        body = {"match_id": "m9", "home": "A", "away": "B",
                "home_score": 0, "away_score": 2}
        res = self.client.post("/api/predictions/finished", json=body)
        self.assertEqual(res.json()["booster_status"],
                         "already_processed")
        again = self.client.post("/api/predictions/finished", json=body)
        self.assertFalse(again.json()["booster_called"])
        self.assertEqual(len(FakeBooster.calls), 1)


if __name__ == "__main__":
    unittest.main()
