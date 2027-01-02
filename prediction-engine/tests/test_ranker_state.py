"""Test lane C: ranker + state manager + service + worker.

Chạy: python3 -m unittest discover -s tests -v   (từ gốc muse-prediction-engine)
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core.ranker import (  # noqa: E402
    append_shadow_log, confidence_label, pair_conflict, rank_candidates,
    rank_slate, score_candidate, slate_report)
from src.core.state_manager import StateManager  # noqa: E402
from src.service import PredictionService  # noqa: E402
from src import worker  # noqa: E402

KICKOFF = 1_800_000_000  # epoch cố định cho test


def cand(match_id="m1", market="OU", period="FT", side="over", line=2.5,
         odd=1.95, p_win=0.58, p_push=0.0, engine=None, **kw):
    c = {"match_id": match_id, "market": market, "period": period,
         "side": side, "line": line, "odd": odd, "bookmaker": "SBOBET",
         "p_win": p_win, "p_push": p_push, "p_lose": 1 - p_win - p_push,
         "mu_model": 2.8, "mu_market": 2.7, "edge": p_win * odd - 1,
         "stale_sec": 60, "consensus": 0.8, "alt_distance": 0,
         "uncertainty": 0.15, "script_tag": "open_game"}
    if engine:
        c["engine"] = engine
    c.update(kw)
    return c


class TestConfidenceLabel(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(confidence_label(75), "TÍN CAO")
        self.assertEqual(confidence_label(74.9), "CÂN NHẮC")
        self.assertEqual(confidence_label(60), "CÂN NHẮC")
        self.assertEqual(confidence_label(59.9), "THAM KHẢO")
        self.assertEqual(confidence_label(100), "TÍN CAO")
        self.assertEqual(confidence_label(0), "THAM KHẢO")

    def test_score_calibration_not_inflated(self):
        # Code BetCandidate 22:48: EARLY chưa XI bị trừ 8, không thổi.
        s = score_candidate(cand(p_win=0.58))
        self.assertLess(s["score"], 65)
        strong = score_candidate(
            cand(p_win=0.71, p_cal=0.71, p_implied=0.51, odd=1.88,
                 odds_stable=True, lineup_confirmed=True, lineup_shock=0.01,
                 context_matched=True),
            {"phase": "IN_PLAY"})
        self.assertEqual(strong["score"], 87.9)  # thang lane D
        self.assertEqual(strong["confidence_label"], "TÍN CAO")

    def test_low_odd_candidates_still_pick_by_real_score(self):
        # Odd>=1.8 chỉ là điểm cộng ưu tiên: toàn cửa 1.60-1.65 vẫn
        # phải ra pick tốt nhất, nhãn theo điểm thật, không rỗng bảng.
        res = rank_candidates([cand(odd=1.60, p_win=0.66),
                               cand(market="BTTS", side="yes", line=None,
                                    odd=1.65, p_win=0.64)],
                              {"match_id": "m1", "phase": "EARLY"})
        self.assertIsNotNone(res["pick"])
        self.assertLess(res["pick"]["odd"], 1.8)
        self.assertFalse(res["fail_closed"])
        self.assertEqual(res["candidate_universe"]["eligible_count"], 2)
        self.assertEqual(
            res["candidate_universe"]["preferred_odd_count"], 0)
        self.assertFalse(
            res["candidate_universe"]["min_odd_filter_enabled"])
        self.assertIn(res["confidence_label"],
                      ("THAM KHẢO", "CÂN NHẮC", "TÍN CAO"))

    def test_min_odd_filter_only_when_user_enables_it(self):
        cands = [cand(odd=1.70, p_win=0.66),
                 cand(market="Corner", side="over", line=9.5,
                      odd=1.75, p_win=0.64, engine="corners")]
        default = rank_candidates(
            cands, {"match_id": "m1", "phase": "EARLY"})
        self.assertIsNotNone(default["pick"])
        filtered = rank_candidates(
            cands, {"match_id": "m1", "phase": "EARLY"},
            config={"min_odd_filter_enabled": True, "min_odd": 1.8})
        self.assertIsNone(filtered["pick"])
        self.assertTrue(filtered["fail_closed"])
        self.assertIn("filter min_odd do người dùng bật riêng",
                      filtered["error"])


class TestCalibration(unittest.TestCase):
    def test_p_cal_used_not_p_raw(self):
        raw_strong = cand(p_win=0.70, p_raw=0.70, alpha=0.6, odd=1.90)
        s = score_candidate(raw_strong)
        self.assertLess(s["p_cal"], 0.70)          # alpha<1 kéo về 0.5
        self.assertAlmostEqual(s["p_win"], s["p_cal"], places=3)
        plain = score_candidate(cand(p_win=0.70, odd=1.90))
        self.assertLess(s["score"], plain["score"])  # chấm bằng p_cal

    def test_explicit_p_cal_and_trace_chain(self):
        c = cand(p_win=0.70, p_raw=0.70, alpha=0.8, p_cal=0.62, odd=1.90)
        res = rank_candidates([c, cand(market="Corner", side="over", line=9.5,
                                       p_win=0.55, engine="corners")],
                              {"match_id": "m1", "phase": "EARLY",
                               "script_tag": "open_game"})
        self.assertEqual(res["pick"]["p_cal"], 0.62)
        chain = res["trace"]["kich_ban_so"]
        for token in ("p_raw 0.700", "alpha 0.800", "p_cal 0.620",
                      "score", res["confidence_label"]):
            self.assertIn(token, chain)

    def test_shadow_log_entries_and_file(self):
        res = rank_candidates(
            [cand(engine="goals"),
             cand(market="Corner", side="over", line=9.5, engine="corners"),
             cand(market="Card", side="over", line=3.5, engine="cards")],
            {"match_id": "m1", "phase": "EARLY"})
        self.assertEqual(len(res["shadow_log"]), 3)
        self.assertEqual(sum(e["is_pick"] for e in res["shadow_log"]), 1)
        for e in res["shadow_log"]:
            for key in ("p_raw", "alpha", "p_cal", "score",
                        "confidence_label", "engine", "outcome"):
                self.assertIn(key, e)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "shadow.jsonl")
            append_shadow_log(path, res["shadow_log"])
            with open(path, encoding="utf-8") as fh:
                lines = [json.loads(x) for x in fh]
            self.assertEqual(len(lines), 3)


class TestRankerCore(unittest.TestCase):
    def test_not_max_edge_when_w_clearly_lower(self):
        # Kèo edge khủng (winner's curse) W thấp + bất định cao phải thua
        # kèo W cao edge vừa.
        trap = cand(market="1X2", side="away", line=None, odd=3.20,
                    p_win=0.42, edge=0.34, uncertainty=0.40, consensus=0.4,
                    mu_model=1.9, mu_market=1.2, alt_distance=1)
        solid = cand(p_win=0.62, odd=1.90, edge=0.03, uncertainty=0.10)
        res = rank_candidates([trap, solid], {"match_id": "m1", "phase": "EARLY"})
        self.assertEqual(res["pick"]["family"], "OU")
        self.assertGreater(res["pick"]["W"], 0.60)
        # Edge chỉ là thưởng phụ có cap.
        self.assertLessEqual(score_candidate(trap)["edge_bonus"], 0.015)

    def test_exactly_one_main_pick_and_trace_five_parts(self):
        res = rank_candidates(
            [cand(odd=1.70, p_win=0.66),  # cửa ngon odd thấp vẫn vào pool
             cand(market="Corner", side="over", line=9.5, odd=1.92,
                  p_win=0.60, engine="corners"),
             cand(market="Card", side="over", line=3.5, odd=2.05,
                  p_win=0.57, engine="cards")],
            {"match_id": "m1", "phase": "EARLY", "script_tag": "open_game",
             "script": "Hai đội đôi công", "missing_fields": ["gió sân"]})
        # Bonus odd>=1.8 không ép chọn kèo xác suất thấp hơn rõ.
        self.assertEqual(res["pick"]["odd"], 1.70)
        self.assertEqual(res["pick"]["preferred_odd_s_market_bonus"], 0.0)
        self.assertGreaterEqual(res["runner_up"]["odd"], 1.8)
        self.assertEqual(
            res["runner_up"]["preferred_odd_s_market_bonus"], 3.0)
        self.assertEqual(
            res["runner_up"]["preferred_odd_utility_bonus"], 0.003)
        self.assertEqual(set(res["trace"]), {
            "kich_ban_so", "ung_ho", "phan_bien", "vi_sao_thang_runner_up",
            "thang_hoa_thua_va_thieu"})
        self.assertIn("không phải xác suất thắng", res["trace"]["ung_ho"])
        self.assertIn("gió sân", res["trace"]["thang_hoa_thua_va_thieu"])
        self.assertIsNotNone(res["runner_up"])

    def test_conflict_filter_script_and_pairs(self):
        # Kèo ngược kịch bản ép sân bị lọc khỏi ranking.
        res = rank_candidates(
            [cand(script_tag="tight_game", p_win=0.65),
             cand(market="Corner", side="over", line=9.5, p_win=0.59,
                  engine="corners", script_tag="home_press")],
            {"match_id": "m1", "phase": "EARLY", "script_tag": "home_press"})
        self.assertEqual(res["pick"]["family"], "Corner")
        self.assertEqual(len(res["filtered"]), 1)
        # Cặp mâu thuẫn logic kinh điển.
        self.assertIsNotNone(pair_conflict(
            cand(market="BTTS", side="no", line=None),
            cand(market="OU", side="over", line=3.5)))
        self.assertIsNotNone(pair_conflict(
            cand(market="OU", side="over", line=2.5),
            cand(market="Corner", period="H1", side="under", line=4.5),
            {"script_tag": "home_press"}))
        self.assertIsNotNone(pair_conflict(
            cand(market="HDC", side="home", line=-1.5),
            cand(market="Corner", side="away", line=2.5),
            {"script_tag": "home_press"}))
        self.assertIsNone(pair_conflict(
            cand(market="OU", side="over", line=2.5),
            cand(market="Corner", side="over", line=9.5),
            {"script_tag": "home_press"}))


class TestDiversity(unittest.TestCase):
    def test_top_n_not_one_market(self):
        # 30 kèo góc utility cao nhất + kèo họ khác thấp hơn chút:
        # top-10 không được dồn toàn Corner.
        cands = [cand(market="Corner", side="over", line=8.5 + i * 0.5,
                      p_win=0.62 - i * 0.001, engine="corners")
                 for i in range(30)]
        cands += [cand(market=m, side=s, line=l, p_win=0.605, engine=e)
                  for m, s, l, e in [("OU", "over", 2.5, "goals"),
                                      ("BTTS", "yes", None, "goals"),
                                      ("Card", "over", 3.5, "cards"),
                                      ("HDC", "home", -0.5, "goals"),
                                      ("1X2", "home", None, "goals")]]
        res = rank_candidates(cands, {"match_id": "m1", "phase": "EARLY"},
                              top_n=10)
        families = [r["family"] for r in res["ranking"]]
        self.assertLess(families.count("Corner"), 10)
        self.assertGreaterEqual(len(set(families)), 3)

    def test_slate_engine_diversity_when_gap_small(self):
        # Mỗi trận goals nhỉnh corners/cards rất ít: slate không để goals
        # nuốt hết, phải có pick từ cả 3 engine.
        matches = []
        for i in range(9):
            matches.append({
                "context": {"match_id": "m%d" % i, "phase": "EARLY"},
                "candidates": [
                    cand(match_id="m%d" % i, p_win=0.600, engine="goals"),
                    cand(match_id="m%d" % i, market="Corner", side="over",
                         line=9.5, p_win=0.596, engine="corners"),
                    cand(match_id="m%d" % i, market="Card", side="over",
                         line=3.5, p_win=0.594, engine="cards"),
                ]})
        out = rank_slate(matches)
        dist = out["slate"]["engine_distribution"]
        self.assertEqual(sum(dist.values()), 9)
        for engine in ("goals", "corners", "cards"):
            self.assertGreater(dist[engine], 0, dist)

    def test_concentration_warning_over_40pct(self):
        picks = [score_candidate(cand(market="Corner", side="over", line=9.5,
                                      engine="corners")) for _ in range(6)]
        picks += [score_candidate(cand(engine="goals")) for _ in range(4)]
        report = slate_report(picks)
        self.assertTrue(report["needs_rerun"])
        self.assertTrue(any("Corner" in w
                            for w in report["concentration_warnings"]))
        self.assertIn("Corner 6/10", report["exposure_note"])

    def test_slate_concentration_flag_when_gap_huge(self):
        # Utility chênh lớn rõ: không quota cứng mù, giữ kèo tốt nhất
        # nhưng concentration check phải cảnh báo + needs_rerun.
        matches = [{"context": {"match_id": "m%d" % i, "phase": "EARLY"},
                    "candidates": [
                        cand(match_id="m%d" % i, market="Corner", side="over",
                             line=9.5, p_win=0.66, engine="corners"),
                        cand(match_id="m%d" % i, p_win=0.52, engine="goals"),
                    ]} for i in range(6)]
        out = rank_slate(matches)
        self.assertTrue(out["needs_rerun"])
        self.assertTrue(out["concentration_warnings"])


class TestEngineCandidateCompat(unittest.TestCase):
    def test_engine_style_selection_and_market_names(self):
        # Candidate nguyên dạng 3 engine: selection, CORNER_1X2, p_raw_win.
        res = rank_candidates([
            {"engine": "corners", "script_tag": "home_pressure+high_total",
             "market": "CORNER_OU", "period": "FT", "selection": "over",
             "line": 9.5, "odd": 1.95, "p_win": 0.60, "p_push": 0.0,
             "p_lose": 0.40, "p_raw_win": 0.63, "alpha": 0.9,
             "mu_home": 6.0, "mu_away": 4.5, "mu_market": 10.0,
             "consensus": 0.8, "uncertainty": 0.15, "stale_sec": 30},
            {"engine": "cards", "script_tag": "strict_ref+high_fouls",
             "market": "CARD_1X2", "period": "FT", "selection": "home",
             "line": None, "odd": 2.10, "p_win": 0.55, "p_push": 0.0,
             "p_lose": 0.45, "consensus": 0.7, "uncertainty": 0.2,
             "stale_sec": 30},
        ], {"match_id": "m1", "phase": "EARLY"})
        fams = {r["family"] for r in res["ranking"]}
        self.assertEqual(fams, {"Corner", "Card"})
        self.assertEqual(res["pick"]["engine"], "corners")


class TestStateManager(unittest.TestCase):
    def setUp(self):
        self.mgr = StateManager()
        self.mgr.register_match("m1", KICKOFF, now=KICKOFF - 7 * 3600,
                                home="A", away="B")

    def test_new_match_already_kicked_off_excluded(self):
        state = self.mgr.register_match("late", KICKOFF, now=KICKOFF + 600)
        self.assertFalse(state.in_ledger)
        self.assertIn("bỏ khỏi sổ", state.excluded_reason)
        # Trận đã vào sổ thì không bị loại dù sau kickoff.
        again = self.mgr.register_match("m1", KICKOFF, now=KICKOFF + 600)
        self.assertTrue(again.in_ledger)

    def test_phase_guards_and_full_journey(self):
        # Chưa XI: không vào LINEUP_CONFIRMED.
        res = self.mgr.transition("m1", "LINEUP_CONFIRMED",
                                  now=KICKOFF - 40 * 60)
        self.assertFalse(res["ok"])
        # Chưa kickoff: không IN_PLAY; chưa HT: không HALF_TIME.
        self.assertFalse(self.mgr.transition(
            "m1", "IN_PLAY", now=KICKOFF - 60)["ok"])
        # Hành trình đủ 4 pha.
        self.mgr.advance("m1", now=KICKOFF - 6 * 3600)
        self.assertEqual(self.mgr.get("m1").phase, "EARLY")
        self.assertTrue(self.mgr.is_active(self.mgr.get("m1"),
                                           KICKOFF - 6 * 3600))
        self.mgr.advance("m1", now=KICKOFF - 40 * 60, lineup_confirmed=True)
        self.assertEqual(self.mgr.get("m1").phase, "LINEUP_CONFIRMED")
        self.mgr.advance("m1", now=KICKOFF + 60, lineup_confirmed=True)
        self.assertEqual(self.mgr.get("m1").phase, "IN_PLAY")
        self.assertFalse(self.mgr.transition(
            "m1", "HALF_TIME", now=KICKOFF + 20 * 60)["ok"])
        self.mgr.advance("m1", now=KICKOFF + 50 * 60, half_time=True)
        self.assertEqual(self.mgr.get("m1").phase, "HALF_TIME")
        # Không lùi pha.
        self.assertFalse(self.mgr.transition(
            "m1", "IN_PLAY", now=KICKOFF + 55 * 60)["ok"])

    def _pick(self, **kw):
        base = score_candidate(cand(**kw))
        base["label"] = base["confidence_label"]
        base["description"] = "OU over 2.5 FT @1.95"
        return base

    def test_swr_keeps_pick_when_odds_locked(self):
        self.mgr.update_pick("m1", "EARLY", self._pick(), now=KICKOFF - 6 * 3600)
        new_pick = self._pick(market="Card", side="over", line=3.5,
                              engine="cards")
        res = self.mgr.update_pick("m1", "LINEUP_CONFIRMED", new_pick,
                                   now=KICKOFF - 40 * 60, odds_locked=True,
                                   stale_sec=1800)
        self.assertTrue(res["kept_stale"])
        self.assertTrue(res["revalidate_pending"])
        self.assertEqual(res["pick"]["family"], "OU")  # giữ kèo cũ
        self.assertIn("revalidate", res["pick"]["stale_label"])
        display = self.mgr.get_display("m1", now=KICKOFF - 40 * 60)
        self.assertIsNotNone(display["current"]["pick"])  # không trống kèo

    def test_display_previous_and_current_labels(self):
        self.mgr.update_pick("m1", "IN_PLAY", self._pick(), now=KICKOFF + 60)
        self.mgr.advance("m1", now=KICKOFF + 50 * 60, half_time=True)
        display = self.mgr.get_display("m1", now=KICKOFF + 50 * 60)
        self.assertIn("Kèo hiệp 1: giữ nguyên", display["previous"]["text"])
        self.assertIn("Kèo hiệp 2 nên vào", display["current"]["text"])
        # Chưa có kèo hiệp 2: SWR giữ kèo hiệp 1, không trống.
        self.assertIsNotNone(display["current"]["pick"])
        self.assertTrue(display["current_is_swr_kept"])
        # Nhãn + score + tỷ lệ ăn đi kèm.
        self.assertIn(display["current"]["pick"]["confidence_label"],
                      ("TÍN CAO", "CÂN NHẮC", "THAM KHẢO"))
        self.assertIn("không phải xác suất thắng", display["score_note"])


class TestApiWorker(unittest.TestCase):
    def test_api_frame_rank_and_slate(self):
        svc = PredictionService()
        status, payload = svc.register({
            "match_id": "m1", "kickoff": KICKOFF, "now": KICKOFF - 7 * 3600,
            "home": "A", "away": "B"})
        self.assertEqual(status, 200)
        self.assertTrue(payload["in_ledger"])
        status, payload = svc.rank_match("m1", {
                "now": KICKOFF - 6 * 3600, "phase": "EARLY",
                "context": {"script_tag": "open_game"},
                "candidates": [cand(engine="goals"),
                               cand(market="Corner", side="over", line=9.5,
                                    engine="corners")]})
        self.assertEqual(status, 200)
        self.assertEqual(payload["title"], "DỰ ĐOÁN CỦA MUSE")
        self.assertIn(payload["confidence_label"],
                      ("TÍN CAO", "CÂN NHẮC", "THAM KHẢO"))
        self.assertTrue(payload["shadow_log"])
        frame = svc.frame(now=KICKOFF - 6 * 3600)
        self.assertEqual(frame["matches"][0]["current"]["pick"]["match_id"], "m1")

    def test_worker_once_snapshot(self):
        snapshot = {"matches": [
            {"match_id": "m1", "home": "A", "away": "B", "kickoff": KICKOFF,
             "context": {"script_tag": "open_game"},
             "candidates": [cand(engine="goals"),
                            cand(market="Card", side="over", line=3.5,
                                 engine="cards")]},
            {"match_id": "late", "kickoff": KICKOFF - 7 * 3600,
             "candidates": [cand(match_id="late")]},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            shadow = os.path.join(tmp, "shadow.jsonl")
            payload = worker.run_snapshot_once(snapshot, now=KICKOFF - 6 * 3600,
                                      shadow_log_path=shadow)
            self.assertTrue(os.path.exists(shadow))
        by_id = {r["match_id"]: r for r in payload["results"]}
        self.assertIsNotNone(by_id["m1"]["pick"])
        self.assertEqual(by_id["m1"]["phase"], "EARLY")
        # Trận "late" đã đá trước capture đầu -> ngoài sổ.
        self.assertFalse(by_id["late"]["in_ledger"])


if __name__ == "__main__":
    unittest.main()
