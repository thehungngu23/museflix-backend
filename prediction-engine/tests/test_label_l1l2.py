"""Lane nhãn L1/L2: EARLY/LINEUP chỉ Kèo nên vào/Cân nhắc khi đủ
XI/xG/góc + non-fallback + qua cổng; fallback luôn Tham khảo nhẹ.
HT giữ chuẩn cũ.
"""
import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core.confidence_scorer import (  # noqa: E402
    BetCandidate, calculate_confidence_score)
from src.core.ranker import rank_candidates, score_candidate  # noqa: E402
from src.pipeline import MusePredictionPipeline  # noqa: E402
from tests.test_pipeline import BASE_CTX, ODDS  # noqa: E402

DU = {"official_lineup": True, "lineup_confirmed": True,
      "has_xg_10": True, "has_corners": True}


def cand(**kw):
    c = {"match_id": "m", "market": "OU", "period": "FT",
         "selection": "over", "side": "over", "line": 2.5,
         "odd": 1.90, "bookmaker": "SBOBET", "engine": "goals",
         "p_win": 0.72, "p_push": 0.0, "p_lose": 0.28,
         "p_cal": 0.72, "p_implied": 0.52, "opening_odd": 2.0,
         "mu_model": 2.8, "mu_market": 2.7, "uncertainty": 0.15,
         "consensus": 0.8, "alt_distance": 0, "stale_sec": 60,
         "lineup_shock": 0.01, "context_matched": True}
    c.update(kw)
    return c


def bet(**kw):
    base = dict(market_group="HDC", period="FT", selection="Home -0.5",
                odds=1.95, opposite_odds=[1.95], opening_odds=2.05,
                p_calibrated=0.72, p_secondary_model=0.70,
                phase="LINEUP_CONFIRMED", has_lineup=True,
                official_lineup=True, has_xg=True, has_corners=True,
                lineup_shock=0.0, context_matched=True)
    base.update(kw)
    return BetCandidate(**base)


class TestConfidenceLabelGate(unittest.TestCase):
    def test_du_du_kien_duoc_nhan_manh(self):
        out = calculate_confidence_score(bet())
        self.assertIn(out["tier"], ("HIGH", "MEDIUM"))
        self.assertIn(out["display_label"], ("Kèo nên vào", "Cân nhắc"))
        self.assertTrue(out["label_gate_ok"])
        self.assertGreater(out["confidence_score"], 59.0)

    def test_thieu_tung_dieu_kien_deu_tham_khao_nhe(self):
        for kw in ({"has_lineup": False, "official_lineup": False},
                   {"has_xg": False},
                   {"has_corners": False},
                   {"is_fallback": True}):
            out = calculate_confidence_score(bet(**kw))
            self.assertEqual(out["tier"], "LOW", kw)
            self.assertEqual(out["display_label"], "Tham khảo nhẹ", kw)
            self.assertLessEqual(out["confidence_score"], 59.0, kw)
            self.assertFalse(out["label_gate_ok"], kw)

    def test_early_du_cung_duoc_nhan_manh(self):
        out = calculate_confidence_score(bet(phase="EARLY"))
        self.assertTrue(out["label_gate_ok"])
        self.assertIn(out["display_label"], ("Kèo nên vào", "Cân nhắc"))

    def test_ht_giu_chuan_khong_cap_l1l2(self):
        # HT thiếu XI/xG/góc khai báo + fallback: không áp cap L1/L2.
        out = calculate_confidence_score(bet(
            phase="HALF_TIME", has_lineup=False, official_lineup=False,
            has_xg=False, has_corners=False, is_fallback=True))
        self.assertTrue(out["label_gate_ok"])
        self.assertGreater(out["confidence_score"], 59.0)
        self.assertNotEqual(out["display_label"], "Tham khảo nhẹ")


class TestRankerLabelGate(unittest.TestCase):
    def test_lineup_phase_khong_tu_co_xi(self):
        # Pha LINEUP_CONFIRMED mà không khai báo XI/xG/góc: cap.
        s = score_candidate(cand(), {"phase": "LINEUP_CONFIRMED"})
        self.assertEqual(s["confidence_label"], "THAM KHẢO")
        self.assertEqual(s["display_label"], "Tham khảo nhẹ")
        self.assertLessEqual(s["score"], 59.0)
        self.assertTrue(s["label_gate_fails"])

    def test_du_xi_xg_goc_qua_cong_duoc_nhan_manh(self):
        res = rank_candidates([cand()], {"phase": "LINEUP_CONFIRMED",
                                         **DU})
        self.assertIn(res["confidence_label"], ("TÍN CAO", "CÂN NHẮC"))
        self.assertIn(res["display_label"], ("Kèo nên vào", "Cân nhắc"))
        self.assertFalse(res["is_fallback"])
        self.assertTrue(res["label_gate_ok"])

    def test_truot_cong_fallback_tham_khao_nhe(self):
        # Đủ XI/xG/góc nhưng bất định vượt cổng -> fallback nhẹ.
        res = rank_candidates(
            [cand(uncertainty=0.90)],
            {"phase": "EARLY", **DU})
        self.assertEqual(res["confidence_label"], "THAM KHẢO")
        self.assertEqual(res["display_label"], "Tham khảo nhẹ")
        self.assertTrue(res["is_fallback"])
        self.assertLessEqual(res["score"], 59.0)
        self.assertEqual(res["pick"]["display_label"], "Tham khảo nhẹ")
        for pick in res["top_picks"]:
            self.assertEqual(pick["confidence_label"], "THAM KHẢO")

    def test_candidate_fallback_flag_tham_khao_nhe(self):
        res = rank_candidates([cand(is_fallback=True)],
                              {"phase": "LINEUP_CONFIRMED", **DU})
        self.assertEqual(res["display_label"], "Tham khảo nhẹ")
        self.assertTrue(res["is_fallback"])

    def test_missing_xg_goc_trong_missing_fields_cap(self):
        res = rank_candidates(
            [cand()], {"phase": "EARLY", **DU,
                       "missing_fields": ["home.xg_layers",
                                          "away.corners"]})
        self.assertEqual(res["display_label"], "Tham khảo nhẹ")

    def test_ht_truot_cong_chi_ha_tran_can_nhac(self):
        # Chuẩn HT cũ: TÍN CAO trượt cổng -> CÂN NHẮC, không cap 59.
        res = rank_candidates(
            [cand(uncertainty=0.90)],
            {"phase": "HALF_TIME", **DU})
        self.assertNotEqual(res["display_label"], "Tham khảo nhẹ")
        if res["confidence_label"] == "CÂN NHẮC":
            self.assertGreater(res["score"], 59.0)


class TestPipelineLabelGate(unittest.TestCase):
    def test_lineup_chua_xi_chinh_thuc_tham_khao_nhe(self):
        ctx = copy.deepcopy(BASE_CTX)
        ctx.pop("official_lineup", None)
        res = MusePredictionPipeline(max_picks=2).run_match(
            "m1", ctx, copy.deepcopy(ODDS))
        self.assertEqual(res["ui_status"]["status_label"],
                         "Chờ đội hình chính thức")
        self.assertTrue(res["top_picks"])
        for pick in res["top_picks"]:
            self.assertEqual(pick["confidence_label"], "THAM KHẢO")
            self.assertEqual(pick["display_label"], "Tham khảo nhẹ")
            self.assertLessEqual(pick["confidence_score"], 59.0)
            self.assertTrue(pick["is_fallback"])

    def test_lineup_du_xi_xg_goc_khong_bi_cap_oan(self):
        res = MusePredictionPipeline(max_picks=2).run_match(
            "m1", copy.deepcopy(BASE_CTX), copy.deepcopy(ODDS))
        self.assertEqual(res["ui_status"]["status_label"],
                         "Đã chốt đội hình")
        self.assertTrue(res["official_lineup"])
        self.assertTrue(res["has_xg"])
        self.assertTrue(res["has_corners"])
        self.assertTrue(res["label_gate_ok"])
        # Pick chính đủ điều kiện nhãn mạnh; pick phụ điểm thấp
        # vẫn Tham khảo nhẹ theo score là đúng, không phải cap oan.
        self.assertFalse(res["top_picks"][0]["is_fallback"])
        self.assertIn(res["top_picks"][0]["display_label"],
                      ("Kèo nên vào", "Cân nhắc"))

    def test_swr_fallback_l1l2_tham_khao_nhe(self):
        pipe = MusePredictionPipeline(max_picks=2)
        first = pipe.run_match("m1", copy.deepcopy(BASE_CTX),
                               copy.deepcopy(ODDS))
        self.assertTrue(first["top_picks"])
        res = pipe.run_match("m1", copy.deepcopy(BASE_CTX),
                             odds_feed=None, is_odds_suspended=True)
        self.assertTrue(res["kept_previous_picks"])
        for pick in res["top_picks"]:
            self.assertEqual(pick["confidence_label"], "THAM KHẢO")
            self.assertEqual(pick["display_label"], "Tham khảo nhẹ")
            self.assertTrue(pick["is_fallback"])
            self.assertLessEqual(pick["confidence_score"], 59.0)


if __name__ == "__main__":
    unittest.main()
