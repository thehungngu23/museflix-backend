"""Cổng Tài thẻ ranker: L1/L2 cấm fallback, chỉ cổng chính
edge>=4% + confidence>=65 + |Elo diff|<200; HT H1>=2 thẻ giằng co
mới Tài thẻ H2, 0 thẻ một chiều ưu tiên Xỉu thẻ/bàn/góc."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core.ranker import cards_gate, rank_candidates  # noqa: E402
from tests.test_label_l1l2 import DU, cand  # noqa: E402


def cards(**kw):
    d = dict(market="CARD_OU", engine="cards", selection="over",
             side="over", line=3.5)
    d.update(kw)
    return cand(**d)


class TestCardsGateL1L2(unittest.TestCase):
    def test_fallback_bi_cam_chon_keo_khac(self):
        res = rank_candidates([cards(), cand()],
                              {"phase": "EARLY", "elo_diff": 100})
        self.assertEqual(res["pick"]["family"], "OU")
        self.assertEqual([f["filter"] for f in res["filtered"]],
                         ["cards_gate"])

    def test_qua_cong_chinh_duoc_pick(self):
        res = rank_candidates([cards(), cand()],
                              {"phase": "LINEUP_CONFIRMED", **DU,
                               "elo_diff": 100})
        self.assertEqual(res["pick"]["family"], "Card")
        self.assertEqual(res["filtered"], [])

    def test_elo_diff_200_bi_cam(self):
        res = rank_candidates([cards(), cand()],
                              {"phase": "EARLY", **DU, "elo_diff": 250})
        self.assertEqual(res["pick"]["family"], "OU")

    def test_thieu_elo_fail_closed(self):
        res = rank_candidates([cards(), cand()],
                              {"phase": "EARLY", **DU})
        self.assertEqual(res["pick"]["family"], "OU")

    def test_confidence_duoi_65_bi_cam(self):
        weak = cards(p_win=0.58, p_cal=0.58, p_lose=0.42, odd=1.85)
        res = rank_candidates([weak, cand()],
                              {"phase": "EARLY", **DU, "elo_diff": 50})
        self.assertEqual(res["pick"]["family"], "OU")

    def test_edge_nho_bi_cam(self):
        scored = {"family": "Card", "period": "FT", "edge": 0.02,
                  "score": 80.0, "is_fallback": False,
                  "label_gate_ok": True, "gate_ok": True,
                  "candidate": cards()}
        ok, reasons = cards_gate(scored, {"phase": "EARLY",
                                          "elo_diff": 10})
        self.assertFalse(ok)
        self.assertTrue(any("edge" in r for r in reasons))

    def test_chi_tai_the_fail_closed_khong_pick_fallback(self):
        res = rank_candidates([cards()],
                              {"phase": "EARLY", "elo_diff": 100})
        self.assertIsNone(res.get("pick"))
        self.assertTrue(res.get("fail_closed"))


class TestCardsGateHT(unittest.TestCase):
    def test_h1_2_the_giang_co_duoc_tai_the_h2(self):
        res = rank_candidates(
            [cards(period="H2"), cand(period="H2")],
            {"phase": "HALF_TIME", "cards_h1": 2,
             "ht_home_score": 1, "ht_away_score": 1})
        self.assertEqual(res["pick"]["family"], "Card")

    def test_h1_duoi_2_the_cam_tai_the_h2(self):
        for n in (0, 1):
            res = rank_candidates(
                [cards(period="H2"), cand(period="H2")],
                {"phase": "HALF_TIME", "cards_h1": n,
                 "ht_home_score": 0, "ht_away_score": 0})
            self.assertEqual(res["pick"]["family"], "OU", n)

    def test_h1_2_the_nhung_mot_chieu_cam(self):
        res = rank_candidates(
            [cards(period="H2"), cand(period="H2")],
            {"phase": "HALF_TIME", "cards_h1": 3,
             "ht_home_score": 3, "ht_away_score": 0})
        self.assertEqual(res["pick"]["family"], "OU")

    def test_0_the_mot_chieu_uu_tien_xiu(self):
        under = cards(selection="under", side="under", period="H2",
                      p_win=0.60, p_cal=0.60, p_lose=0.40)
        over_goals = cand(period="H2", p_win=0.61, p_cal=0.61,
                          p_lose=0.39)
        res = rank_candidates(
            [over_goals, under],
            {"phase": "HALF_TIME", "cards_h1": 0,
             "ht_home_score": 2, "ht_away_score": 0})
        self.assertEqual(res["pick"]["family"], "Card")
        self.assertEqual(res["pick"]["side"], "under")
        self.assertEqual(res["pick"]["ht_under_priority"], 0.03)

    def test_0_the_giang_co_khong_uu_tien(self):
        under = cards(selection="under", side="under", period="H2")
        res = rank_candidates(
            [under, cand(period="H2")],
            {"phase": "HALF_TIME", "cards_h1": 0,
             "ht_home_score": 0, "ht_away_score": 0})
        self.assertEqual(res["pick"].get("ht_under_priority", 0), 0)


if __name__ == "__main__":
    unittest.main()
