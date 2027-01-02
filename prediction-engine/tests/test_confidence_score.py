import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.core.ranker import score_candidate, confidence_label, select_top_picks
from src.core.confidence_scorer import (
    BetCandidate, calculate_confidence_score, norwich_sample_candidates)
from src.pipeline import predict_snapshot

def cand(**kw):
    c = {"match_id":"m","market":"OU","period":"FT","selection":"over","line":2.5,
         "odd":1.90,"bookmaker":"SBOBET","engine":"goals","p_win":0.58,
         "p_push":0.0,"p_lose":0.42,"p_raw":0.62,"alpha":0.18,"p_market":0.52,
         "mu_model":2.8,"mu_market":2.7,"uncertainty":0.2,"consensus":0.7,
         "alt_distance":0,"stale_sec":60,"data_completeness":0.8}
    c.update(kw); return c

class TestConfidenceScore(unittest.TestCase):
    def test_exact_maxima_45_25_15_15(self):
        s = score_candidate(cand(p_win=.95,p_cal=.95,p_implied=.50,previous_odd=2.0,
                                 lineup_confirmed=True,lineup_shock=.01,context_matched=True),
                            {"phase":"LINEUP_CONFIRMED","official_lineup":True,
                             "has_xg_10":True,"has_corners":True})
        self.assertEqual(s["score_breakdown"], {"S_prob":45.0,"S_edge":25.0,
                         "S_market":15.0,"S_context":15.0,"P_risk":0.0})
        self.assertEqual(s["score"], 100.0)
    def test_norwich_code_sample_exact(self):
        candidates=norwich_sample_candidates()
        scored=[calculate_confidence_score(c) for c in candidates]
        # Lane D thang diem hieu chuan lai (S_prob /0.35, S_edge /0.10).
        self.assertEqual([x["confidence_score"] for x in scored],
                         [94.9,81.9,54.8])
        self.assertEqual([x["badge"] for x in scored],
                         ["🟢 TÍN CAO","🟡 CÂN NHẮC","⚪ THAM KHẢO"])
        self.assertEqual(scored[0]["breakdown"],
            {"s_prob":39.9,"s_edge":25.0,"s_market":15.0,
             "s_market_base":12.0,"s_market_odds_bonus":3.0,
             "s_context":15.0,"p_risk":0.0})
        self.assertEqual(scored[1]["breakdown"]["s_prob"],33.9)
        self.assertEqual(scored[2]["risk_parts"],{"draw_risk":4.0})
        top=select_top_picks(candidates,max_picks=2)
        self.assertEqual([x["selection"] for x in top],
            ["Tài Góc 9.5 Cả Trận","Norwich -0.25 Hiệp 1"])
    def test_ranker_uses_confidence_scorer(self):
        a=score_candidate(cand(market="Corner",line=9.5,odd=1.88,p_win=.71,
            p_cal=.71,p_implied=.51,odds_stable=True,lineup_confirmed=True,
            lineup_shock=.01,context_matched=True),{"phase":"IN_PLAY"})
        self.assertEqual(a["score_breakdown"]["S_prob"],39.9)
        self.assertEqual(a["score"],87.9)
        self.assertEqual(a["confidence_label"],"TÍN CAO")
        self.assertEqual(a["score_detail"]["confidence"]["confidence_score"],87.9)
    def test_safety_bonus_and_context_phases(self):
        early=score_candidate(cand(line=2.25,has_xg_10=True,has_weather=True,
                                   has_referee=True),{"phase":"EARLY"})
        self.assertEqual(early["score_detail"]["safety_bonus"],3.0)
        self.assertEqual(early["score_breakdown"]["S_context"],10.0)
        # EARLY chua XI la binh thuong luot 1: P_risk no_lineup=4 (lane D).
        self.assertEqual(early["score_breakdown"]["P_risk"],4.0)
        ht=score_candidate(cand(lineup_confirmed=True,lineup_shock=.01,corners_h1=6),
                           {"phase":"HALF_TIME"})
        self.assertEqual(ht["score_breakdown"]["S_context"],15.0)
    def test_risk_parts_cap_25(self):
        s=score_candidate(cand(market="HDC",selection="home",line=-1.5,
            model_disagreement=.11,previous_odd=1.70,odd=1.90),
            {"phase":"EARLY"})
        self.assertEqual(s["score_detail"]["risk_parts"],
            {"no_lineup":4.0,"model_disagreement":12.0,
             "odds_move_opposite":12.0})
        self.assertEqual(s["score_breakdown"]["P_risk"],25.0)
        # Biến động ngược: base 0, odd 1.90 vẫn nhận +3 ưu tiên.
        self.assertEqual(s["score_breakdown"]["S_market"],3.0)
    def test_preferred_odd_is_s_market_bonus_not_hard_filter(self):
        def bet(odds):
            return BetCandidate(
                market_group="OU", period="FT", selection="Tài 2.5",
                odds=odds, opposite_odds=[1.95], opening_odds=odds,
                p_calibrated=.60, p_secondary_model=.59, phase="EARLY")
        low=calculate_confidence_score(bet(1.75))["breakdown"]
        preferred=calculate_confidence_score(bet(1.88))["breakdown"]
        self.assertEqual(low["s_market_base"],5.0)
        self.assertEqual(low["s_market_odds_bonus"],0.0)
        self.assertEqual(low["s_market"],5.0)
        self.assertEqual(preferred["s_market_base"],5.0)
        self.assertEqual(preferred["s_market_odds_bonus"],3.0)
        self.assertEqual(preferred["s_market"],8.0)
    def test_labels_and_gates(self):
        self.assertEqual(confidence_label(75),"TÍN CAO")
        self.assertEqual(confidence_label(60),"CÂN NHẮC")
        self.assertEqual(confidence_label(59.9),"THAM KHẢO")
        # Điểm cao nhưng P_cal<65% không được TÍN CAO.
        s=score_candidate(cand(p_cal=.64,p_implied=.40,previous_odd=2.0,
            lineup_confirmed=True,lineup_shock=.01),{"phase":"IN_PLAY"})
        self.assertNotEqual(s["confidence_label"],"TÍN CAO")
    def test_pipeline_real_snapshot(self):
        path=("/home/hatch/workspace/rapnha-tv/ai-team/reports/"
              "du-doan-epl-vong19-20270101/snapshot-prematch.json")
        if not os.path.exists(path): self.skipTest("snapshot not present")
        slate=predict_snapshot(path)
        self.assertEqual(len(slate["picks"]),10)
        for pick in slate["picks"]:
            self.assertGreater(pick["odd"],1.0)
            b=pick["score_breakdown"]
            self.assertLessEqual(b["S_prob"],45); self.assertLessEqual(b["S_edge"],25)
            self.assertLessEqual(b["S_market"],15); self.assertLessEqual(b["S_context"],15)
            self.assertLessEqual(b["P_risk"],25)
            self.assertIn(pick["confidence_label"],("TÍN CAO","CÂN NHẮC","THAM KHẢO"))

if __name__=="__main__": unittest.main()
