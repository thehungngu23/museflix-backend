"""4 rủi ro pipeline Sếp chốt 23:20 01/01/2027."""
import os, sys, unittest
from dataclasses import dataclass, field
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.adapter import MARKET_MAP, normalize_selection, normalize_team_name
from src.core.ranker import rank_candidates
import src.pipeline as pipeline

@dataclass
class Ctx:
    home: str = "Manchester United"
    away: str = "Wolverhampton Wanderers"
    teams: dict = field(default_factory=lambda: {
        "home": {"standing": {"shortName": "Man Utd"}},
        "away": {"standing": {"shortName": "Wolves"}}})

class TestPipelineRisks(unittest.TestCase):
    def test_aliases_dataclass(self):
        ctx = Ctx()
        self.assertEqual(normalize_selection(ctx, "1x2", "Man Utd"), "home")
        self.assertEqual(normalize_selection(ctx, "asian-handicap", "Wolves +0.5"), "away")
        self.assertEqual(normalize_selection(ctx, "double-chance", "Man Utd hoặc Hòa"), "home_draw")
        self.assertEqual(normalize_selection(Ctx("Nottingham Forest", "Paris Saint-Germain"),
                                             "1x2", "Nottm Forest"), "home")
        self.assertEqual(normalize_selection(Ctx("Nottingham Forest", "Paris Saint-Germain"),
                                             "1x2", "PSG"), "away")

    def test_dict_and_nested_ctx_no_attribute_error(self):
        ctx = {"home": {"name": "Manchester United", "season": {}},
               "away": {"name": "Wolverhampton Wanderers", "season": {}}}
        self.assertEqual(normalize_selection(ctx, "1x2", "Man Utd"), "home")
        ctx2 = {"home_name": "Manchester United", "away_name": "Wolverhampton Wanderers",
                "home": {"season": {}}, "away": {"season": {}}}
        self.assertEqual(normalize_selection(ctx2, "1x2", "Wolves"), "away")
        self.assertIsNone(normalize_selection({}, "1x2", "Man Utd"))

    def test_market_guards_and_vietnamese(self):
        ctx = Ctx("Taipei City", "Xiu City")
        self.assertEqual(normalize_selection(ctx, "asian-handicap", "Taipei City"), "home")
        self.assertEqual(normalize_selection(ctx, "over-under", "Tài 2.5"), "over")
        self.assertEqual(normalize_selection(ctx, "both-teams-to-score", "Không"), "no")

    def test_adapter_owns_market_map(self):
        self.assertIs(pipeline._MARKET_MAP, MARKET_MAP)
        self.assertIs(pipeline._selection, normalize_selection)
        self.assertEqual(normalize_team_name("Man Utd"), "manchester united")

    def test_rank_candidates_top2_low_odds_not_hard_filtered(self):
        def cand(market, side, odd, p):
            return {"market": market, "period": "FT", "selection": side,
                    "side": side, "line": 2.5 if market == "OU" else None,
                    "odd": odd, "p_win": p, "p_push": 0.0, "p_lose": 1-p,
                    "p_market": 1/odd, "engine": "goals", "phase": "EARLY"}
        res = rank_candidates([cand("OU", "over", 1.65, 0.66),
                               cand("1X2", "home", 1.72, 0.62),
                               cand("BTTS", "yes", 1.75, 0.60)],
                              {"match_id": "m", "phase": "EARLY"})
        self.assertEqual(len(res["top_picks"]), 2)
        self.assertTrue(all(p["odd"] < 1.8 for p in res["top_picks"]))

if __name__ == "__main__":
    unittest.main()
