"""Three independent prediction engines (lane B).

Independence contract (Sep chot 22:43 01/01/2027): goals, corners and
cards each derive their own mu and full distribution from their own
inputs (goals/xG, corner layers, card/foul/referee layers).  No engine
imports or reads another engine's output to pick a bet; the ranker is
the only place their candidates meet.

Unified interface -- every engine module provides:
    ENGINE: str                       ("goals" | "corners" | "cards")
    forecast(ctx) -> Forecast         ctx = loose dict/dataclass (duck-typed)
    Forecast.engine / .script_tag     source tag + match-script tag
    Forecast.mu_home_ft / mu_away_ft / mu_home_h1 / mu_away_h1
    Forecast.model_mode / .notes / .data_quality
    Forecast.prob_*(...) -> (p_win, p_push, p_lose)   stake fractions
    Forecast.candidates(lines=None) -> list[dict]
        each candidate: engine, script_tag, market, period, selection,
        line, p_win/p_push/p_lose, p_raw_win/p_raw_push/p_raw_lose
        (raw model prob, pre-calibration), fair_odds, mu_home, mu_away.

Calibration (alpha shrinkage towards the de-vigged market, shadow
records, Platt/isotonic hooks) lives in src/core/devig.py and is
applied by the ranker, not inside the engines, so p_raw stays honest.
"""

from . import cards_engine, corners_engine, goals_engine

ENGINES = {
    goals_engine.ENGINE: goals_engine,
    corners_engine.ENGINE: corners_engine,
    cards_engine.ENGINE: cards_engine,
}

__all__ = ["ENGINES", "goals_engine", "corners_engine", "cards_engine"]
