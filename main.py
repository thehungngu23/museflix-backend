from fastapi import FastAPI, HTTPException
import os
import httpx
from datetime import datetime, timezone
import odds_fallback

from supabase import create_client

app = FastAPI(title="Museflix Sports Sync API")

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")

supabase = None
if SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY:
    supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)

SPORTS_CONFIG = {
    "football": {"name": "Football", "espn_endpoint": "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard"},
    "basketball": {"name": "Basketball", "espn_endpoint": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"},
    "tennis": {"name": "Tennis", "espn_endpoint": "https://site.api.espn.com/apis/site/v2/sports/tennis/atp/scoreboard"},
    "mma": {"name": "UFC/MMA", "espn_endpoint": "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard"},
    "f1": {"name": "F1", "espn_endpoint": "https://site.api.espn.com/apis/site/v2/sports/racing/f1/scoreboard"},
    "esports": {"name": "Esports", "espn_endpoint": "https://site.api.espn.com/apis/site/v2/sports/esports/scoreboard"}
}

async def fetch_from_sofascore(sport_key: str):
    # Simulated Sofascore fetch with fallback
    raise Exception("Sofascore 403 Forbidden / Rate limit")

async def fetch_from_espn(sport_key: str):
    cfg = SPORTS_CONFIG.get(sport_key)
    if not cfg:
        return []
    url = cfg["espn_endpoint"]
    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        resp = await client.get(url, headers=headers)
        if resp.status_code != 200:
            return []
        data = resp.json()
        events = data.get("events", [])
        matches = []
        for ev in events:
            ev_id = ev.get("id")
            name = ev.get("name", "")
            date = ev.get("date", datetime.now(timezone.utc).isoformat())
            status = ev.get("status", {}).get("type", {}).get("name", "STATUS_SCHEDULED")
            competitions = ev.get("competitions", [{}])
            comp = competitions[0] if competitions else {}
            competitors = comp.get("competitors", [])
            
            home_team, away_team = "Home", "Away"
            home_score, away_score = "0", "0"
            for c in competitors:
                team_name = c.get("team", {}).get("displayName", "")
                score = c.get("score", "0")
                if c.get("homeAway") == "home":
                    home_team = team_name
                    home_score = score
                else:
                    away_team = team_name
                    away_score = score

            matches.append({
                "match_id": int(ev_id) if str(ev_id).isdigit() else abs(hash(ev_id)) % 1000000000,
                "league_name": f"{cfg['name']} - ESPN Sync",
                "home_team": home_team,
                "away_team": away_team,
                "match_time": date,
                "status": status,
                "score": f"{home_score} - {away_score}",
                "lineups": {"competitors": competitors},
                "odds": comp.get("odds", {}),
                "updated_at": datetime.now(timezone.utc).isoformat()
            })
        return matches

@app.get("/")
def read_root():
    return {"status": "running", "service": "Museflix Sports Sync Backend"}

@app.get("/api/cron/sync-sports")
async def sync_sports():
    results = {}
    total_synced = 0
    all_rows = []

    async with httpx.AsyncClient(timeout=10.0) as client:
        for sport_key in SPORTS_CONFIG.keys():
            matches = []
            try:
                # Try sofascore first (simulated fallback)
                matches = await fetch_from_sofascore(sport_key)
            except Exception:
                # Fallback to ESPN Public API
                try:
                    matches = await fetch_from_espn(sport_key)
                    # Use fallback if odds are missing
                    for m in matches:
                        if not m.get('odds'):
                            m['odds'] = await odds_fallback.get_fallback_odds(str(m.get('match_id', '')), m.get('home_team', ''), m.get('away_team', ''), sport_key)
                except Exception as e:
                    results[sport_key] = {"status": "error", "message": str(e)}
                    continue
            if matches:
                all_rows.extend(matches)
                results[sport_key] = {"status": "success", "count": len(matches)}
                total_synced += len(matches)
            else:
                results[sport_key] = {"status": "success", "count": 0}

    # Upsert to Supabase
    if supabase and all_rows:
        try:
            # 1. Upsert into football_matches
            supabase.table("football_matches").upsert(all_rows).execute()
            # 2. Also try sync to mw_matches if table exists
            try:
                supabase.table("mw_matches").upsert(all_rows).execute()
            except Exception:
                pass
        except Exception as db_err:
            return {"status": "partial_success", "synced_count": total_synced, "database_error": str(db_err), "details": results}

    return {
        "status": "success",
        "total_synced": total_synced,
        "details": results,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

# 31/12 keo du phong 3 tang (Oddspedia + Nowgoal + 365Scores, cache 45s
# trong odds_fallback): endpoint HTTP de stremio-vip-addon goi khi nguon
# keo chinh loi/rong/thieu tran. Chi tra du lieu that tu provider,
# khong co thi available:false (khong bia gia).
@app.get("/api/odds/fallback")
async def odds_fallback_endpoint(home: str = "", away: str = "", sport: str = "football", match_id: str = ""):
    home = (home or "").strip()
    away = (away or "").strip()
    if not home or not away:
        return {"available": False, "reason": "missing-teams", "markets": None}
    key = match_id or (home + "|" + away)
    try:
        data = await odds_fallback.get_fallback_odds(key, home, away, sport or "football")
    except Exception as e:
        return {"available": False, "reason": "fallback-error", "error": str(e)[:200], "markets": None}
    if not data:
        return {"available": False, "reason": "no-fallback-odds", "markets": None}
    return {"available": True, "provider": data.get("provider", ""), "markets": data.get("markets"),
            "raw_feed_available": bool(data.get("raw_feed_available")),
            "updated_at": data.get("updated_at")}
