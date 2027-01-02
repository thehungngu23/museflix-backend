"""Museflix Sports Sync API + prediction-engine mount.

Sync trạng thái/tỉ số (sửa 02/01/2027, lỗi Brighton-Man Utd xong
vẫn Trực tiếp HT + Torino/Lazio đá 21:00 chưa lên Trực tiếp):
- Trước: /api/cron/sync-sports chỉ hút ESPN eng.1 (Serie A không có),
  status thô STATUS_*, không ai gọi cron đều, upsert mw_matches sai
  shape/cột nên luôn lỗi im lặng, FINISHED không ghi DataBooster.
- Nay: 8 giải soccer (top-5 + UCL/UEL/UECL, env SYNC_SOCCER_LEAGUES
  ghi đè) + môn khác giữ nguyên; status canonical dùng chung
  prediction-engine/src/match_status.py (SCHEDULED/DELAYED/IN_PLAY/
  HT/ET/PEN/SUSPENDED/POSTPONED/CANCELLED/ABANDONED/FINISHED) kèm
  raw_status/label/is_live theo cửa sổ kickoff+180/+135/+15;
  FINISHED soccer ghi DataBooster idempotent (Elo + trọng tài đúng
  1 lần), hoãn/hủy/bỏ dở/tạm dừng tuyệt đối không ghi.
- Vòng nền trong process mỗi SYNC_SPORTS_INTERVAL_SEC (mặc định
  240s, kẹp 120-300s theo chốt 2-5 phút; =0 tắt) chạy sync soccer
  + hâm cache fixtures Node đúng key frontend hỏi (dates=-1,0,1,2
  UTC) để request đầu của Sếp không nhận bản stale hàng chục phút
  (fixtures Node stale-while-revalidate: request đầu sau idle trả
  bản cũ, build nền xong request sau mới tươi). Workflow Actions
  */5 đang bị chặn quyền Workflows nên vòng nền này là đường đều
  2-5 phút không phụ thuộc Actions; hâm fixtures tắt bằng
  SYNC_WARM_FIXTURES=0.
- Sync KHÔNG gọi odds_fallback từng trận nữa (đốt quota/chậm vòng
  4 phút); kèo vẫn ở /api/odds + odds-pl backend Node như cũ.
"""
import asyncio
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone

import httpx
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

import odds_fallback

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "prediction-engine"))
from src.api import create_app as create_prediction_app  # noqa: E402
from src.api import validation_error_handler  # noqa: E402
from src.match_status import classify_live, status_from_match  # noqa: E402
from src.pipeline import predict_context  # noqa: F401,E402

from supabase import create_client  # noqa: E402

app = FastAPI(title="Museflix Sports Sync API")
# include_router không mang exception handler của app con: đăng ký
# tường minh để payload sai trả 422 validation_error có cấu trúc.
app.add_exception_handler(RequestValidationError,
                          validation_error_handler)
_prediction_app = create_prediction_app()
app.include_router(_prediction_app.router)
app.state.prediction_storage = _prediction_app.state.storage
app.state.sync_last = None

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")

supabase = None
if SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY:
    supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)

_ESPN = "https://site.api.espn.com/apis/site/v2/sports"
SOCCER_LEAGUES = [s.strip() for s in os.getenv(
    "SYNC_SOCCER_LEAGUES",
    "eng.1,ita.1,esp.1,ger.1,fra.1,uefa.champions,uefa.europa,"
    "uefa.europa.conf").split(",") if s.strip()]
SPORTS_CONFIG = {
    "football": {"name": "Football", "sport": "soccer",
                 "leagues": SOCCER_LEAGUES},
    "basketball": {"name": "Basketball", "sport": "basketball",
                   "leagues": ["nba"]},
    "tennis": {"name": "Tennis", "sport": "tennis", "leagues": ["atp"]},
    "mma": {"name": "UFC/MMA", "sport": "mma", "leagues": ["ufc"]},
    "f1": {"name": "F1", "sport": "racing", "leagues": ["f1"]},
    "esports": {"name": "Esports", "sport": "esports",
                "leagues": ["esports"]},
}
NODE_BASE = os.getenv(
    "MUSEFLIX_RAILWAY_BASE",
    "https://stremio-vip-addon-production.up.railway.app").rstrip("/")


def _int_or_none(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _kickoff_ts(value):
    try:
        return datetime.fromisoformat(
            str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def normalize_espn_event(ev, sport_key, league, now_ts=None):
    """ESPN event -> row sync canonical. Thuần, test được offline."""
    now_ts = time.time() if now_ts is None else now_ts
    comp = (ev.get("competitions") or [{}])[0] or {}
    status_obj = comp.get("status") or ev.get("status") or {}
    type_obj = status_obj.get("type") or {}
    raw_status = type_obj.get("name") or "STATUS_SCHEDULED"
    canonical = status_from_match({
        "status": raw_status, "state": type_obj.get("state"),
        "statusDetail": type_obj.get("detail")
        or type_obj.get("shortDetail"),
    }, source="espn") or "SCHEDULED"
    home_team = away_team = ""
    home_score = away_score = None
    for c in comp.get("competitors") or []:
        name = (c.get("team") or {}).get("displayName") or \
            (c.get("athlete") or {}).get("displayName") or ""
        if c.get("homeAway") == "home":
            home_team, home_score = name, _int_or_none(c.get("score"))
        elif c.get("homeAway") == "away":
            away_team, away_score = name, _int_or_none(c.get("score"))
    kickoff = ev.get("date") or ""
    live = classify_live(canonical, _kickoff_ts(kickoff), now_ts,
                         sources=1)
    officials = comp.get("officials") or []
    referee = ""
    for off in officials:
        if isinstance(off, dict) and off.get("displayName"):
            referee = off["displayName"]
            break
    ev_id = str(ev.get("id") or "")
    return {
        "match_id": int(ev_id) if ev_id.isdigit() else ev_id,
        "web_match_id": f"espn_{league.replace('.', '_')}_{ev_id}",
        "sport": sport_key, "league": league,
        "league_name": league,
        "home_team": home_team, "away_team": away_team,
        "match_time": kickoff, "kickoff": kickoff,
        "status": canonical, "canonical_status": canonical,
        "raw_status": raw_status,
        "status_detail": type_obj.get("detail")
        or type_obj.get("shortDetail") or "",
        "period": status_obj.get("period"),
        "clock": status_obj.get("displayClock") or "",
        "is_live": live["is_live"], "provisional": live["provisional"],
        "delayed": live["delayed"], "label": live["label"],
        "home_score": home_score, "away_score": away_score,
        "score": (f"{home_score} - {away_score}"
                  if home_score is not None
                  and away_score is not None else ""),
        "referee": referee,
        "odds": comp.get("odds") or {},
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


async def fetch_from_espn(sport_key: str):
    cfg = SPORTS_CONFIG.get(sport_key)
    if not cfg:
        return []
    matches, errors = [], []
    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    async with httpx.AsyncClient(timeout=10.0,
                                 follow_redirects=True) as client:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; "
                                 "Win64; x64)"}
        for league in cfg["leagues"]:
            events = None
            for host in (_ESPN, _ESPN.replace("site.api", "site.web.api")):
                url = (f"{host}/{cfg['sport']}/{league}/scoreboard"
                       f"?dates={today}")
                try:
                    resp = await client.get(url, headers=headers)
                except Exception as err:
                    errors.append(f"{league}: {type(err).__name__}")
                    continue
                if resp.status_code == 200:
                    events = resp.json().get("events", [])
                    break
                errors.append(f"{league}: HTTP {resp.status_code}")
            for ev in events or []:
                matches.append(normalize_espn_event(
                    ev, sport_key, league))
    fetch_from_espn.last_errors = errors
    return matches


def _mw_row(row):
    """Row đúng cột + check constraint mw_matches (007): status chỉ
    scheduled/live/finished. Canonical chi tiết nằm ở response sync
    + football_matches; mw là kho preload nên hoãn/hủy/tạm dừng về
    scheduled (không live, không finished) thay vì ghi sai constraint
    làm cả upsert chết như bản cũ."""
    status = ("live" if row["is_live"] else
              "finished" if row["canonical_status"] == "FINISHED"
              else "scheduled")
    slug = lambda s: re.sub(r"[^a-z0-9]+", "_",  # noqa: E731
                            str(s or "").lower()).strip("_")
    return {
        "match_id": f"espn:{str(row['match_id'])}",
        "league": row["league"], "kickoff": row["kickoff"],
        "home_team": row["home_team"], "away_team": row["away_team"],
        "home_key": slug(row["home_team"]),
        "away_key": slug(row["away_team"]),
        "status": status, "score_home": row["home_score"],
        "score_away": row["away_score"], "source": "espn-sync",
        "updated_at": row["updated_at"],
    }


_booster = None


def record_finished_to_booster(rows):
    """FINISHED soccer -> DataBooster idempotent (Elo + trọng tài
    đúng 1 lần theo match_key). Hoãn/hủy/bỏ dở/tạm dừng/live không
    vào đây. Lỗi từng trận ghi vào summary, không giết cả vòng sync;
    vòng sau POST lại vẫn idempotent nên tự lành."""
    global _booster
    summary = {"finished_seen": 0, "inserted": 0, "duplicate": 0,
               "errors": []}
    finished = [r for r in rows
                if r.get("sport") == "football"
                and r.get("canonical_status") == "FINISHED"
                and r.get("home_score") is not None
                and r.get("away_score") is not None
                and r.get("home_team") and r.get("away_team")]
    summary["finished_seen"] = len(finished)
    if not finished:
        return summary
    if _booster is None:
        from src.collectors.data_booster import DataBooster
        _booster = DataBooster()
    for row in finished:
        try:
            inserted = _booster.process_finished_match({
                "match_id": row["web_match_id"],
                "date": row["kickoff"], "league": row["league"],
                "home": row["home_team"], "away": row["away_team"],
                "home_goals": row["home_score"],
                "away_goals": row["away_score"],
                "referee": row.get("referee") or None,
                "status": row["canonical_status"],
            })
            summary["inserted" if inserted else "duplicate"] += 1
        except Exception as err:  # retry vòng sync sau
            summary["errors"].append(
                f"{row['web_match_id']}: {type(err).__name__}: {err}")
    return summary


async def run_sync(sport_keys=None):
    results, all_rows = {}, []
    for sport_key in (sport_keys or list(SPORTS_CONFIG)):
        try:
            matches = await fetch_from_espn(sport_key)
        except Exception as err:
            results[sport_key] = {"status": "error",
                                  "message": str(err)}
            continue
        all_rows.extend(matches)
        by_status = {}
        for m in matches:
            by_status[m["canonical_status"]] = \
                by_status.get(m["canonical_status"], 0) + 1
        results[sport_key] = {"status": "success",
                              "count": len(matches),
                              "by_status": by_status,
                              "fetch_errors": getattr(
                                  fetch_from_espn, "last_errors", [])}
    booster = record_finished_to_booster(all_rows)
    db_error = None
    if supabase and all_rows:
        # football_matches: giữ shape cột cũ (match_id/league_name/
        # home_team/away_team/match_time/status/score/updated_at),
        # status nay canonical thay STATUS_* thô.
        fm_rows = [{k: r[k] for k in (
            "match_id", "league_name", "home_team", "away_team",
            "match_time", "status", "score", "updated_at")}
            for r in all_rows if isinstance(r["match_id"], int)]
        try:
            if fm_rows:
                supabase.table("football_matches") \
                    .upsert(fm_rows).execute()
        except Exception as err:
            db_error = f"football_matches: {err}"
        try:
            supabase.table("mw_matches").upsert(
                [_mw_row(r) for r in all_rows
                 if r["kickoff"] and r["home_team"]]).execute()
        except Exception as err:
            db_error = (db_error + "; " if db_error else "") + \
                f"mw_matches: {err}"
    out = {"status": "partial_success" if db_error else "success",
           "total_synced": len(all_rows), "details": results,
           "booster": booster,
           "timestamp": datetime.now(timezone.utc).isoformat()}
    if db_error:
        out["database_error"] = db_error
    app.state.sync_last = out
    return out


async def warm_fixtures():
    """Hâm cache fixtures Node đúng key frontend (dates -1,0,1,2
    UTC). Response stale cũng được: mục đích là kích build nền
    single-flight để cache không bao giờ già quá 1 vòng sync."""
    today = datetime.now(timezone.utc).date()
    dates = ",".join(str(today + timedelta(days=d))
                     for d in (-1, 0, 1, 2))
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(
            f"{NODE_BASE}/api/sports/fixtures",
            params={"dates": dates},
            headers={"User-Agent": "museflix-sync-warm/1.0"})
        return resp.status_code


def _sync_interval():
    try:
        value = int(os.getenv("SYNC_SPORTS_INTERVAL_SEC", "240"))
    except ValueError:
        value = 240
    if value == 0:
        return 0
    return max(120, min(300, value))  # chốt đều 2-5 phút


async def _sync_loop():
    interval = _sync_interval()
    if not interval:
        return
    while True:
        try:
            await run_sync(["football"])
            if os.getenv("SYNC_WARM_FIXTURES", "1") != "0":
                await warm_fixtures()
        except Exception:
            pass  # vòng sau thử lại; endpoint tay vẫn dùng được
        await asyncio.sleep(interval)


@app.on_event("startup")
async def _start_sync_loop():
    if _sync_interval():
        asyncio.create_task(_sync_loop())


@app.get("/")
def read_root():
    return {"status": "running",
            "service": "Museflix Sports Sync Backend",
            "prediction_engine": "mounted",
            "sync_interval_sec": _sync_interval(),
            "soccer_leagues": SOCCER_LEAGUES,
            "sync_last": app.state.sync_last,
            "prediction_routes": ["/health",
                                  "/api/predictions/evaluate",
                                  "/api/predictions/{match_id}",
                                  "/api/predictions/finished",
                                  "/api/stats/winrate"]}


@app.get("/api/cron/sync-sports")
async def sync_sports():
    return await run_sync()


@app.get("/api/odds")
async def api_get_fallback_odds(match_id: str = "", home: str = "",
                                away: str = "",
                                sport: str = "football"):
    if not home or not away:
        return {"status": "error",
                "message": "Missing home or away team name"}
    key = match_id or f"{home}_{away}"
    data = await odds_fallback.get_fallback_odds(
        key, home, away, sport)
    if data:
        return {"status": "success", "data": data}
    return {"status": "empty", "data": None}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
