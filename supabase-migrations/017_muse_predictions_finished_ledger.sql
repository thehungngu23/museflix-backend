-- Museflix migration 017 — prediction-engine bền trên Supabase (02/01/2027)
-- Sếp duyệt: SQLite trên Railway ephemeral (redeploy mất SWR picks,
-- pick_history, finished ledger, thống kê trọng tài/H2H) nên chuyển
-- lớp bền sang Supabase sẵn có, SQLite chỉ còn là store làm việc
-- hydrate từ 2 bảng này lúc khởi động + mirror mỗi lần ghi.
--
-- Cách chạy (Sếp): Supabase Dashboard → SQL Editor → New query →
-- dán TOÀN BỘ file này → Run. Chạy lại được (IF NOT EXISTS), không
-- xóa dữ liệu cũ. Chưa chạy thì backend vẫn chạy SQLite như cũ,
-- /health báo supabase_status=error kèm lỗi nguyên văn (bảng chưa có).
--
-- Bảo mật: RLS bật, KHÔNG tạo policy nào -> anon/authenticated
-- không đọc/ghi được gì; chỉ service_role phía server (Railway env
-- SUPABASE_SERVICE_ROLE_KEY, bỏ qua RLS) chạm được 2 bảng này.

-- 1) SWR picks + sổ kèo: 1 dòng/trận.
--    payload      = khung DỰ ĐOÁN CỦA MUSE gần nhất (Top 1-2, pha,
--                   phút, tỉ số...) đúng JSON GET /api/predictions/{id} trả.
--    pick_history = mảng mọi kèo đã ghi cho trận (id, pha, rank,
--                   market, odds, model_prob, tier, result chấm...),
--                   giữ id ổn định qua redeploy để settle/winrate đúng.
create table if not exists public.muse_predictions (
  match_id     text primary key,
  phase        text not null default 'EARLY',
  minute       int  not null default 0,
  score        text not null default '0-0',
  payload      jsonb not null default '{}'::jsonb,
  pick_history jsonb not null default '[]'::jsonb,
  updated_at   timestamptz not null default now()
);

alter table public.muse_predictions enable row level security;

create index if not exists muse_predictions_updated_idx
  on public.muse_predictions (updated_at desc);

-- 2) Sổ trận đã kết thúc + DataBooster trọng tài/H2H: 1 dòng/trận.
--    match_key = 'id:<match_id>' (khớp khóa idempotent của
--    DataBooster) hoặc 'cmp:<ngày>|<giải>|<nhà>|<khách>' khi nguồn
--    không cấp id. Ledger ghi payload/booster_status, booster ghi
--    cột chuẩn hóa (home/away/bàn/thẻ/phạm lỗi/góc/trọng tài) vào
--    CÙNG dòng này; cột chuẩn hóa để null được vì ledger có thể ghi
--    trước khi booster chuẩn hóa xong — tính đầy đủ do code ép.
create table if not exists public.muse_finished_ledger (
  match_key        text primary key,
  match_id         text,
  web_match_id     text,
  payload          jsonb,
  booster_status   text not null default 'pending',
  booster_done     boolean not null default false,
  booster_result   jsonb,
  played_at        text,
  league           text,
  league_key       text,
  home             text,
  away             text,
  home_key         text,
  away_key         text,
  pair_key         text,
  referee          text,
  referee_key      text,
  home_goals       int,
  away_goals       int,
  home_yellow      int,
  away_yellow      int,
  home_red         int,
  away_red         int,
  home_card_points int,
  away_card_points int,
  home_fouls       int,
  away_fouls       int,
  home_corners     int,
  away_corners     int,
  created_at       timestamptz not null default now(),
  updated_at       timestamptz not null default now()
);

alter table public.muse_finished_ledger enable row level security;

create index if not exists muse_finished_ledger_referee_idx
  on public.muse_finished_ledger (referee_key, league_key);
create index if not exists muse_finished_ledger_pair_idx
  on public.muse_finished_ledger (pair_key, played_at);
create index if not exists muse_finished_ledger_match_idx
  on public.muse_finished_ledger (match_id);
