-- Museflix migration 018 — Elo động bền trên Supabase (02/01/2027)
-- Tiếp migration 017: Elo trước đây tính lại từ last10 mỗi slate
-- (ephemeral, prior 1500 cho mọi đối thủ). Bảng này giữ rating động
-- theo (giải, đội): seed từ BXH/phong độ, blend prior 10 trận cuối
-- mùa trước khi mùa mới đá <5 trận, cập nhật mỗi trận FINISHED qua
-- DataBooster. SQLite vẫn là store làm việc, hydrate từ 2 bảng này
-- lúc khởi động + mirror mỗi lần seed/cập nhật.
--
-- Cách chạy (Sếp): Supabase Dashboard → SQL Editor → New query →
-- dán TOÀN BỘ file này → Run. Chạy lại được (IF NOT EXISTS), không
-- xóa dữ liệu cũ. Chưa chạy thì backend vẫn chạy SQLite như cũ,
-- /health báo supabase_status=error kèm lỗi nguyên văn (bảng chưa có)
-- sau khi hydrate ratings thất bại; picks/finished của 017 không bị
-- ảnh hưởng (hydrate ratings chạy riêng, sau 017).
--
-- Bảo mật: RLS bật, KHÔNG tạo policy nào -> anon/authenticated
-- không đọc/ghi được gì; chỉ service_role phía server (Railway env
-- SUPABASE_SERVICE_ROLE_KEY, bỏ qua RLS) chạm được 2 bảng này.

-- 1) Rating hiện hành: 1 dòng/(giải, đội).
--    elo           = Elo động hiện tại (seed BXH/phong độ rồi cộng
--                    delta từng trận FINISHED, K=20, sân nhà +60 kỳ vọng).
--    matches       = số trận FINISHED đã áp delta vào rating này.
--    season/season_played = mùa rating đang thuộc + số trận mùa đó
--                    (BXH played lúc seed, tăng theo trận FINISHED áp).
--    prior_*       = prior mùa trước đã blend lúc seed/rollover khi
--                    mùa mới <5 trận (elo từ tối đa 10 trận cuối mùa
--                    trước, trọng số (5-played)/10).
--    seeded_as_of  = mốc thời gian dữ kiện seed đã bao phủ; trận đá
--                    trước mốc này không áp delta nữa (đã trong BXH).
create table if not exists public.muse_team_ratings (
  league_key     text not null default '',
  league         text,
  team_key       text not null,
  team           text not null,
  elo            double precision not null,
  matches        int not null default 0,
  season         text,
  season_played  int,
  prior_elo      double precision,
  prior_n        int,
  prior_season   text,
  prior_weight   double precision,
  seed_source    text,
  seeded_as_of   text,
  last_match_key text,
  last_played_at text,
  created_at     timestamptz not null default now(),
  updated_at     timestamptz not null default now(),
  primary key (league_key, team_key)
);

alter table public.muse_team_ratings enable row level security;

create index if not exists muse_team_ratings_league_elo_idx
  on public.muse_team_ratings (league_key, elo desc);

-- 2) Sổ trận đã áp delta Elo: 1 dòng/trận, khóa match_key khớp
--    DataBooster ('id:<match_id>' hoặc 'cmp:<ngày>|<giải>|<nhà>|<khách>').
--    Đây là khóa idempotent: POST finished lại cùng trận không cộng
--    delta lần hai. home/away_elo_after giữ rating sau trận để khôi
--    phục muse_team_ratings nếu mirror rating hụt sau mirror applied
--    (code mirror applied trước, hydrate đối soát lại).
create table if not exists public.muse_team_rating_applied (
  match_key          text primary key,
  league_key         text not null default '',
  home_key           text not null,
  away_key           text not null,
  delta              double precision not null default 0,
  home_elo_after     double precision,
  away_elo_after     double precision,
  home_matches_after int,
  away_matches_after int,
  played_at          text,
  note               text,
  applied_at         timestamptz not null default now()
);

alter table public.muse_team_rating_applied enable row level security;

create index if not exists muse_team_rating_applied_league_idx
  on public.muse_team_rating_applied (league_key, applied_at);
