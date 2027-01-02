-- 020: muse_team_corner_stats cho DataBooster corners (02/01/2027).
-- Production missing home/away.corners khi match-info live tra
-- teamStats={home:null,away:null} (supplement T-15 mat khi live) va
-- payload chi con recent.cf. Bang nay persist layers goc for/against
-- season/home/away/recent10/recent5 (cf+ca, n) moi lan evaluate thay
-- teamStats.layers enriched/FotMob/365; HT/live teamStats null thi
-- DataBooster tra bang nay (roi seed data/team_corners.json + finished
-- ledger) de lap du layers, khong bia so. Seed duoi day la so that tu
-- snapshot-t15 2027-01-01/02 (14 doi EPL vong 19), cung noi dung
-- data/team_corners.json. RLS bat, khong policy: chi service_role.
create table if not exists public.muse_team_corner_stats (
  league_key text not null,
  team_key text not null,
  team text not null,
  league text,
  season text,
  layers jsonb not null,
  source text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  primary key (league_key, team_key)
);
alter table public.muse_team_corner_stats enable row level security;

insert into public.muse_team_corner_stats
  (league_key, team_key, team, league, season, layers, source, updated_at)
values
  ('eng 1', 'arsenal', 'Arsenal', 'eng.1', '2026/27', '{"season": {"n": 18, "cf": 5.33, "ca": 3.94}, "home": {"n": 8, "cf": 6.25, "ca": 3.88}, "away": {"n": 10, "cf": 4.6, "ca": 4.0}, "recent10": {"n": 10, "cf": 4.9, "ca": 4.0}, "recent5": {"n": 5, "cf": 5.2, "ca": 3.4}}'::jsonb, 'espn-summary-last10-local snapshot-t15', '2027-01-02T14:49:05+0000'::timestamptz),
  ('eng 1', 'brentford', 'Brentford', 'eng.1', '2026/27', '{"season": {"n": 18, "cf": 4.28, "ca": 4.83}, "home": {"n": 9, "cf": 4.44, "ca": 5.44}, "away": {"n": 9, "cf": 4.11, "ca": 4.22}, "recent10": {"n": 10, "cf": 4.4, "ca": 4.6}, "recent5": {"n": 5, "cf": 4.8, "ca": 4.8}}'::jsonb, 'espn-summary-last10-local snapshot-t15', '2027-01-02T14:49:11+0000'::timestamptz),
  ('eng 1', 'brighton hove albion', 'Brighton & Hove Albion', 'eng.1', '2026/27', '{"season": {"n": 18, "cf": 5.44, "ca": 4.33}, "home": {"n": 8, "cf": 6.0, "ca": 4.25}, "away": {"n": 10, "cf": 5.0, "ca": 4.4}, "recent10": {"n": 10, "cf": 5.6, "ca": 3.9}, "recent5": {"n": 5, "cf": 6.4, "ca": 3.8}}'::jsonb, 'espn-summary-last10-local snapshot-t15', '2027-01-02T12:18:36+0000'::timestamptz),
  ('eng 1', 'coventry city', 'Coventry City', 'eng.1', '2026/27', '{"season": {"n": 18, "cf": 3.67, "ca": 5.61}, "home": {"n": 10, "cf": 4.0, "ca": 5.0}, "away": {"n": 8, "cf": 3.25, "ca": 6.38}, "recent10": {"n": 10, "cf": 3.6, "ca": 6.2}, "recent5": {"n": 5, "cf": 3.8, "ca": 6.8}}'::jsonb, 'espn-summary-last10-local snapshot-t15', '2027-01-02T14:49:14+0000'::timestamptz),
  ('eng 1', 'crystal palace', 'Crystal Palace', 'eng.1', '2026/27', '{"season": {"n": 18, "cf": 2.83, "ca": 7.56}, "home": {"n": 9, "cf": 3.67, "ca": 6.56}, "away": {"n": 9, "cf": 2.0, "ca": 8.56}, "recent10": {"n": 10, "cf": 2.2, "ca": 9.2}, "recent5": {"n": 5, "cf": 1.2, "ca": 9.0}}'::jsonb, 'espn-summary-last10-local snapshot-t15', '2027-01-02T14:49:11+0000'::timestamptz),
  ('eng 1', 'everton', 'Everton', 'eng.1', '2026/27', '{"season": {"n": 18, "cf": 5.28, "ca": 5.33}, "home": {"n": 9, "cf": 5.56, "ca": 4.22}, "away": {"n": 9, "cf": 5.0, "ca": 6.44}, "recent10": {"n": 10, "cf": 5.6, "ca": 4.8}, "recent5": {"n": 5, "cf": 7.0, "ca": 3.6}}'::jsonb, 'espn-summary-last10-local snapshot-t15', '2027-01-01T19:49:00+0000'::timestamptz),
  ('eng 1', 'fulham', 'Fulham', 'eng.1', '2026/27', '{"season": {"n": 18, "cf": 4.89, "ca": 5.17}, "home": {"n": 9, "cf": 5.0, "ca": 4.78}, "away": {"n": 9, "cf": 4.78, "ca": 5.56}, "recent10": {"n": 10, "cf": 3.9, "ca": 5.9}, "recent5": {"n": 5, "cf": 3.8, "ca": 6.8}}'::jsonb, 'espn-summary-last10-local snapshot-t15', '2027-01-02T14:49:17+0000'::timestamptz),
  ('eng 1', 'hull city', 'Hull City', 'eng.1', '2026/27', '{"season": {"n": 18, "cf": 4.0, "ca": 6.67}, "home": {"n": 10, "cf": 4.2, "ca": 5.9}, "away": {"n": 8, "cf": 3.75, "ca": 7.62}, "recent10": {"n": 10, "cf": 4.1, "ca": 6.7}, "recent5": {"n": 5, "cf": 3.0, "ca": 9.0}}'::jsonb, 'espn-summary-last10-local snapshot-t15', '2027-01-02T14:49:20+0000'::timestamptz),
  ('eng 1', 'ipswich town', 'Ipswich Town', 'eng.1', '2026/27', '{"season": {"n": 18, "cf": 3.11, "ca": 5.56}, "home": {"n": 9, "cf": 2.56, "ca": 5.22}, "away": {"n": 9, "cf": 3.67, "ca": 5.89}, "recent10": {"n": 10, "cf": 3.3, "ca": 6.2}, "recent5": {"n": 5, "cf": 2.2, "ca": 6.0}}'::jsonb, 'espn-summary-last10-local snapshot-t15', '2027-01-02T14:49:05+0000'::timestamptz),
  ('eng 1', 'leeds united', 'Leeds United', 'eng.1', '2026/27', '{"season": {"n": 18, "cf": 4.56, "ca": 4.0}, "home": {"n": 8, "cf": 4.88, "ca": 3.38}, "away": {"n": 10, "cf": 4.3, "ca": 4.5}, "recent10": {"n": 10, "cf": 4.9, "ca": 3.8}, "recent5": {"n": 5, "cf": 4.6, "ca": 3.8}}'::jsonb, 'enriched match-info snapshot-t15', '2027-01-01T19:49:00+0000'::timestamptz),
  ('eng 1', 'liverpool', 'Liverpool', 'eng.1', '2026/27', '{"season": {"n": 18, "cf": 6.56, "ca": 4.39}, "home": {"n": 9, "cf": 7.22, "ca": 4.44}, "away": {"n": 9, "cf": 5.89, "ca": 4.33}, "recent10": {"n": 10, "cf": 8.0, "ca": 4.6}, "recent5": {"n": 5, "cf": 6.4, "ca": 5.2}}'::jsonb, 'espn-summary-last10-local snapshot-t15', '2027-01-02T14:49:14+0000'::timestamptz),
  ('eng 1', 'manchester united', 'Manchester United', 'eng.1', '2026/27', '{"season": {"n": 18, "cf": 5.78, "ca": 4.33}, "home": {"n": 9, "cf": 5.33, "ca": 4.11}, "away": {"n": 9, "cf": 6.22, "ca": 4.56}, "recent10": {"n": 10, "cf": 5.6, "ca": 4.9}, "recent5": {"n": 5, "cf": 5.6, "ca": 3.2}}'::jsonb, 'espn-summary-last10-local snapshot-t15', '2027-01-02T12:18:36+0000'::timestamptz),
  ('eng 1', 'nottingham forest', 'Nottingham Forest', 'eng.1', '2026/27', '{"season": {"n": 18, "cf": 4.11, "ca": 4.83}, "home": {"n": 8, "cf": 4.0, "ca": 4.5}, "away": {"n": 10, "cf": 4.2, "ca": 5.1}, "recent10": {"n": 10, "cf": 3.6, "ca": 5.3}, "recent5": {"n": 5, "cf": 4.4, "ca": 5.4}}'::jsonb, 'espn-summary-last10-local snapshot-t15', '2027-01-02T14:49:17+0000'::timestamptz),
  ('eng 1', 'sunderland', 'Sunderland', 'eng.1', '2026/27', '{"season": {"n": 18, "cf": 3.56, "ca": 5.33}, "home": {"n": 8, "cf": 3.88, "ca": 3.62}, "away": {"n": 10, "cf": 3.3, "ca": 6.7}, "recent10": {"n": 10, "cf": 3.0, "ca": 6.1}, "recent5": {"n": 5, "cf": 3.8, "ca": 6.4}}'::jsonb, 'espn-summary-last10-local snapshot-t15', '2027-01-02T14:49:20+0000'::timestamptz)
on conflict (league_key, team_key) do update set
  team = excluded.team,
  league = excluded.league,
  season = excluded.season,
  layers = excluded.layers,
  source = excluded.source,
  updated_at = excluded.updated_at;
