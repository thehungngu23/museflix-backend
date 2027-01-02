-- 019: referee_stats cho DataBooster.boost_context (02/01/2027).
-- avg_cards = diem the/tran (vang + 2*do). 22 trong tai co stats EPL
-- 2026/27; 8 dong prior mua truoc ghi ro season/source, khong gia danh
-- mua hien tai. RLS bat, khong policy: chi service_role doc/ghi.
create table if not exists public.referee_stats (
  league_key text not null,
  referee_key text not null,
  name text not null,
  league text,
  season text,
  n integer,
  matches integer,
  avg_cards double precision,
  avg_yellow double precision,
  avg_red double precision,
  avg_fouls double precision,
  source text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  primary key (league_key, referee_key)
);
alter table public.referee_stats enable row level security;

insert into public.referee_stats
  (league_key, referee_key, name, league, season, n, matches,
   avg_cards, avg_yellow, avg_red, avg_fouls, source)
values
  ('eng 1', 'andy madley', 'Andy Madley', 'eng.1', '2026/27', 12, 12, 4.25, 4.08, 0.0833, 24.5, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'chris kavanagh', 'Chris Kavanagh', 'eng.1', '2026/27', 12, 12, 4.5, 4.0, 0.25, 24.5, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'samuel barrott', 'Samuel Barrott', 'eng.1', '2026/27', 12, 12, 4.0, 3.83, 0.0833, 22.2, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'jarred gillett', 'Jarred Gillett', 'eng.1', '2026/27', 11, 11, 5.09, 5.09, 0.0, 23.9, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'darren england', 'Darren England', 'eng.1', '2026/27', 11, 11, 3.91, 3.91, 0.0, 21.5, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'michael oliver', 'Michael Oliver', 'eng.1', '2026/27', 11, 11, 3.64, 3.09, 0.2727, 22.2, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'john brooks', 'John Brooks', 'eng.1', '2026/27', 10, 10, 6.3, 5.3, 0.5, 23.3, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'stuart attwell', 'Stuart Attwell', 'eng.1', '2026/27', 10, 10, 5.6, 5.0, 0.3, 25.5, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'craig pawson', 'Craig Pawson', 'eng.1', '2026/27', 10, 10, 3.3, 2.9, 0.2, 22.2, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'peter bankes', 'Peter Bankes', 'eng.1', '2026/27', 9, 9, 5.33, 4.22, 0.5556, 21.7, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'paul tierney', 'Paul Tierney', 'eng.1', '2026/27', 9, 9, 3.89, 3.67, 0.1111, 25.0, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'robert jones', 'Robert Jones', 'eng.1', '2026/27', 9, 9, 3.67, 3.67, 0.0, 28.0, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'thomas bramall', 'Thomas Bramall', 'eng.1', '2026/27', 8, 8, 3.88, 3.38, 0.25, 19.9, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'simon hooper', 'Simon Hooper', 'eng.1', '2026/27', 7, 7, 5.86, 5.0, 0.4286, 23.1, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'tony harrington', 'Tony Harrington', 'eng.1', '2026/27', 7, 7, 4.57, 4.29, 0.1429, 22.4, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'farai hallam', 'Farai Hallam', 'eng.1', '2026/27', 6, 6, 4.33, 4.33, 0.0, 21.8, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'michael salisbury', 'Michael Salisbury', 'eng.1', '2026/27', 5, 5, 4.0, 4.0, 0.0, 24.2, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'tom kirk', 'Tom Kirk', 'eng.1', '2026/27', 3, 3, 5.67, 5.67, 0.0, 22.0, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'josh smith', 'Josh Smith', 'eng.1', '2026/27', 3, 3, 5.0, 4.33, 0.3333, 21.7, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'adam herczeg', 'Adam Herczeg', 'eng.1', '2026/27', 3, 3, 4.0, 4.0, 0.0, 20.0, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'lewis smith', 'Lewis Smith', 'eng.1', '2026/27', 2, 2, 4.0, 4.0, 0.0, 16.0, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'andrew kitchen', 'Andrew Kitchen', 'eng.1', '2026/27', 2, 2, 4.0, 4.0, 0.0, 23.0, 'Balonario Premier League referees 2026/27, updated 2027-01-02; 172 matches'),
  ('eng 1', 'anthony taylor', 'Anthony Taylor', 'eng.1', '2024/25-2025/26', 52, 52, 3.635, 3.327, 0.1538, null, 'football-data.co.uk EPL history in data/match_history.jsonl (prior, not current season)'),
  ('eng 1', 'tim robinson', 'Tim Robinson', 'eng.1', '2024/25-2025/26', 22, 22, 4.182, 3.909, 0.1364, null, 'football-data.co.uk EPL history in data/match_history.jsonl (prior, not current season)'),
  ('eng 1', 'darren bond', 'Darren Bond', 'eng.1', '2024/25-2025/26', 12, 12, 4.083, 3.917, 0.0833, null, 'football-data.co.uk EPL history in data/match_history.jsonl (prior, not current season)'),
  ('eng 1', 'matt donohue', 'Matt Donohue', 'eng.1', '2024/25-2025/26', 3, 3, 5.0, 5.0, 0.0, null, 'football-data.co.uk EPL history in data/match_history.jsonl (prior, not current season)'),
  ('eng 1', 'david webb', 'David Webb', 'eng.1', '2024/25-2025/26', 2, 2, 3.5, 3.5, 0.0, null, 'football-data.co.uk EPL history in data/match_history.jsonl (prior, not current season)'),
  ('eng 1', 'sam allison', 'Sam Allison', 'eng.1', '2023/24', 3, 3, 3.667, 3.667, 0.0, null, 'football-data.co.uk EPL history in data/match_history.jsonl (prior, not current season)'),
  ('eng 1', 'rebecca welch', 'Rebecca Welch', 'eng.1', '2023/24', 2, 2, 5.0, 4.0, 0.5, null, 'football-data.co.uk EPL history in data/match_history.jsonl (prior, not current season)'),
  ('eng 1', 'sunny singh gill', 'Sunny Singh Gill', 'eng.1', '2023/24', 1, 1, 5.0, 5.0, 0.0, null, 'football-data.co.uk EPL history in data/match_history.jsonl (prior, not current season)')
on conflict (league_key, referee_key) do update set
  name = excluded.name,
  league = excluded.league,
  season = excluded.season,
  n = excluded.n,
  matches = excluded.matches,
  avg_cards = excluded.avg_cards,
  avg_yellow = excluded.avg_yellow,
  avg_red = excluded.avg_red,
  avg_fouls = excluded.avg_fouls,
  source = excluded.source,
  updated_at = now();
