"""
GRIFFEY - produce site JSON from the ratings/games CSVs.

Outputs to docs/data/:
  - current_standings.json
  - teams_index.json
  - seasons_index.json
  - goat_rs.json         (top 50 end-of-regular-season ratings)
  - goat_ps.json         (top 50 end-of-postseason ratings)
  - champions.json       (per-year WS champion + runner-up with both RS and PS ratings)
  - teams/<slug>.json    (per-team season-by-season history)
  - seasons/<year>.json  (per-season snapshots + per-team standings)

MLB-specific design choices:
  - Two GOAT lists: regular season vs postseason. Reflects the fact that in baseball
    the playoff random-walk makes "best team that season" and "champion" two valid
    answers to "who was the GOAT".
  - Era-aware league assignment: Brewers AL 1969-1997, NL 1998+. Astros NL 1962-2012,
    AL 2013+. Mirrors DUNCAN's TEAM_CONFERENCE_HISTORY pattern.
  - Era-aware display names for same-market rebrands (Devil Rays -> Rays 2008,
    Indians -> Guardians 2022, Colt .45s -> Astros 1965, Florida Marlins -> Miami 2012).
"""

import json
import os
import re
from bisect import bisect_right
from datetime import datetime, timezone

import numpy as np
import pandas as pd

# Ensure docs/data subfolders exist
os.makedirs("docs/data/teams",   exist_ok=True)
os.makedirs("docs/data/seasons", exist_ok=True)


# =========================================================
# CONFIG: TEAM METADATA
# =========================================================

# Team -> league (CURRENT, i.e. modern view). Mirrors DUNCAN's TEAM_CONFERENCE pattern -
# used as the default when no season is given, e.g. for the team-index top-level field.
TEAM_LEAGUE = {
    # American League
    "Los Angeles Angels":     "AL",
    "Baltimore Orioles":      "AL",
    "Boston Red Sox":         "AL",
    "Chicago White Sox":      "AL",
    "Cleveland Guardians":    "AL",
    "Detroit Tigers":         "AL",
    "Houston Astros":         "AL",
    "Kansas City Royals":     "AL",
    "Minnesota Twins":        "AL",
    "New York Yankees":       "AL",
    "Oakland Athletics":      "AL",
    "Las Vegas Athletics":    "AL",
    "Seattle Mariners":       "AL",
    "Tampa Bay Rays":         "AL",
    "Texas Rangers":          "AL",
    "Toronto Blue Jays":      "AL",
    "Washington Senators":    "AL",   # Expansion 1961-1971 (defunct after 1971)
    # National League
    "Arizona Diamondbacks":   "NL",
    "Atlanta Braves":         "NL",
    "Chicago Cubs":           "NL",
    "Cincinnati Reds":        "NL",
    "Colorado Rockies":       "NL",
    "Los Angeles Dodgers":    "NL",
    "Miami Marlins":          "NL",
    "Milwaukee Brewers":      "NL",
    "New York Mets":          "NL",
    "Philadelphia Phillies":  "NL",
    "Pittsburgh Pirates":     "NL",
    "San Diego Padres":       "NL",
    "San Francisco Giants":   "NL",
    "St. Louis Cardinals":    "NL",
    "Washington Nationals":   "NL",
    # Historical (defunct or pre-relocation) - current era only
    "Kansas City Athletics":  "AL",
    "Milwaukee Braves":       "NL",
    "Seattle Pilots":         "AL",
    "Montreal Expos":         "NL",
}

# Era-aware league switches. Two teams have crossed leagues in our window:
#   - Brewers: AL 1969-1997 (originally Seattle Pilots), NL 1998+
#   - Astros: NL 1962-2012, AL 2013+
# Mirrors DUNCAN's TEAM_CONFERENCE_HISTORY pattern. Lookup is by season year.
TEAM_LEAGUE_HISTORY = {
    "Milwaukee Brewers": [(1970, 1997, "AL"), (1998, 9999, "NL")],
    "Houston Astros":    [(1962, 2012, "NL"), (2013, 9999, "AL")],
}

# Division assignment. MLB went from 2-division-per-league (1969-1993) to 3-division
# (1994+). Pre-1969 had no divisions (single league standings). Era-aware lookup.
# Format: team -> list of (start_year, end_year, division)
TEAM_DIVISION_HISTORY = {
    # AL East
    "Baltimore Orioles":     [(1969, 1993, "AL East"), (1994, 9999, "AL East")],
    "Boston Red Sox":        [(1969, 1993, "AL East"), (1994, 9999, "AL East")],
    "New York Yankees":      [(1969, 1993, "AL East"), (1994, 9999, "AL East")],
    "Tampa Bay Rays":        [(1998, 9999, "AL East")],
    "Toronto Blue Jays":     [(1977, 1993, "AL East"), (1994, 9999, "AL East")],
    # AL Central (formed 1994)
    "Chicago White Sox":     [(1969, 1993, "AL West"), (1994, 9999, "AL Central")],
    "Cleveland Guardians":   [(1969, 1993, "AL East"), (1994, 9999, "AL Central")],
    "Detroit Tigers":        [(1969, 1993, "AL East"), (1994, 9999, "AL Central")],
    "Kansas City Royals":    [(1969, 1993, "AL West"), (1994, 9999, "AL Central")],
    "Minnesota Twins":       [(1969, 1993, "AL West"), (1994, 9999, "AL Central")],
    # AL West
    "Houston Astros":        [(1969, 1993, "NL West"), (1994, 2012, "NL Central"), (2013, 9999, "AL West")],
    "Los Angeles Angels":    [(1969, 1993, "AL West"), (1994, 9999, "AL West")],
    "Oakland Athletics":     [(1969, 1993, "AL West"), (1994, 2024, "AL West")],
    "Las Vegas Athletics":   [(2025, 9999, "AL West")],
    "Seattle Mariners":      [(1977, 1993, "AL West"), (1994, 9999, "AL West")],
    "Texas Rangers":         [(1972, 1993, "AL West"), (1994, 9999, "AL West")],
    # NL East
    "Atlanta Braves":        [(1969, 1993, "NL West"), (1994, 9999, "NL East")],  # Braves were NL West until 1993
    "Miami Marlins":         [(1993, 9999, "NL East")],
    "New York Mets":         [(1969, 9999, "NL East")],
    "Philadelphia Phillies": [(1969, 9999, "NL East")],
    "Washington Nationals":  [(2005, 9999, "NL East")],
    # NL Central (formed 1994)
    "Chicago Cubs":          [(1969, 1993, "NL East"), (1994, 9999, "NL Central")],
    "Cincinnati Reds":       [(1969, 1993, "NL West"), (1994, 9999, "NL Central")],
    "Milwaukee Brewers":     [(1970, 1971, "AL West"), (1972, 1993, "AL East"), (1994, 1997, "AL Central"), (1998, 9999, "NL Central")],
    "Pittsburgh Pirates":    [(1969, 1993, "NL East"), (1994, 9999, "NL Central")],
    "St. Louis Cardinals":   [(1969, 1993, "NL East"), (1994, 9999, "NL Central")],
    # NL West
    "Arizona Diamondbacks":  [(1998, 9999, "NL West")],
    "Colorado Rockies":      [(1993, 9999, "NL West")],
    "Los Angeles Dodgers":   [(1969, 9999, "NL West")],
    "San Diego Padres":      [(1969, 9999, "NL West")],
    "San Francisco Giants":  [(1969, 9999, "NL West")],
    # Defunct / pre-relocation franchises within our window
    "Kansas City Athletics": [(1961, 1967, "(pre-1969 AL)")],
    "Milwaukee Braves":      [(1961, 1965, "(pre-1969 NL)")],
    "Seattle Pilots":        [(1969, 1969, "AL West")],
    "Montreal Expos":        [(1969, 1993, "NL East"), (1994, 2004, "NL East")],
    "Washington Senators":   [(1969, 1971, "AL East")],  # Expansion Senators 1961-1971; divisions only existed 1969-1971
}


# Era-aware display names. Same-market rebrands collapse to canonical current name in
# the data layer; this dict gives back the era-appropriate label for display.
GRIFFEY_TEAM_DISPLAY_HISTORY = {
    "Cleveland Guardians":  [(1961, 2021, "Cleveland Indians"), (2022, 9999, "Cleveland Guardians")],
    "Tampa Bay Rays":       [(1998, 2007, "Tampa Bay Devil Rays"), (2008, 9999, "Tampa Bay Rays")],
    "Houston Astros":       [(1962, 1964, "Houston Colt .45s"), (1965, 9999, "Houston Astros")],
    "Miami Marlins":        [(1993, 2011, "Florida Marlins"), (2012, 9999, "Miami Marlins")],
    "Las Vegas Athletics":  [(2025, 2027, "Athletics"), (2028, 9999, "Las Vegas Athletics")],
}


def display_name(canonical, season):
    """Era-appropriate display name for the given canonical team and season."""
    history = GRIFFEY_TEAM_DISPLAY_HISTORY.get(canonical)
    if not history:
        return canonical
    s = int(season)
    for start, end, name in history:
        if start <= s <= end:
            return name
    return canonical


def current_display_name(canonical):
    history = GRIFFEY_TEAM_DISPLAY_HISTORY.get(canonical)
    if not history:
        return canonical
    return history[-1][2]


def historical_display_names(canonical):
    """Prior display names (most recent first), excluding the current name.
    Used to render '(formerly X / Y)' hints in the Team Summary dropdown.
    Matches DUNCAN's pattern."""
    history = GRIFFEY_TEAM_DISPLAY_HISTORY.get(canonical)
    if not history:
        return []
    current = history[-1][2]
    seen = {current}
    out = []
    for _, _, name in reversed(history[:-1]):
        if name not in seen:
            out.append(name)
            seen.add(name)
    return out


def league(team, season=None):
    """Era-aware league lookup. Pass season for historical accuracy."""
    if season is not None:
        history = TEAM_LEAGUE_HISTORY.get(team)
        if history:
            s = int(season)
            for start, end, lg in history:
                if start <= s <= end:
                    return lg
    return TEAM_LEAGUE.get(team, "Other")


def division(team, season=None):
    """Era-aware division lookup. Pre-1969 has no divisions; returns the league name."""
    if season is None or season >= 2030:
        season = 2025
    s = int(season)
    if s < 1969:
        return league(team, s)  # pre-divisional era
    history = TEAM_DIVISION_HISTORY.get(team)
    if history:
        for start, end, d in history:
            if start <= s <= end:
                return d
    return "Other"


# =========================================================
# HELPERS
# =========================================================

def clean(val):
    if pd.isna(val):
        return ""
    return str(val)


# Title-odds caches are populated later by the LR block but referenced via
# _od_fields() in lookups that fire earlier in the file (e.g. pre_ws_lookup).
# Start empty so early callers harmlessly get None until the LR block fills
# them in; per-team output blocks run after the LR block, so production
# values flow through.
_title_odds_cache = {}        # (ranking_id, team) -> float
_title_odds_rank_cache = {}   # ranking_id -> {team: rank}
_po_odds_cache = {}           # (ranking_id, team) -> postseason odds (float)
_po_odds_rank_cache = {}      # ranking_id -> {team: rank}
_proj_cache = {}              # (ranking_id, team) -> Proj Record fields

def _title_odds_val(ranking_id, team):
    if ranking_id is None or team is None:
        return None
    return _title_odds_cache.get((int(ranking_id), team))

def _title_odds_rk(ranking_id, team):
    if ranking_id is None or team is None:
        return None
    rm = _title_odds_rank_cache.get(int(ranking_id))
    return rm.get(team) if rm else None


def _od_fields(r):
    """Return rating_o / rating_d / rank_o / rank_d + park_factor /
    park_factor_rank + title_odds / title_odds_rank safely from a row.
    Returns None for missing values so downstream consumers render '-'
    rather than '0'. MLB labels rating_o / rating_d as BAT / PIT in the
    UI but the underlying keys stay rating_o / rating_d for fleet-wide
    UI helper compatibility. park_factor is in raw run units (positive
    = hitter's park, negative = pitcher's park). title_odds is a
    probability (0-1) that the team wins the WS, conditional on the
    snapshot's bracket state; null for teams already eliminated."""
    rid = int(r['ranking_id']) if 'ranking_id' in r and not pd.isna(r['ranking_id']) else None
    team_name = r['name'] if 'name' in r else None
    odds = _title_odds_val(rid, team_name) if rid is not None and team_name else None
    odds_rank = _title_odds_rk(rid, team_name) if rid is not None and team_name else None
    return {
        'rating_o':         round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
        'rating_d':         round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
        'rank_o':           int(r['rank_o']) if 'rank_o' in r and not pd.isna(r['rank_o']) else None,
        'rank_d':           int(r['rank_d']) if 'rank_d' in r and not pd.isna(r['rank_d']) else None,
        'park_factor':      round(float(r['park_factor']), 3) if 'park_factor' in r and not pd.isna(r['park_factor']) else None,
        'park_factor_rank': int(r['park_factor_rank']) if 'park_factor_rank' in r and not pd.isna(r['park_factor_rank']) else None,
        'title_odds':       round(float(odds), 4) if odds is not None else None,
        'title_odds_rank':  int(odds_rank) if odds_rank is not None else None,
        **_po_and_proj(rid, team_name),
    }


def _po_and_proj(rid, team):
    """Postseason odds + rank (Postseason / Title Odds) and, while the
    regular season is going, the Proj Record fields."""
    if rid is None or team is None:
        return {}
    po = _po_odds_cache.get((rid, team))
    rm = _po_odds_rank_cache.get(rid) or {}
    return {'playoff_odds': round(po, 4) if po is not None else None,
            'playoff_odds_rank': rm.get(team), **_proj_cache.get((rid, team), {})}


def slug(name):
    """URL-safe slug from team name."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


# all_mlb_games.csv bakes the canonical franchise name into the per-team
# result string (e.g. "W 5-3 vs. Cleveland Guardians" for a 2007 game when
# Cleveland was still the Indians). Rewrite the opponent portion with the
# era-appropriate display name so historical Team Summary / Standings views
# show the franchise's contemporary name. Mirrors DUNCAN's helper.
_LAST_MATCH_RE = re.compile(r"^([WL])\s+(\d+-\d+)\s+(vs\.?|@)\s+(.+)$")

def era_aware_last_match(raw, season):
    if not raw:
        return raw
    m = _LAST_MATCH_RE.match(str(raw))
    if not m:
        return raw
    letter, score, venue, opponent = m.groups()
    return f"{letter} {score} {venue} {display_name(opponent.strip(), season)}"


def combine_doubleheader(results):
    """Collapse a team's game(s) on a single date into one display string, in true
    game order (caller must pass `results` already sorted by Retrosheet gid game-number,
    NOT raw file order -- doubleheader rows aren't guaranteed to arrive game-1-first).
    A lone game passes through unchanged; a doubleheader (2 games, same date_game)
    labels each leg 'G1'/'G2' explicitly rather than relying on position alone --
    same opponent/venue collapses to one clause, a split doubleheader (rare,
    different opponents) falls back to labeling both full lines."""
    results = [r for r in results if r]
    if len(results) <= 1:
        return results[0] if results else ""
    matches = [_LAST_MATCH_RE.match(r) for r in results]
    if all(matches) and len({(m.group(3), m.group(4)) for m in matches}) == 1:
        games = ", ".join(f"G{i+1}: {m.group(1)} {m.group(2)}" for i, m in enumerate(matches))
        venue, opponent = matches[0].group(3), matches[0].group(4)
        return f"{games} {venue} {opponent}"
    return " / ".join(f"G{i+1}: {r}" for i, r in enumerate(results))


# =========================================================
# DATA LOAD
# =========================================================

print("Reading ratings + games...")
ratings = pd.read_csv("griffey_ratings.csv.gz")
ratings["ranking_date"] = pd.to_datetime(ratings["ranking_date"])
ratings["season"] = ratings["season"].astype(int)

games = pd.read_csv("all_mlb_games.csv", low_memory=False)
games["date_game"] = pd.to_datetime(games["date_game"])
games["season"] = games["season"].astype(int)
games = games[games["season"] >= 1961].copy()
if "gametype" not in games.columns:
    games["gametype"] = "regular"
games["gametype"] = games["gametype"].fillna("regular").astype(str).str.lower()

# Refuse to build from stale ratings. The ratings file isn't in git (it comes
# from the ratings engine, cached in Actions), so a run on a machine with an old
# copy would publish old ratings: on 2026-10-02 a local run cut 2026 off at July 8.
_last_game = pd.to_datetime(games.loc[games["home_pts"].notna(), "date_game"]).max()
_last_rating = pd.to_datetime(ratings["ranking_date"]).max()
if _last_game - _last_rating > pd.Timedelta(days=3):
    raise SystemExit(f"Ratings end {_last_rating.date()} but games run through {_last_game.date()}: "
                     f"the ratings file is stale. Run the ratings engine first.")
games["is_playoff_game_flag"] = games["gametype"] != "regular"

print(f"  Ratings: {len(ratings):,} rows, {ratings['season'].min()}-{ratings['season'].max()}")
print(f"  Games:   {len(games):,} rows, {games['season'].min()}-{games['season'].max()}")


# =========================================================
# REGULAR-SEASON END DETECTION (per season)
# =========================================================
# Approach mirrors DUNCAN's mode-with-window robust detection (fixed 2026-05-22 after
# the Boston-Marathon-cancellation bug). For each season, find the most common date
# where teams complete their threshold-th game, then take the latest date within +/-2
# days of that mode. This is robust to one-off cancellations/postponements.

# Per-season RS game count (matches griffey.py)
REGULAR_SEASON_GAMES = {
    **{y: 162 for y in range(1961, 2030)},
    1972: 156, 1981: 108, 1994: 113, 1995: 144, 2020: 60,
}


def _rs_end_date(season_games_df, threshold):
    home = season_games_df[["date_game", "home_team_name"]].rename(columns={"home_team_name": "team"})
    away = season_games_df[["date_game", "visitor_team_name"]].rename(columns={"visitor_team_name": "team"})
    g = pd.concat([home, away]).sort_values("date_game")
    g["team_game_num"] = g.groupby("team").cumcount() + 1
    totals = g.groupby("team")["team_game_num"].max()
    reached = totals[totals >= threshold].index
    if not len(reached):
        return None
    thresh_dates = (
        g[(g["team_game_num"] == threshold) & (g["team"].isin(reached))]
        .groupby("team")["date_game"].first()
    )
    mode_date = thresh_dates.mode().iloc[0]
    delta = pd.Timedelta(days=2)
    in_window = thresh_dates[(thresh_dates >= mode_date - delta) & (thresh_dates <= mode_date + delta)]
    return in_window.max()


print("\nComputing per-season RS end dates...")
# Definitive RS end = the latest date of any 'regular' game in the season.
# Falls back to the mode-with-window heuristic for any season missing gametype
# attribution (shouldn't happen post-2026-05-23 but keeps the path robust for
# historical CSVs).
rs_end_by_season = {}
rs_games = games[~games["is_playoff_game_flag"]]
for s, sub in rs_games.groupby("season"):
    # Only call a season's RS "ended" once a majority of teams have hit the
    # full RS game count. Otherwise (in-progress season), the latest date is
    # just today, and we shouldn't flag today's snapshot as "End of regular
    # season". Confirmed-complete seasons either have postseason games already
    # logged or have enough teams finished.
    th = REGULAR_SEASON_GAMES.get(int(s), 162)
    home = sub[["date_game", "home_team_name"]].rename(columns={"home_team_name": "team"})
    away = sub[["date_game", "visitor_team_name"]].rename(columns={"visitor_team_name": "team"})
    g = pd.concat([home, away])
    team_totals = g.groupby("team").size()
    n_teams_done = int((team_totals >= th).sum())
    has_ps = ((games["season"] == s) & games["is_playoff_game_flag"]).any()
    if has_ps or n_teams_done >= 15:  # >= ~half of MLB
        rs_end_by_season[int(s)] = sub["date_game"].max()
for s, sub in games.groupby("season"):
    if int(s) in rs_end_by_season:
        continue
    th = REGULAR_SEASON_GAMES.get(int(s), 162)
    d = _rs_end_date(sub, th)
    if d is not None:
        rs_end_by_season[int(s)] = d
print(f"  {len(rs_end_by_season)} seasons detected.")
print("  Sample (last 5):")
for s in sorted(rs_end_by_season)[-5:]:
    print(f"    {s}: {rs_end_by_season[s].date()}")


# =========================================================
# FLAG RS-end and PS-end ON SNAPSHOTS
# =========================================================
# For each season, find:
#   - rs_end snapshot = latest snapshot with ranking_date <= rs_end_by_season[season]
#   - ps_end snapshot = latest snapshot in that season

ratings["is_rs_end"] = 0
ratings["is_ps_end"] = 0
ratings["is_playoff_snapshot"] = 0  # any snapshot AFTER rs_end

for s, rs_end in rs_end_by_season.items():
    season_mask = ratings["season"] == s
    season_subset = ratings[season_mask]
    if season_subset.empty:
        continue

    # RS-end snapshot: highest ranking_id with ranking_date <= rs_end
    rs_candidates = season_subset[season_subset["ranking_date"] <= rs_end]
    if not rs_candidates.empty:
        rs_end_id = rs_candidates["ranking_id"].max()
        ratings.loc[season_mask & (ratings["ranking_id"] == rs_end_id), "is_rs_end"] = 1

    # PS-end snapshot: latest snapshot in season
    ps_end_id = season_subset["ranking_id"].max()
    ratings.loc[season_mask & (ratings["ranking_id"] == ps_end_id), "is_ps_end"] = 1

    # Mark playoff snapshots (ranking_date > rs_end)
    ratings.loc[season_mask & (ratings["ranking_date"] > rs_end), "is_playoff_snapshot"] = 1

print(f"\nTagged snapshots:")
print(f"  RS-end markers: {(ratings['is_rs_end']==1).sum():,} rows (one per team per season)")
print(f"  PS-end markers: {(ratings['is_ps_end']==1).sum():,} rows")
print(f"  Playoff snaps:  {(ratings['is_playoff_snapshot']==1).sum():,} rows")


# =========================================================
# PER-TEAM SEASON RECORDS (RS + PS W-L from raw games)
# =========================================================
# Compute each team's regular-season W-L and postseason W-L. Games whose date <= rs_end
# count as regular season; games after count as postseason.

print("\nComputing per-team season records...")
def team_game_view(games_df):
    """One row per team per game, with W/L flag + result string from that team's
    perspective. Used both for end-of-season totals and per-snapshot rolling records."""
    home = games_df[["gid", "season", "date_game", "home_team_name", "home_win", "is_tie", "home_result", "is_playoff_game_flag"]].rename(
        columns={"home_team_name": "team", "home_win": "won", "home_result": "result"})
    away = games_df[["gid", "season", "date_game", "visitor_team_name", "visitor_win", "is_tie", "visitor_result", "is_playoff_game_flag"]].rename(
        columns={"visitor_team_name": "team", "visitor_win": "won", "visitor_result": "result"})
    return pd.concat([home, away], ignore_index=True)

team_games = team_game_view(games)
team_games["is_playoff_game"] = team_games["is_playoff_game_flag"]

records = (
    team_games.groupby(["season", "team", "is_playoff_game"])
    .agg(W=("won", "sum"), G=("won", "size"))
    .reset_index()
)
records["L"] = records["G"] - records["W"]
rec_pivot = records.pivot_table(
    index=["season", "team"],
    columns="is_playoff_game",
    values=["W", "L"],
    fill_value=0,
).reset_index()
rec_pivot.columns = ["season", "team", "rs_L", "ps_L", "rs_W", "ps_W"]
rec_pivot["rs_record"] = rec_pivot["rs_W"].astype(int).astype(str) + "-" + rec_pivot["rs_L"].astype(int).astype(str)
rec_pivot["ps_record"] = rec_pivot.apply(
    lambda r: f"{int(r['ps_W'])}-{int(r['ps_L'])}" if (r["ps_W"] + r["ps_L"]) > 0 else "",
    axis=1,
)
rec_lookup = {(int(r["season"]), r["team"]): r for _, r in rec_pivot.iterrows()}
print(f"  {len(rec_pivot):,} (season, team) records computed.")


# =========================================================
# PER-SNAPSHOT ROLLING RECORDS + LAST MATCH
# =========================================================
# For each (team, snapshot_date), compute the team's cumulative regular-season W-L,
# playoff W-L, last completed game result, and last match date. Used to populate the
# Standings tab with W-L, Last Game, Date columns (fleet convention).

print("\nComputing per-snapshot rolling records + last-match lookups...")
# Retrosheet gid convention: trailing digit is the game number (0 = only game that
# day, 1/2 = game 1/game 2 of a doubleheader). Sort on it explicitly rather than
# trusting row order in all_mlb_games.csv -- doubleheader rows aren't guaranteed to
# arrive in game order (e.g. BOS20260717 had game 2 ahead of game 1 in the source).
team_games["_game_num"] = team_games["gid"].str[-1].astype(int)
team_games_sorted = team_games.sort_values(["team", "season", "date_game", "_game_num"]).copy()
team_games_sorted["rs_w_inc"] = (~team_games_sorted["is_playoff_game"] & (team_games_sorted["won"] == 1)).astype(int)
team_games_sorted["rs_l_inc"] = (~team_games_sorted["is_playoff_game"] & (team_games_sorted["won"] == 0)).astype(int)
team_games_sorted["ps_w_inc"] = ( team_games_sorted["is_playoff_game"] & (team_games_sorted["won"] == 1)).astype(int)
team_games_sorted["ps_l_inc"] = ( team_games_sorted["is_playoff_game"] & (team_games_sorted["won"] == 0)).astype(int)
for col in ["rs_w", "rs_l", "ps_w", "ps_l"]:
    team_games_sorted[f"cum_{col}"] = (
        team_games_sorted.groupby(["team", "season"])[f"{col}_inc"].cumsum().astype(int)
    )

# We'll do an asof-merge for each team. Result: per (team, snapshot_date), the cumulative
# record as of the latest game ON OR BEFORE that date in that season.
unique_snaps = ratings[["season", "name", "ranking_date"]].drop_duplicates().copy()
unique_snaps = unique_snaps.rename(columns={"name": "team", "ranking_date": "date_game"})
unique_snaps_sorted = unique_snaps.sort_values("date_game").reset_index(drop=True)

# Ratings snapshot to one team-date (grouped_date_id groups a doubleheader's two games
# into a single rating update), so collapse team_games_sorted the same way here: era-map
# each individual game's result first, then combine same-date games into one display
# string before the asof merge. Otherwise a doubleheader's first game silently
# disappears from "Last Game" (only whichever row the asof-tie happened to pick survives).
team_games_sorted["result_display"] = team_games_sorted.apply(
    lambda r: era_aware_last_match(r["result"] if isinstance(r["result"], str) else "", int(r["season"])),
    axis=1,
)
team_games_for_merge = (
    team_games_sorted
    .sort_values(["team", "season", "date_game", "_game_num"])
    .groupby(["team", "season", "date_game"], as_index=False)
    .agg(
        result=("result_display", lambda s: combine_doubleheader(list(s))),
        cum_rs_w=("cum_rs_w", "last"),
        cum_rs_l=("cum_rs_l", "last"),
        cum_ps_w=("cum_ps_w", "last"),
        cum_ps_l=("cum_ps_l", "last"),
    )
)
# Preserve the actual game date through merge_asof (the merge's join column 'date_game'
# becomes the snapshot date on the output side, so without this we'd lose the team's
# actual last-played date).
team_games_for_merge["actual_game_date"] = team_games_for_merge["date_game"]
team_games_for_merge = team_games_for_merge.sort_values("date_game").reset_index(drop=True)

snap_records = pd.merge_asof(
    unique_snaps_sorted, team_games_for_merge,
    on="date_game", by=["team", "season"],
    direction="backward",  # latest game <= snapshot date
)

snap_records["rs_record"] = (
    snap_records["cum_rs_w"].fillna(0).astype(int).astype(str)
    + "-" + snap_records["cum_rs_l"].fillna(0).astype(int).astype(str)
)
snap_records["ps_record"] = snap_records.apply(
    lambda r: f"{int(r['cum_ps_w'])}-{int(r['cum_ps_l'])}"
              if (pd.notna(r["cum_ps_w"]) and (r["cum_ps_w"] + r["cum_ps_l"]) > 0) else "",
    axis=1,
)
snap_records["last_match"] = snap_records["result"].fillna("")
snap_records["last_match_date"] = snap_records["actual_game_date"].dt.strftime("%Y-%m-%d").fillna("")

# Index for fast lookup: (season, team, ranking_date) -> dict
snap_records["key_date"] = snap_records["date_game"]
snap_record_lookup = {
    (int(r["season"]), r["team"], r["key_date"]): {
        "rs_record":       r["rs_record"],
        "ps_record":       r["ps_record"],
        "last_match":      r["last_match"],
        "last_match_date": r["last_match_date"],
    }
    for _, r in snap_records.iterrows()
}
print(f"  {len(snap_record_lookup):,} (season, team, snapshot) lookups built.")


# =========================================================
# WORLD SERIES CHAMPION + RUNNER-UP DETECTION
# =========================================================
# Find each season's WS champion (and runner-up) structurally: the World Series is the
# only postseason round between an AL team and an NL team (every earlier round stays
# within a league), so the WS is the cross-league pair, and whichever of them won 4
# games is the champion. Handles all eras from 1961 (no LCS) through current
# (WC/LDS/LCS/WS). "The last pair to play" is NOT enough: between the LCS clincher
# and WS Game 1 the last pair is an LCS pair with 4 wins (2026: the Rays were crowned
# after beating Cleveland in the ALCS).

print("\nDetecting World Series champion + runner-up per season...")
ws_results = {}  # season -> {'champion': team, 'runner_up': team, 'series': '4-1'}
for s, rs_end in rs_end_by_season.items():
    s = int(s)
    season_post = games[(games["season"] == s) & (games["date_game"] > rs_end)].copy()
    # World Series games only: AL vs NL.
    season_post = season_post[[league(h, s) != league(v, s) for h, v in
                               zip(season_post["home_team_name"], season_post["visitor_team_name"])]]
    if season_post.empty:
        continue  # no WS game played yet
    last_dt = season_post["date_game"].max()
    # All games between those two teams in the postseason = the WS games
    last_games = season_post[season_post["date_game"] == last_dt]
    if last_games.empty:
        continue
    pair = (last_games.iloc[0]["home_team_name"], last_games.iloc[0]["visitor_team_name"])
    # Now find all PS games where these two teams played each other
    ws_games = season_post[
        ((season_post["home_team_name"] == pair[0]) & (season_post["visitor_team_name"] == pair[1])) |
        ((season_post["home_team_name"] == pair[1]) & (season_post["visitor_team_name"] == pair[0]))
    ]
    a_wins = (
        ((ws_games["home_team_name"] == pair[0]) & (ws_games["home_pts"] > ws_games["visitor_pts"])) |
        ((ws_games["visitor_team_name"] == pair[0]) & (ws_games["visitor_pts"] > ws_games["home_pts"]))
    ).sum()
    b_wins = len(ws_games) - a_wins
    if a_wins >= 4:
        champ, ru = pair[0], pair[1]
        series = f"{a_wins}-{b_wins}"
    elif b_wins >= 4:
        champ, ru = pair[1], pair[0]
        series = f"{b_wins}-{a_wins}"
    else:
        # Series incomplete (e.g., 1994 strike or in-progress current year)
        continue
    # Clinching game score (from champion's POV).
    clincher = ws_games.sort_values("date_game").iloc[-1]
    if clincher["home_team_name"] == champ:
        final_score = f"{int(clincher['home_pts'])}-{int(clincher['visitor_pts'])}"
    else:
        final_score = f"{int(clincher['visitor_pts'])}-{int(clincher['home_pts'])}"
    # Game 1 of the WS = the EARLIEST date in ws_games (the LDS/LCS games
    # already filtered out by the same-pair intersection above).
    ws_g1_dt = ws_games["date_game"].min()
    ws_results[s] = {
        "champion": champ, "runner_up": ru,
        "series": series, "final_score": final_score,
        "ws_g1_date": ws_g1_dt,
    }

print(f"  WS detected: {len(ws_results)} seasons.")

# "End of playoffs" only once the World Series is decided (or a season with no
# postseason at all: 1994). The flag above marks the latest snapshot, which
# mid-postseason is just the latest day (2026 showed "End of playoffs" after
# the Wild Card Series). SAKIC gates its PS-end the same way.
from playoff_sim import NO_POSTSEASON as _NO_PS
_ps_unfinished = [int(s) for s in rs_end_by_season if int(s) not in ws_results and int(s) not in _NO_PS]
ratings.loc[ratings["season"].isin(_ps_unfinished), "is_ps_end"] = 0
print(f"  PS-end held back for postseasons still going: {_ps_unfinished or 'none'}")


# =========================================================
# PRE-WORLD-SERIES SNAPSHOT LOOKUP
# =========================================================
# For each season's WS, find the latest rating snapshot STRICTLY BEFORE
# WS Game 1 for both the champion and runner-up. Used in the Lists
# sub-view (matchup quality / closeness / blowouts / upsets) so the
# "going-in" framing isn't contaminated by the WS result itself.
# Mirrors DUNCAN's _build_pre_finals_lookup() / DILLON's week-103 pattern.

print("\nComputing pre-WS snapshots (rating + PS W-L going into Game 1)...")

# Cumulative PS W-L going into WS Game 1: walk team_games_sorted for each
# (season, team), take the cum_ps_w/cum_ps_l of the LAST PS game strictly
# before WS Game 1 (so LDS + LCS records only). If they had no PS games
# before WS (1961-1968 pre-LCS era), record is "0-0".
def _pre_ws_ps_record(team, season, g1_dt):
    sub = team_games_sorted[
        (team_games_sorted["team"] == team)
        & (team_games_sorted["season"] == season)
        & (team_games_sorted["is_playoff_game"])
        & (team_games_sorted["date_game"] < g1_dt)
    ]
    if sub.empty:
        return "0-0"
    last = sub.iloc[-1]
    return f"{int(last['cum_ps_w'])}-{int(last['cum_ps_l'])}"


_pre_ws_lookup = {}  # (team, season) -> {rating, rank, ps_record}
for s, info in ws_results.items():
    g1 = info["ws_g1_date"]
    for team in (info["champion"], info["runner_up"]):
        season_team_rows = ratings[
            (ratings["season"] == s)
            & (ratings["name"] == team)
            & (ratings["ranking_date"] < g1)
        ]
        if season_team_rows.empty:
            continue
        # Latest ranking_id strictly before WS Game 1 for this (season, team).
        pre_id = int(season_team_rows["ranking_id"].max())
        snap_rows = ratings[
            (ratings["season"] == s)
            & (ratings["name"] == team)
            & (ratings["ranking_id"] == pre_id)
        ]
        if snap_rows.empty:
            continue
        r = snap_rows.iloc[0]
        _pre_ws_lookup[(team, int(s))] = {
            "rating":    round(float(r["rating"]), 3),
            "rank":      int(r["rank"]),
            "ps_record": _pre_ws_ps_record(team, int(s), g1),
            **_od_fields(r),
        }

print(f"  Pre-WS snapshots computed for {len(set(s for (_, s) in _pre_ws_lookup))} seasons "
      f"({len(_pre_ws_lookup)} team-entries).")


def pre_ws_fields(name, season):
    """Return the pre-WS rating/rank/PS-record block, or empty if missing."""
    p = _pre_ws_lookup.get((name, int(season)))
    if p is None:
        return {}
    return {
        "rating_pre":    p["rating"],
        "rank_pre":      p["rank"],
        "rating_o_pre": p.get("rating_o"),
        "rating_d_pre": p.get("rating_d"),
        "rank_o_pre":   p.get("rank_o"),
        "rank_d_pre":   p.get("rank_d"),
        "ps_record_pre": p["ps_record"],
    }


# =========================================================
# TITLE ODDS (season + postseason Monte Carlo, playoff_sim.py)
# =========================================================
# Replaced the leave-one-season-out logistic model 2026-09-26 (ported from
# LOBO/DUNCAN). Every snapshot simulates the rest of the regular season,
# qualifies and seeds each league under that season's format, and plays the
# bracket; played games are fixed. Seasons are cached by fingerprint in
# title_odds_cache/ (Actions cache), so a daily run recomputes only what changed.
print("\nComputing title odds (season + postseason Monte Carlo)...")
import playoff_sim
from griffey import _team_league

_DIV = pd.read_csv("mlb_divisions.csv")
_DIV_BY = {(int(r.season), r.team): r.division for r in _DIV.itertuples()}
_DIV_LAST = int(_DIV["season"].max())


def _div_of(team, season):
    return _DIV_BY.get((min(int(season), _DIV_LAST), team), "none")


_sim_games = games.rename(columns={"date_game": "date", "home_team_name": "home",
                                   "visitor_team_name": "away"})
_sim_games = _sim_games[["season", "date", "home", "away", "home_pts", "visitor_pts", "gametype",
                         "is_neutral"]].copy()
_cur_season = int(_sim_games["season"].max())
_schedule = None
if os.path.exists("mlb_schedule.csv"):
    _schedule = pd.read_csv("mlb_schedule.csv").rename(
        columns={"date_game": "date", "home_team_name": "home", "visitor_team_name": "away"})
    # Explicit: once the regular season ends the file is header-only, and
    # parse_dates leaves an empty column as object dtype (no .dt).
    _schedule["date"] = pd.to_datetime(_schedule["date"])
    _dm_schedule = _schedule.copy()          # Daily Matchups: postseason games too
    # The sim's remaining schedule is the regular season only (the file also
    # lists scheduled postseason games for Daily Matchups).
    if "gametype" in _schedule.columns:
        _schedule = _schedule[_schedule["gametype"] == "regular"]
    _schedule = _schedule[_schedule["date"].dt.year == _cur_season][["date", "home", "away"]]
_sim_ratings = ratings[["season", "ranking_date", "name", "rating"]].rename(columns={"ranking_date": "date"})
_playoff_odds, _brackets = playoff_sim.compute_cached(
    _sim_games, _sim_ratings, _team_league, _div_of, _cur_season, _schedule)
_rid_by_date = ratings.drop_duplicates("ranking_date").set_index("ranking_date")["ranking_id"].to_dict()
_playoff_odds["ranking_id"] = _playoff_odds["date"].map(_rid_by_date)
# Only non-zero odds are cached: eliminated teams render '-'.
_title_odds_cache.clear()
for rid, team, p in _playoff_odds[["ranking_id", "team", "champ"]].itertuples(index=False):
    if p > 0 and not pd.isna(rid):
        _title_odds_cache[(int(rid), team)] = float(p)

# Per-snapshot rank (1 = highest odds). Reuse the cache initialized earlier.
_pairs_by_rid = {}
for (rid, team), odds in _title_odds_cache.items():
    if odds is None or odds <= 0:
        continue
    _pairs_by_rid.setdefault(rid, []).append((team, odds))
for rid, pairs in _pairs_by_rid.items():
    pairs.sort(key=lambda x: -x[1])
    rank_map = {}
    prev_odds = None
    prev_rank = 0
    for i, (team, odds) in enumerate(pairs, start=1):
        if odds != prev_odds:
            prev_rank = i
            prev_odds = odds
        rank_map[team] = prev_rank
    _title_odds_rank_cache[rid] = rank_map

print(f"  Title odds cached for {len(_title_odds_cache):,} (snapshot, team) pairs "
      f"across {len(_title_odds_rank_cache):,} snapshots.")

# Postseason odds (share of sims making the postseason) + per-snapshot rank,
# and the Proj Record percentiles while the regular season is going.
for rid, team, p in _playoff_odds[["ranking_id", "team", "playoffs"]].itertuples(index=False):
    if p > 0 and not pd.isna(rid):
        _po_odds_cache[(int(rid), team)] = float(p)
for rid, pairs in pd.Series(_po_odds_cache, dtype=float).groupby(level=0):
    rank_map, prev, prev_rank = {}, None, 0
    for i, ((_, team), v) in enumerate(pairs.sort_values(ascending=False).items(), start=1):
        if v != prev:
            prev_rank, prev = i, v
        rank_map[team] = prev_rank
    _po_odds_rank_cache[int(rid)] = rank_map
if "proj_mid" in _playoff_odds.columns:
    for rid, team, a, b, c, gms in _playoff_odds[["ranking_id", "team", "proj_lo", "proj_mid", "proj_hi",
                                                   "proj_games"]].itertuples(index=False):
        if not pd.isna(b) and not pd.isna(rid):
            _proj_cache[(int(rid), team)] = {"proj": [int(a), int(b), int(c)], "proj_games": int(gms)}


# =========================================================
# DIVISION WINNERS (per season, per team)
# =========================================================
# Divisions exist 1969+ in MLB. Pre-1969 had single league standings (no divisions).
# Division winner = team with best regular-season W-L pct in its division. Approximates
# the official outcome closely enough for badge purposes; rare tie-breaker games not
# resolved here.

print("\nComputing division winners...")
# 1994: players' strike on Aug 12 cancelled the rest of the season and the
# postseason. MLB officially recognized no division titles, no pennants, no WS.
NO_TITLES_SEASONS = {1994}
# Only award division titles for COMPLETED seasons. rs_end_by_season is keyed
# on seasons whose regular season has actually wrapped (>=15 teams hit 162 OR
# postseason games are logged) per the gate we added 2026-05-23.
COMPLETED_SEASONS = set(rs_end_by_season.keys())


def _resolve_division_tie(season, tied_teams, rs_games_for_season):
    """MLB tiebreaker cascade: head-to-head, then intra-division pct, then
    league-wide pct, then alphabetical fallback. Operates on regular-season
    games only. Returns the winning team name."""
    rs = rs_games_for_season
    teams_set = set(tied_teams)
    # 1. Head-to-head pct between the tied teams
    h2h = rs[
        rs["home_team_name"].isin(teams_set) & rs["visitor_team_name"].isin(teams_set)
    ]
    if not h2h.empty:
        h2h_recs = {}
        for t in tied_teams:
            tg = h2h[(h2h["home_team_name"] == t) | (h2h["visitor_team_name"] == t)]
            w = int(((tg["home_team_name"] == t) & (tg["home_win"] == 1)).sum()
                  + ((tg["visitor_team_name"] == t) & (tg["visitor_win"] == 1)).sum())
            g_count = len(tg)
            h2h_recs[t] = (w / g_count) if g_count else 0.0
        best = max(h2h_recs.values())
        winners = [t for t in tied_teams if h2h_recs[t] == best]
        if len(winners) == 1:
            return winners[0]
        tied_teams = winners
    # 2. Intra-division pct
    div_name = division(tied_teams[0], season)
    div_teams = {
        t for t in rs["home_team_name"].unique()
        if division(t, season) == div_name
    } | {
        t for t in rs["visitor_team_name"].unique()
        if division(t, season) == div_name
    }
    intra = rs[
        rs["home_team_name"].isin(div_teams) & rs["visitor_team_name"].isin(div_teams)
    ]
    if not intra.empty:
        intra_recs = {}
        for t in tied_teams:
            tg = intra[(intra["home_team_name"] == t) | (intra["visitor_team_name"] == t)]
            w = int(((tg["home_team_name"] == t) & (tg["home_win"] == 1)).sum()
                  + ((tg["visitor_team_name"] == t) & (tg["visitor_win"] == 1)).sum())
            g_count = len(tg)
            intra_recs[t] = (w / g_count) if g_count else 0.0
        best = max(intra_recs.values())
        winners = [t for t in tied_teams if intra_recs[t] == best]
        if len(winners) == 1:
            return winners[0]
        tied_teams = winners
    # 3. League-wide pct already used to flag the tie; if still tied, alphabetize
    return sorted(tied_teams)[0]


division_winners = set()  # set of (season, team) tuples
rs_only = team_games[~team_games["is_playoff_game"]].copy()
rs_games_only = games[~games["is_playoff_game_flag"]].copy()
for s, sub in rs_only.groupby("season"):
    s = int(s)
    if s < 1969 or s in NO_TITLES_SEASONS or s not in COMPLETED_SEASONS:
        continue
    by_team = sub.groupby("team").agg(W=("won", "sum"), G=("won", "size")).reset_index()
    by_team["L"]   = by_team["G"] - by_team["W"]
    by_team["pct"] = by_team["W"] / by_team["G"]
    by_team["div"] = by_team["team"].apply(lambda t: division(t, s))
    by_team = by_team[~by_team["div"].isin({"Other", "(pre-1969 AL)", "(pre-1969 NL)"})]
    if by_team.empty:
        continue
    rs_for_season = rs_games_only[rs_games_only["season"] == s]
    for div_name, div_sub in by_team.groupby("div"):
        top_pct = div_sub["pct"].max()
        tied_at_top = div_sub[div_sub["pct"] == top_pct]["team"].tolist()
        winner = (tied_at_top[0] if len(tied_at_top) == 1
                  else _resolve_division_tie(s, tied_at_top, rs_for_season))
        division_winners.add((s, winner))
print(f"  {len(division_winners)} division titles flagged.")
print(f"  Last 5: {[(s, ws_results[s]['champion'], ws_results[s]['series']) for s in sorted(ws_results)[-5:]]}")


# =========================================================
# OUTPUT: current_standings.json
# =========================================================
print("\nWriting current_standings.json...")
latest_id = int(ratings["ranking_id"].max())
latest = ratings[ratings["ranking_id"] == latest_id].sort_values("rating", ascending=False).copy()
latest_season = int(latest["season"].iloc[0])
latest_date   = str(latest["ranking_date"].iloc[0].date())

standings_data = {
    "updated": latest_date,
    "season":  latest_season,
    "teams": [
        {
            "rank":          int(r["rank"]),
            "team":          r["name"],
            "display_name":  display_name(r["name"], latest_season),
            "league":        league(r["name"], latest_season),
            "division":      division(r["name"], latest_season),
            "rating":        round(float(r["rating"]), 3),
            **_od_fields(r),
        }
        for _, r in latest.iterrows()
    ],
}
with open("docs/data/current_standings.json", "w") as f:
    json.dump(standings_data, f, separators=(",", ":"))


# =========================================================
# OUTPUT: per-season JSON files (snapshots + standings)
# =========================================================
print("Writing per-season JSON files...")

# Teams that actually played at least one game in each season. Filters out
# ghost snapshots - e.g., "Oakland Athletics" still has a rolling-window
# rating in early 2025 from their 2024 games, but they didn't exist as a
# franchise in 2025.
teams_played_by_season = {}
for s_, sub in games.groupby("season"):
    teams_played_by_season[int(s_)] = set(sub["home_team_name"]) | set(sub["visitor_team_name"])

for s in sorted(ratings["season"].unique()):
    s = int(s)
    sdf = ratings[ratings["season"] == s].copy()
    ws_info = ws_results.get(s, {})
    ws_champ = ws_info.get("champion")
    ws_ru    = ws_info.get("runner_up")
    snapshots = []
    played_this_season = teams_played_by_season.get(s, set())
    for rid, rdf in sdf.groupby("ranking_id"):
        rdf = rdf[rdf["name"].isin(played_this_season)].copy() if played_this_season else rdf
        rdf = rdf.sort_values("rank")
        snap_date_ts = rdf["ranking_date"].iloc[0]
        snap_date = str(snap_date_ts.date())
        is_rs_end = int(rdf["is_rs_end"].iloc[0])
        is_ps_end = int(rdf["is_ps_end"].iloc[0])
        is_playoff_snap = int(rdf["is_playoff_snapshot"].iloc[0])
        label = None
        if is_rs_end:
            label = "End of regular season"
        elif is_ps_end and is_playoff_snap:
            label = "End of playoffs"
        teams_snap = []
        for _, r in rdf.iterrows():
            rec = snap_record_lookup.get((s, r["name"], snap_date_ts), {})
            finals_status = 2 if r["name"] == ws_champ else (1 if r["name"] == ws_ru else 0)
            div_winner = 1 if (s, r["name"]) in division_winners else 0
            teams_snap.append({
                "rank":             int(r["rank"]) if not pd.isna(r["rank"]) else None,
                "team":             r["name"],
                "display_name":     display_name(r["name"], s),
                "league":           league(r["name"], s),
                "division":         division(r["name"], s),
                "rating":           round(float(r["rating"]), 3),
                **_od_fields(r),
                "regular_record":   rec.get("rs_record", "0-0"),
                "playoff_record":   rec.get("ps_record", ""),
                "last_match":       rec.get("last_match", ""),
                "last_match_date":  rec.get("last_match_date", ""),
                "finals_status":    finals_status,
                "division_winner":  div_winner,
            })
        snapshots.append({
            "date":            snap_date,
            "label":           label,
            "is_rs_end":       is_rs_end,
            "is_ps_end":       is_ps_end,
            "is_playoff_snap": is_playoff_snap,
            "teams":           teams_snap,
        })

    snapshots.sort(key=lambda x: x["date"])
    with open(f"docs/data/seasons/{s}.json", "w") as f:
        json.dump({"season": s, "snapshots": snapshots}, f, separators=(",", ":"))


# =========================================================
# OUTPUT: per-team JSON files (season summary + per-snapshot history)
# =========================================================
print("Writing per-team JSON files...")

teams_index = []
for team in sorted(ratings["name"].unique()):
    tdf = ratings[ratings["name"] == team].copy()
    team_slug = slug(team)
    seasons_dict = {}
    for s, sub in tdf.groupby("season"):
        s = int(s)
        if team not in teams_played_by_season.get(s, set()):
            continue  # ghost season (rolling-window only, team didn't play)
        ws_info = ws_results.get(s, {})
        finals_status = 2 if ws_info.get("champion") == team else (1 if ws_info.get("runner_up") == team else 0)
        # Per-snapshot entries (matches DUNCAN/DILLON Team Summary structure exactly:
        # one row per snapshot, with rolling record + last match + season_flag).
        # season_flag follows DUNCAN/DILLON convention: 0 = mid-season, 1 = end of
        # regular season, 2 = end of postseason.
        entries = []
        div_winner = 1 if (s, team) in division_winners else 0
        for _, r in sub.sort_values("ranking_date").iterrows():
            snap_date_ts = r["ranking_date"]
            rec = snap_record_lookup.get((s, team, snap_date_ts), {})
            sf = 2 if int(r["is_ps_end"]) == 1 else (1 if int(r["is_rs_end"]) == 1 else 0)
            entries.append({
                "date":             str(snap_date_ts.date()),
                "rank":             int(r["rank"]) if not pd.isna(r["rank"]) else None,
                "rating":           round(float(r["rating"]), 3),
                **_od_fields(r),
                "display_name":     display_name(team, s),
                "league":           league(team, s),
                "division":        division(team, s),
                "regular_record":   rec.get("rs_record", "0-0"),
                "playoff_record":   rec.get("ps_record", ""),
                "last_match":       rec.get("last_match", ""),
                "last_match_date":  rec.get("last_match_date", ""),
                "finals_status":    finals_status,
                "division_winner":  div_winner,
                "season_flag":      sf,
            })
        seasons_dict[str(s)] = entries
    with open(f"docs/data/teams/{team_slug}.json", "w") as f:
        json.dump({
            "team":         team,
            "display_name": current_display_name(team),
            "league":       league(team, ratings["season"].max()),
            "seasons":      seasons_dict,
        }, f, separators=(",", ":"))

    teams_index.append({
        "team":              team,
        "display_name":      current_display_name(team),
        "league":            league(team, ratings["season"].max()),
        "historical_names":  historical_display_names(team),
        "slug":              team_slug,
    })

teams_index.sort(key=lambda x: x["team"])
with open("docs/data/teams_index.json", "w") as f:
    json.dump(teams_index, f, separators=(",", ":"))


# =========================================================
# OUTPUT: champions.json
# =========================================================
print("Writing champions.json...")
champs_list = []
for s in sorted(ws_results.keys(), reverse=True):
    info = ws_results[s]
    ch_rs = ratings[(ratings["season"]==s) & (ratings["name"]==info["champion"]) & (ratings["is_rs_end"]==1)]
    ch_ps = ratings[(ratings["season"]==s) & (ratings["name"]==info["champion"]) & (ratings["is_ps_end"]==1)]
    ru_rs = ratings[(ratings["season"]==s) & (ratings["name"]==info["runner_up"]) & (ratings["is_rs_end"]==1)]
    ru_ps = ratings[(ratings["season"]==s) & (ratings["name"]==info["runner_up"]) & (ratings["is_ps_end"]==1)]
    rec_ch = rec_lookup.get((s, info["champion"]))
    rec_ru = rec_lookup.get((s, info["runner_up"]))
    pre_rated = ch_rs.empty and ch_ps.empty  # season was consumed by warm-up window
    champs_list.append({
        "season":      s,
        "series":      info["series"],
        "final_score": info.get("final_score", ""),
        "pre_rated":   pre_rated,
        "champion": {
            "team":         info["champion"],
            "display_name": display_name(info["champion"], s),
            "league":       league(info["champion"], s),
            "rs_record":    rec_ch["rs_record"] if rec_ch is not None else "",
            "ps_record":    rec_ch["ps_record"] if rec_ch is not None else "",
            "rs_end_rating":  round(float(ch_rs["rating"].iloc[0]), 3) if not ch_rs.empty else None,
            "rs_end_rank":    int(ch_rs["rank"].iloc[0]) if not ch_rs.empty else None,
            **({f"rs_end_{k}": v for k, v in _od_fields(ch_rs.iloc[0]).items()} if not ch_rs.empty else {}),
            "ps_end_rating":  round(float(ch_ps["rating"].iloc[0]), 3) if not ch_ps.empty else None,
            "ps_end_rank":    int(ch_ps["rank"].iloc[0]) if not ch_ps.empty else None,
            **({f"ps_end_{k}": v for k, v in _od_fields(ch_ps.iloc[0]).items()} if not ch_ps.empty else {}),
            **pre_ws_fields(info["champion"], s),
        },
        "runner_up": {
            "team":         info["runner_up"],
            "display_name": display_name(info["runner_up"], s),
            "league":       league(info["runner_up"], s),
            "rs_record":    rec_ru["rs_record"] if rec_ru is not None else "",
            "ps_record":    rec_ru["ps_record"] if rec_ru is not None else "",
            "rs_end_rating":  round(float(ru_rs["rating"].iloc[0]), 3) if not ru_rs.empty else None,
            "rs_end_rank":    int(ru_rs["rank"].iloc[0]) if not ru_rs.empty else None,
            **({f"rs_end_{k}": v for k, v in _od_fields(ru_rs.iloc[0]).items()} if not ru_rs.empty else {}),
            "ps_end_rating":  round(float(ru_ps["rating"].iloc[0]), 3) if not ru_ps.empty else None,
            "ps_end_rank":    int(ru_ps["rank"].iloc[0]) if not ru_ps.empty else None,
            **({f"ps_end_{k}": v for k, v in _od_fields(ru_ps.iloc[0]).items()} if not ru_ps.empty else {}),
            **pre_ws_fields(info["runner_up"], s),
        },
    })

# Insert a synthetic 1994 entry - players' strike on Aug 12 cancelled the
# postseason and no World Series was played. ws_results omits 1994 since the
# WS-walker can't find a champion, so the season would otherwise vanish from
# the Champions tab. Flag it as `no_series` so the UI can render a callout.
if not any(e["season"] == 1994 for e in champs_list):
    champs_list.append({
        "season":    1994,
        "series":    "",
        "no_series": True,
        "pre_rated": False,
        "champion":  None,
        "runner_up": None,
    })
    champs_list.sort(key=lambda e: -e["season"])

# Pre-rated World Series titles (1903-1960).
# Our rating data starts at season 1961 (expansion era anchor), so WS from 1903-1960
# aren't otherwise captured. Counts only titles won under the franchise's CURRENT
# city/name per fleet relocation policy: e.g., the Brooklyn Dodgers' 1955 title is
# NOT carried into the LA Dodgers count; only LA-era titles (1959 here) carry.
# Defunct/relocated franchises (Brooklyn Dodgers, NY Giants, Boston Braves,
# Philadelphia Athletics, original Washington Senators, St. Louis Browns) are
# omitted entirely since they're not in our data window.
PRE_1961_CHAMPIONSHIPS = {
    "Boston Red Sox":         5,   # 1903, 1912, 1915, 1916, 1918
    "Chicago Cubs":           2,   # 1907, 1908
    "Chicago White Sox":      2,   # 1906, 1917
    "Cincinnati Reds":        2,   # 1919, 1940
    "Cleveland Guardians":    2,   # 1920, 1948 (as Indians)
    "Detroit Tigers":         2,   # 1935, 1945
    "Los Angeles Dodgers":    1,   # 1959 (LA era only; Brooklyn era not carried)
    "Milwaukee Braves":       1,   # 1957 (Milwaukee era; defunct franchise in our window)
    "New York Yankees":      18,   # 1923, 1927, 1928, 1932, 1936, 1937, 1938, 1939, 1941, 1943, 1947, 1949, 1950, 1951, 1952, 1953, 1956, 1958
    "Pittsburgh Pirates":     3,   # 1909, 1925, 1960
    "St. Louis Cardinals":    6,   # 1926, 1931, 1934, 1942, 1944, 1946
}

PRE_1961_RUNNER_UPS = {
    "Boston Red Sox":         1,   # 1946
    "Chicago Cubs":           8,   # 1906, 1910, 1918, 1929, 1932, 1935, 1938, 1945
    "Chicago White Sox":      2,   # 1919, 1959
    "Cincinnati Reds":        1,   # 1939
    "Cleveland Guardians":    1,   # 1954 (as Indians)
    "Detroit Tigers":         5,   # 1907, 1908, 1909, 1934, 1940
    "Milwaukee Braves":       1,   # 1958
    "New York Yankees":       7,   # 1921, 1922, 1926, 1942, 1955, 1957, 1960
    "Philadelphia Phillies":  2,   # 1915, 1950
    "Pittsburgh Pirates":     2,   # 1903, 1927
    "St. Louis Cardinals":    3,   # 1928, 1930, 1943
}

# Running counts: walk chronologically (oldest first), seeded with pre-1961 totals.
# Matches DUNCAN/DILLON pattern exactly: each rated entry gets title_count and
# runner_up_count attached for display as "(N 👑)" / "(N 🥈)" badges in the UI.
_champ_count = dict(PRE_1961_CHAMPIONSHIPS)
_ru_count    = dict(PRE_1961_RUNNER_UPS)
for entry in reversed(champs_list):  # champs_list is newest-first; walk oldest-first
    if entry.get("no_series"):
        continue  # 1994 strike - no champion/runner-up to count
    ct = entry["champion"]["team"]
    rt = entry["runner_up"]["team"]
    _champ_count[ct] = _champ_count.get(ct, 0) + 1
    _ru_count[rt]    = _ru_count.get(rt, 0) + 1
    entry["champion"]["title_count"]      = _champ_count[ct]
    entry["runner_up"]["runner_up_count"] = _ru_count[rt]

with open("docs/data/champions.json", "w") as f:
    json.dump({"MLB": champs_list}, f, separators=(",", ":"))


# =========================================================
# OUTPUT: goat_rs.json and goat_ps.json (top 50 each)
# =========================================================
# Filter to "completed" seasons only (need a verified WS to know champion status,
# and need stable end-of-RS rating). Also exclude in-progress current year.
print("Writing GOAT lists (RS + PS)...")

GOAT_TOP_N = 50
ws_seasons = set(ws_results.keys())

# Short / disrupted seasons - flagged on GOAT/Champions/Standings/TeamSummary
# rows so the UI can tag them inline + footnote. Categories drive colour
# (labor = amber, covid = yellow, cancelled = red).
SHORT_SEASONS = {
    1981: {
        'tag': 'strike split',
        'category': 'labor',
        'note': "The 1981 regular season was interrupted by a players' strike from June 12 to August 9 (~50 days lost). The season was played in a split format with separate first-half and second-half division winners.",
    },
    1994: {
        'tag': 'strike 113g',
        'category': 'labor',
        'note': "A players' strike on August 12, 1994 ended the season early at ~113 games per team and cancelled the entire postseason. No division titles, pennants, or World Series.",
    },
    1995: {
        'tag': 'strike-delayed 144g',
        'category': 'labor',
        'note': "The 1995 season was shortened to 144 games; spring training and the start of the season were delayed by the residual 1994-95 strike",
    },
    2020: {
        'tag': 'COVID 60g',
        'category': 'covid',
        'note': "The 2020 season was shortened to 60 games with regional-only play; postseason expanded to 16 teams and played in a bubble",
    },
}


def build_goat(flag_col, require_ws=False, sort_col="rating"):
    rows = ratings[(ratings[flag_col] == 1) & (ratings["season"].isin(ws_seasons))].copy()

    # Filter ghost snapshots (team in window but didn't actually play that season).
    rows = rows[rows.apply(
        lambda r: r["name"] in teams_played_by_season.get(int(r["season"]), set()), axis=1
    )]

    # For GOAT-PS, require the team to have actually played in the World Series.
    # Matches the fleet convention (DUNCAN top 10 = NBA Finals teams, DILLON = SB teams,
    # LOBO = WNBA Finals teams). Also filters out the post-merge PS-end inflation
    # problem for non-WS teams.
    if require_ws:
        # Champions only - the PS GOAT is a greatest-CHAMPIONS list; dominant
        # non-winning seasons live on the RS GOAT. Length rounds down to the
        # nearest 10 (capped at GOAT_TOP_N) so it grows cleanly as titles accrue.
        ws_teams = {(s, info["champion"]) for s, info in ws_results.items()}
        rows = rows[rows.apply(lambda r: (int(r["season"]), r["name"]) in ws_teams, axis=1)]
        n = min(GOAT_TOP_N, (rows["season"].nunique() // 10) * 10)
    else:
        n = GOAT_TOP_N

    rows = rows[rows[sort_col].notna()]
    rows = rows.sort_values(sort_col, ascending=False).reset_index(drop=True)
    top = rows.head(n)
    out = []
    for i, r in top.iterrows():
        s = int(r["season"])
        rec = rec_lookup.get((s, r["name"]))
        info = ws_results.get(s, {})
        finals_status = 2 if info.get("champion") == r["name"] else (1 if info.get("runner_up") == r["name"] else 0)
        out.append({
            "rank":         i + 1,
            "team":         r["name"],
            "display_name": display_name(r["name"], s),
            "league":       league(r["name"], s),
            "division":     division(r["name"], s),
            "division_winner": 1 if (s, r["name"]) in division_winners else 0,
            "season":       s,
            "short_season":          s in SHORT_SEASONS,
            "short_season_tag":      SHORT_SEASONS.get(s, {}).get("tag", "")      if s in SHORT_SEASONS else "",
            "short_season_category": SHORT_SEASONS.get(s, {}).get("category", "") if s in SHORT_SEASONS else "",
            "short_season_note":     SHORT_SEASONS.get(s, {}).get("note", "")     if s in SHORT_SEASONS else "",
            "rating":       round(float(r["rating"]), 3),
            **_od_fields(r),
            "regular_record": rec["rs_record"] if rec is not None else "",
            "playoff_record": rec["ps_record"] if rec is not None else "",
            "finals_status":  finals_status,  # 0=neither, 1=runner-up, 2=champion
        })
    return out

# Six GOAT files: {Rating, BAT, PIT} × {RS-end, PS-end}. PS-end variants
# require a WS appearance (champion or runner-up). Mirrors DUNCAN/LOBO.
goat_files = [
    ("goat_rs.json",   "is_rs_end", False, "rating"),
    ("goat_ps.json",   "is_ps_end", True,  "rating"),
    ("goat_rs_o.json", "is_rs_end", False, "rating_o"),
    ("goat_rs_d.json", "is_rs_end", False, "rating_d"),
    ("goat_ps_o.json", "is_ps_end", True,  "rating_o"),
    ("goat_ps_d.json", "is_ps_end", True,  "rating_d"),
]
for fname, flag_col, require_ws, sort_col in goat_files:
    payload = build_goat(flag_col=flag_col, require_ws=require_ws, sort_col=sort_col)
    with open(f"docs/data/{fname}", "w") as f:
        json.dump(payload, f, separators=(",", ":"))


# =========================================================
# OUTPUT: seasons_index.json
# =========================================================
seasons_index = sorted({int(s) for s in ratings["season"].unique()}, reverse=True)
with open("docs/data/seasons_index.json", "w") as f:
    json.dump({
        "seasons":      seasons_index,
        "first_date":   str(games["date_game"].min().date()),
        "last_date":    str(games["date_game"].max().date()),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "disrupted_seasons": {
            str(year): {"tag": info["tag"], "category": info["category"], "note": info["note"]}
            for year, info in SHORT_SEASONS.items()
        },
    }, f, separators=(",", ":"))


# Reload the canonical Rating-sorted GOAT lists for the diagnostic print.
_goat_rs_top = json.load(open("docs/data/goat_rs.json"))
_goat_ps_top = json.load(open("docs/data/goat_ps.json"))
print(f"\nDone. {len(teams_index)} teams, {len(seasons_index)} seasons, "
      f"{len(ws_results)} WS detected, {len(_goat_rs_top)} GOAT-RS, {len(_goat_ps_top)} GOAT-PS.")
print(f"\n=== GOAT-RS top 10 ===")
for t in _goat_rs_top[:10]:
    marker = " ★" if t["finals_status"] == 2 else " (RU)" if t["finals_status"] == 1 else ""
    print(f"  #{t['rank']:2d}. {t['display_name']} {t['season']}  ({t['regular_record']}, {t['rating']:+.2f}){marker}")
print(f"\n=== GOAT-PS top 10 ===")
for t in _goat_ps_top[:10]:
    marker = " ★" if t["finals_status"] == 2 else " (RU)" if t["finals_status"] == 1 else ""
    print(f"  #{t['rank']:2d}. {t['display_name']} {t['season']}  ({t['regular_record']}, {t['rating']:+.2f}){marker}")


# =========================================================
# PLAYOFF ODDS TAB (docs/data/playoff_odds/)
# =========================================================
# Same schema as LOBO/DUNCAN/COBI: per season, a snapshot for every date from
# the end of the regular season on, with seeds, series so far, and the chance
# to get past each round (last = title odds).
print("\nWriting playoff_odds/...")
os.makedirs("docs/data/playoff_odds", exist_ok=True)
_rt = ratings.set_index(["ranking_date", "name"])
_po_idx = _playoff_odds.set_index(["date", "team"])


def _int_or_none(v):
    return None if pd.isna(v) else int(v)


_po_seasons = []
for season in sorted(_brackets, reverse=True):
    names, short = playoff_sim.round_names(season)
    n_rounds = len(names)
    enter = playoff_sim.entry_rounds(season)
    sg = _sim_games[(_sim_games["season"] == season) & _sim_games["gametype"].isin(
        ["wildcard", "divisionseries", "lcs", "worldseries"])]
    snaps = []
    for d, (seeds, matchups, n_sims) in sorted(_brackets[season].items()):
        series = {}
        for rnd, bo, ta, tb, wins, decided in matchups:
            for me, opp in ((ta, tb), (tb, ta)):
                w = wins.count(me); l = len(wins) - w
                series.setdefault(me, []).append({
                    "round": short[rnd - 1], "opp": opp, "w": w, "l": l, "best_of": bo,
                    "done": decided is not None, "won": decided == me})
        teams_ = []
        for team, seed in seeds.items():
            if seed not in enter or (d, team) not in _po_idx.index or (d, team) not in _rt.index:
                continue
            pr = _po_idx.loc[(d, team)]
            adv = [float(pr[f"r{k}"]) for k in range(2, n_rounds + 1)] + [float(pr["champ"])]
            r = _rt.loc[(d, team)]
            ser = series.get(team, [])
            teams_.append({
                "team": team, "seed": seed, "enter": int(enter[seed]),
                "rating": round(float(r["rating"]), 2), "rank": _int_or_none(r["rank"]),
                "rating_o": round(float(r["rating_o"]), 2) if not pd.isna(r["rating_o"]) else None,
                "rank_o": _int_or_none(r["rank_o"]),
                "rating_d": round(float(r["rating_d"]), 2) if not pd.isna(r["rating_d"]) else None,
                "rank_d": _int_or_none(r["rank_d"]),
                "adv": [round(x, 4) for x in adv],
                "eliminated": any(x["done"] and not x["won"] for x in ser)
                              and not any(not x["done"] for x in ser),
                "series": ser,
            })
        day = sg[sg["date"] == d]
        played = [x for x in matchups if x[4]]
        if any(t["adv"][-1] >= 1.0 for t in teams_):
            stage = "Champion"
        elif not played:
            stage = "Before postseason"
        else:
            live = [x for x in matchups if x[5] is None]
            stage = names[min(x[0] for x in live) - 1] if live else names[max(x[0] for x in played) - 1]
        snaps.append({
            "date": str(d.date()), "stage": stage, "n_sims": int(n_sims),
            "results": [{"home": x.home, "away": x.away, "hp": int(x.home_pts), "vp": int(x.visitor_pts)}
                        for x in day.itertuples(index=False)] if played else [],
            "teams": teams_,
        })
    # 1981's split season had no true seeds (first- vs second-half division
    # winners), so the tab hides the seed column that year.
    _po_seasons.append({"season": int(season), "rounds": names, "rounds_short": short,
                        "hide_seed": season == 1981, "snapshots": snaps})
    with open(f"docs/data/playoff_odds/{season}.json", "w") as f:
        json.dump(_po_seasons[-1], f, separators=(",", ":"))
with open("docs/data/playoff_odds/index.json", "w") as f:
    json.dump({"n_sims": playoff_sim.N_SIMS, "current_season": _cur_season,
               "seasons": [x["season"] for x in _po_seasons]}, f, separators=(",", ":"))
print(f"  {len(_po_seasons)} seasons of playoff odds written")


# =========================================================
# DAILY MATCHUPS (docs/data/daily_matchups/)
# =========================================================
# Every game of a day from the ratings going into it: win probability,
# moneyline, O/U, and each team's postseason and title odds with a win and
# with a loss. 1961 on; finished seasons are cached (daily_matchups.py). The
# live season previews only its next game day, including opening day before
# any game of the season has been played (last season's final ratings).
import daily_matchups

print("\nWriting daily_matchups/...")
_dm_games = games.rename(columns={"date_game": "date", "home_team_name": "home",
                                  "visitor_team_name": "away"})
# Retrosheet game number: the gid's last digit (0 = only game, 1/2 = doubleheader).
_dm_games["game_number"] = _dm_games["gid"].astype(str).str[-1].astype(int).clip(lower=1)
if "first_pitch" not in _dm_games.columns:
    _dm_games["first_pitch"] = None
_dm_cols = ["season", "date", "home", "away", "home_pts", "visitor_pts", "gametype", "is_neutral",
            "game_number", "first_pitch"]
_dm_games = _dm_games[_dm_cols].copy()
if _schedule is not None and len(_dm_schedule):
    _sch = _dm_schedule.copy()
    _sch["season"] = _sch["date"].dt.year
    _sch["home_pts"] = np.nan
    _sch["visitor_pts"] = np.nan
    _sch["is_neutral"] = 0
    for _c, _v in (("gametype", "regular"), ("game_number", 1), ("first_pitch", None)):
        if _c not in _sch.columns:
            _sch[_c] = _v
    _dm_games = pd.concat([_dm_games, _sch[_dm_cols]], ignore_index=True)
_dm_unplayed = _dm_games[_dm_games["home_pts"].isna()]
_dm_live = int(_dm_unplayed["season"].max()) if len(_dm_unplayed) else None
_dm_ratings = ratings[["season", "ranking_date", "name", "rating", "rank", "rating_o", "rating_d",
                       "park_factor"]].rename(columns={"ranking_date": "date"})
_dm_seasons = sorted(int(s) for s in _dm_games["season"].unique() if s >= 1961)
# Scores as decimals whether or not unplayed games are appended: the matchups cache
# fingerprints each season by its games' CSV text, and an all-played history reads "2,8"
# where one with unplayed rows reads "2.0,8.0", which rebuilt every season once the
# schedule emptied (GRIFFEY after the 2026 World Series).
_dm_games = _dm_games.astype({c: "float64" for c in ("home_pts", "visitor_pts", "overtimes") if c in _dm_games.columns})
_dm_all = daily_matchups.build_cached(_dm_seasons, _dm_games, _dm_ratings, _team_league, _div_of)
_dm_all = {s: d for s, d in _dm_all.items() if d}
daily_matchups.add_juice(_dm_all, {s for s in _dm_all if s != _dm_live})

# ── Rivalries tab (docs/data/rivalries/) ────────────────────────────────────
# Every franchise pair's series, ratings and meetings (rivalries.py), built
# from the canonical names before the era display names are added.
import rivalries
print("Writing rivalries/...")
rivalries.build(_dm_all, display_name, slug, 'MLB')
# Era names for display (Indians, not Guardians, in 1995); 'home'/'away'
# stay canonical so team links resolve. Only written where the two differ.
for _s, _days in _dm_all.items():
    for _day in _days:
        for _g in _day["games"]:
            for _side in ("home", "away"):
                _dn = display_name(_g[_side], _s)
                if _dn != _g[_side]:
                    _g[_side + "_display"] = _dn
os.makedirs("docs/data/daily_matchups", exist_ok=True)
for _s, _days in _dm_all.items():
    with open(f"docs/data/daily_matchups/{_s}.json", "w") as f:
        json.dump({"season": _s, "days": _days}, f, separators=(",", ":"))
with open("docs/data/daily_matchups/index.json", "w") as f:
    json.dump({"seasons": sorted(_dm_all, reverse=True), "live_season": _dm_live}, f, separators=(",", ":"))
print(f"  {len(_dm_all)} seasons of daily matchups written")
