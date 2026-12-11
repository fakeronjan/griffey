"""
GRIFFEY - MLB power ratings via WLS fakeronjan WLS solver.

Named after Ken Griffey Jr., Hall-of-Famer who played for Cincinnati 2000-2008.

Model stack mirrors the WLS-template fleet (DUNCAN/LOBO/DILLON/SALAAM):
  - Homebrew WLS fakeronjan WLS solver (no rankit dependency)
  - Margin cap to suppress blowouts
  - Per-game HCA on raw run margin
  - Season-aware rolling window (game-days)
  - Linear recency decay across the window

Data source: Retrosheet gameinfo.csv (https://www.retrosheet.org/downloads/gameinfo.zip).
Covers every MLB game from 1898 to present, updated annually.
"""

import io
import json
import os
import zipfile
from datetime import datetime
from urllib.request import urlopen
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# =========================================================
# CONFIGURATION
# =========================================================

MIN_SEASON = 1961             # Expansion era anchor (162-game season + AL/NL post-expansion)

HOME_COURT_ADJUSTMENT = 0.1   # raw-run home advantage (modern-era empirical: ~0.09-0.13 runs)

# Margin transform: cap at 10 runs. Captures ~98% of MLB games uncapped - only the most
# extreme blowouts (often garbage-time bullpen scenarios) get trimmed.
MARGIN_TRANSFORM = "cap"
MARGIN_CAP = 8

# WLS observation weights: recency × tier × match-type. MLB has no tier weights (all games
# are full competitive games; no friendlies). Just recency decay across the window.
WEIGHTING_MODE = "wls"

# Re-process the most recent N game-days on every run so late-arriving data is absorbed.
# MLB games are usually finalized within a few hours, but September call-ups + spring
# training + postseason can push edits.
RECOMPUTE_TAIL_DAYS = 7

# Regular-season games per team per season. MLB has been 162 since 1961-1962, with these
# documented shortenings:
#   1972: ~155-156 (player strike)
#   1981: ~108 (mid-season strike, split season)
#   1994: ~113 (August strike, no postseason)
#   1995: 144 (continued strike, delayed start)
#   2020: 60 (COVID)
REGULAR_SEASON_GAMES = {
    **{y: 162 for y in range(1961, 2030)},
    1972: 156,
    1981: 108,
    1994: 113,
    1995: 144,
    2020: 60,
}

# Retrosheet download URL (single zip with one CSV inside). Annually updated; we use
# it as the historical backbone (1961 through end of last completed season).
RETROSHEET_URL = "https://retrosheet.org/downloads/gameinfo.zip"

# MLB Stats API endpoint. Used as a "tail fetcher" for current-year in-season games
# that Retrosheet hasn't published yet. Free, no auth, official MLB data.
STATSAPI_URL = "https://statsapi.mlb.com/api/v1/schedule"

LOADED_GAMES_CSV = "loaded_mlb_games.csv"
ALL_GAMES_CSV    = "all_mlb_games.csv"

# Retrosheet uses 3-letter team codes. Map to canonical full names. Franchises that
# relocated keep separate identities (per fleet policy: move = lose history).
# Same-market rebrands collapse to canonical current name.
RETROSHEET_TEAM = {
    # American League
    "ANA": "Los Angeles Angels",     # Anaheim Angels 1997-2004 (same-market with LA Angels)
    "BAL": "Baltimore Orioles",
    "BOS": "Boston Red Sox",
    "CAL": "Los Angeles Angels",     # California Angels 1966-1996 (same-market)
    "CHA": "Chicago White Sox",
    "CLE": "Cleveland Guardians",    # Same-market rebrand: Indians 1915-2021 -> Guardians 2022+
    "DET": "Detroit Tigers",
    "HOU": "Houston Astros",         # AL since 2013; Colt .45s 1962-64 -> Astros 1965+ (same-market)
    "KCA": "Kansas City Royals",
    "LAA": "Los Angeles Angels",
    "MIN": "Minnesota Twins",
    "NYA": "New York Yankees",
    "OAK": "Oakland Athletics",      # 1968-2024 (separate franchise; relocated)
    "ATH": "Las Vegas Athletics",    # 2025+ (in Sacramento transitionally pending Vegas park)
    "SEA": "Seattle Mariners",
    "TBA": "Tampa Bay Rays",         # Devil Rays 1998-2007 -> Rays 2008+ (same-market)
    "TEX": "Texas Rangers",          # 1972+ (separate franchise from expansion Senators)
    "TOR": "Toronto Blue Jays",
    "WS2": "Washington Senators",    # Expansion 1961-1971 (separate franchise per fleet 'move = lose history' policy)
    # National League
    "ARI": "Arizona Diamondbacks",
    "ATL": "Atlanta Braves",
    "CHN": "Chicago Cubs",
    "CIN": "Cincinnati Reds",
    "COL": "Colorado Rockies",
    "FLO": "Miami Marlins",          # Florida Marlins 1993-2011 -> Miami Marlins (same-market)
    "MIA": "Miami Marlins",
    "MIL": "Milwaukee Brewers",      # NL since 1998
    "LAN": "Los Angeles Dodgers",
    "MON": "Montreal Expos",         # 1969-2004; relocated to DC, kept SEPARATE per fleet policy
    "NYN": "New York Mets",
    "PHI": "Philadelphia Phillies",
    "PIT": "Pittsburgh Pirates",
    "SDN": "San Diego Padres",
    "SFN": "San Francisco Giants",
    "SLN": "St. Louis Cardinals",
    "WAS": "Washington Nationals",
    # Historical franchises within our 1961+ window (kept separate per fleet relocation policy)
    "KC1": "Kansas City Athletics",  # Athletics 1955-1967 (post-Philadelphia, pre-Oakland)
    "MLN": "Milwaukee Braves",       # Braves 1953-1965 (post-Boston, pre-Atlanta)
    "SE1": "Seattle Pilots",         # 1969 only, became Brewers in 1970
}

# Confederation/division mapping: AL = American League, NL = National League. Era-aware
# since some teams switched (Brewers NL since 1998, Astros AL since 2013).
TEAM_LEAGUE = {
    # AL teams (always AL)
    "Los Angeles Angels": "AL", "Baltimore Orioles": "AL", "Boston Red Sox": "AL",
    "Chicago White Sox": "AL", "Cleveland Guardians": "AL", "Detroit Tigers": "AL",
    "Kansas City Royals": "AL", "Minnesota Twins": "AL", "New York Yankees": "AL",
    "Oakland Athletics": "AL", "Las Vegas Athletics": "AL",
    "Seattle Mariners": "AL", "Tampa Bay Rays": "AL",
    "Texas Rangers": "AL", "Toronto Blue Jays": "AL",
    "Washington Senators": "AL",   # Expansion 1961-1971 (defunct after 1971; separate from Rangers)
    # NL teams (always NL)
    "Arizona Diamondbacks": "NL", "Atlanta Braves": "NL", "Chicago Cubs": "NL",
    "Cincinnati Reds": "NL", "Colorado Rockies": "NL", "Miami Marlins": "NL",
    "Los Angeles Dodgers": "NL", "New York Mets": "NL", "Philadelphia Phillies": "NL",
    "Pittsburgh Pirates": "NL", "San Diego Padres": "NL", "San Francisco Giants": "NL",
    "St. Louis Cardinals": "NL", "Washington Nationals": "NL",
    # Switchers - Brewers AL 1969-1997 then NL; Astros NL 1962-2012 then AL
    # This dict gives the CURRENT-era league. Era-aware lookups (used by the
    # WLS solver's cross-league mean anchor) consult TEAM_LEAGUE_HISTORY below.
    "Milwaukee Brewers": "NL",
    "Houston Astros": "AL",
    # Historical franchises in our window (kept separate from successors per relocation policy)
    "Kansas City Athletics": "AL",
    "Milwaukee Braves": "NL",
    "Seattle Pilots": "AL",
    "Montreal Expos": "NL",
}

# Era-aware league overrides for switchers. Lookup by season. Lookups for any team
# not in this dict fall back to TEAM_LEAGUE (the modern-era default).
TEAM_LEAGUE_HISTORY = {
    "Milwaukee Brewers": [(1970, 1997, "AL"), (1998, 9999, "NL")],
    "Houston Astros":    [(1962, 2012, "NL"), (2013, 9999, "AL")],
}


def _team_league(team, season):
    """Era-aware league lookup. Returns 'AL' or 'NL' (or 'Other' if unknown)."""
    history = TEAM_LEAGUE_HISTORY.get(team)
    if history:
        s = int(season)
        for start, end, lg in history:
            if start <= s <= end:
                return lg
    return TEAM_LEAGUE.get(team, "Other")


# =========================================================
# DATA ACQUISITION
# =========================================================

def fetch_retrosheet():
    """Download the Retrosheet gameinfo zip and return a DataFrame of all games."""
    print(f"Fetching Retrosheet game info from {RETROSHEET_URL}...")
    with urlopen(RETROSHEET_URL) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        with z.open("gameinfo.csv") as f:
            df = pd.read_csv(f, low_memory=False)
    print(f"  Fetched {len(df):,} rows.")
    return df


def _name_to_retrosheet_code():
    """Build a canonical-name -> CURRENT Retrosheet code map.
    RETROSHEET_TEAM maps multiple historical codes (CAL/ANA/LAA) to the same canonical
    name, so we need to pick ONE code per name for the reverse lookup. MLB Stats API
    returns current team names, so use the modern Retrosheet code for each."""
    current_code = {
        "Los Angeles Angels":     "LAA",
        "Baltimore Orioles":      "BAL",
        "Boston Red Sox":         "BOS",
        "Chicago White Sox":      "CHA",
        "Cleveland Guardians":    "CLE",
        "Detroit Tigers":         "DET",
        "Houston Astros":         "HOU",
        "Kansas City Royals":     "KCA",
        "Minnesota Twins":        "MIN",
        "New York Yankees":       "NYA",
        "Oakland Athletics":      "OAK",
        # Athletics 2025+ are a separate franchise (left Oakland; Vegas-bound; Sacramento
        # is a transitional venue). MLB API name 'Athletics' → 'ATH' Retrosheet code so
        # gids match Retrosheet's own coding for these games.
        "Athletics":              "ATH",
        "Las Vegas Athletics":    "ATH",
        "Seattle Mariners":       "SEA",
        "Tampa Bay Rays":         "TBA",
        "Texas Rangers":          "TEX",
        "Toronto Blue Jays":      "TOR",
        "Arizona Diamondbacks":   "ARI",
        "Atlanta Braves":         "ATL",
        "Chicago Cubs":           "CHN",
        "Cincinnati Reds":        "CIN",
        "Colorado Rockies":       "COL",
        "Los Angeles Dodgers":    "LAN",
        "Miami Marlins":          "MIA",
        "Milwaukee Brewers":      "MIL",
        "New York Mets":          "NYN",
        "Philadelphia Phillies":  "PHI",
        "Pittsburgh Pirates":     "PIT",
        "San Diego Padres":       "SDN",
        "San Francisco Giants":   "SFN",
        "St. Louis Cardinals":    "SLN",
        "Washington Nationals":   "WAS",
    }
    return current_code


def fetch_mlb_stats_api(year, since_date=None):
    """Pull current-year games from MLB Stats API. Returns a DataFrame in the same shape
    as Retrosheet's gameinfo.csv so it can merge cleanly. Filters to Final games only.
    All gameTypes included (R = regular season, F/D/L/W = playoff rounds).

    If `since_date` is given (str 'YYYY-MM-DD'), pulls from that date onward; otherwise
    pulls the full year from March 1.
    """
    start = since_date or f"{year}-03-01"
    end   = f"{year}-12-31"
    url = f"{STATSAPI_URL}?sportId=1&startDate={start}&endDate={end}"
    print(f"Fetching MLB Stats API current-year games from {start} to {end}...")
    with urlopen(url) as resp:
        data = json.load(resp)

    name_to_code = _name_to_retrosheet_code()

    rows = []
    unmapped = set()
    for date_obj in data.get("dates", []):
        for g in date_obj.get("games", []):
            if g.get("status", {}).get("detailedState") != "Final":
                continue
            if g.get("gameType") not in {"R", "F", "D", "L", "W"}:
                continue  # exclude spring training, exhibitions, All-Star, etc.
            home_name  = g["teams"]["home"]["team"]["name"]
            away_name  = g["teams"]["away"]["team"]["name"]
            home_score = g["teams"]["home"].get("score")
            away_score = g["teams"]["away"].get("score")
            if home_score is None or away_score is None:
                continue
            home_code = name_to_code.get(home_name)
            away_code = name_to_code.get(away_name)
            if not home_code or not away_code:
                unmapped.add(home_name if not home_code else away_name)
                continue
            # Date format: YYYYMMDD (matches Retrosheet's `date` column)
            date_str = g["officialDate"].replace("-", "")
            # Doubleheader: Retrosheet uses 0 for single, 1/2 for doubleheader games.
            # MLB Stats API uses 1 by default and 2 for second game.
            game_no  = int(g.get("gameNumber", 1))
            retro_dh = 0 if game_no == 1 and not g.get("doubleHeader", "N") in ("Y", "S") else game_no
            # gid format mirrors Retrosheet so dedup-by-gid works if Retrosheet ever
            # publishes the same game later.
            gid = f"{home_code}{date_str}{retro_dh}"
            api_to_retro_gametype = {
                "R": "regular",
                "F": "wildcard",
                "D": "divisionseries",
                "L": "lcs",
                "W": "worldseries",
            }
            rows.append({
                "gid": gid,
                "first_pitch": _api_first_pitch(g),
                "date": int(date_str),
                "hometeam": home_code,
                "visteam": away_code,
                "hruns": int(home_score),
                "vruns": int(away_score),
                "number": retro_dh,
                "gametype": api_to_retro_gametype.get(g.get("gameType"), "regular"),
                "site": f"V{g['venue']['id']}" if g.get("venue", {}).get("id") else None,
            })

    if unmapped:
        print(f"  WARN: unmapped team names from MLB Stats API: {sorted(unmapped)}")
    df = pd.DataFrame(rows)
    print(f"  Fetched {len(df)} Final {year} games.")
    return df


def _api_first_pitch(g):
    """MLB Stats API scheduled first pitch (UTC ISO), or None while the time
    is TBD."""
    if g.get("status", {}).get("startTimeTBD") or not g.get("gameDate"):
        return None
    return pd.Timestamp(g["gameDate"]).tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ")


# Retrosheet start times are the park's local time. Time zone by the city
# part of the park id (first three letters), 1961 on.
_PARK_TZ = {
    **{c: "America/New_York" for c in (
        "ATL", "BAL", "BOS", "BST", "BUF", "CIN", "CLE", "DET", "DUN", "FTB", "LBV", "MIA",
        "NYC", "PHI", "PIT", "SJU", "STP", "TAM", "WAS", "WIL")},
    **{c: "America/Chicago" for c in (
        "ARL", "BIR", "CHI", "DYE", "HOU", "KAN", "MIL", "MIN", "OMA", "STL")},
    **{c: "America/Los_Angeles" for c in ("ANA", "LAS", "LOS", "OAK", "SAC", "SAN", "SEA", "SFO")},
    "DEN": "America/Denver", "PHO": "America/Phoenix", "HON": "Pacific/Honolulu",
    "MON": "America/Toronto", "TOR": "America/Toronto", "MEX": "America/Mexico_City",
    "MNT": "America/Monterrey", "LON": "Europe/London", "TOK": "Asia/Tokyo",
    "SEO": "Asia/Seoul", "SYD": "Australia/Sydney",
}


def _retro_first_pitch(date, starttime, site):
    """Retrosheet local start ('7:12PM') at park `site` -> UTC ISO, or None
    (no time listed, '0:00AM' placeholder, or an unmapped park)."""
    tz = _PARK_TZ.get(str(site)[:3])
    st = str(starttime).strip().upper()
    if tz is None or len(st) < 6 or st[-2:] not in ("AM", "PM"):
        return None
    try:
        hh, mm = st[:-2].split(":")
        h, m = int(hh), int(mm)
    except ValueError:
        return None
    if h == 0 or h > 12:
        return None
    local = datetime.strptime(str(int(date)), "%Y%m%d").replace(
        hour=h % 12 + (12 if st.endswith("PM") else 0), minute=m, tzinfo=ZoneInfo(tz))
    return pd.Timestamp(local).tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ")


SCHEDULE_CSV = "mlb_schedule.csv"
_API_GAMETYPE = {"R": "regular", "F": "wildcard", "D": "divisionseries", "L": "lcs", "W": "worldseries"}


def fetch_mlb_schedule(year):
    """Unplayed games for the rest of `year` -> SCHEDULE_CSV, in GRIFFEY's
    team names: the rest of the regular season (the title-odds sim's
    remaining schedule) and any scheduled postseason games (Daily Matchups'
    preview), with gametype, game number, and first pitch."""
    today = datetime.now().strftime("%Y-%m-%d")
    url = f"{STATSAPI_URL}?sportId=1&gameType=R,F,D,L,W&startDate={today}&endDate={year}-12-31"
    with urlopen(url) as resp:
        data = json.load(resp)
    name_to_code = _name_to_retrosheet_code()
    rows = []
    for date_obj in data.get("dates", []):
        for g in date_obj.get("games", []):
            if g.get("status", {}).get("abstractGameState") == "Final":
                continue
            if g.get("status", {}).get("detailedState") in ("Postponed", "Cancelled"):
                continue
            h = name_to_code.get(g["teams"]["home"]["team"]["name"])
            a = name_to_code.get(g["teams"]["away"]["team"]["name"])
            if not h or not a:
                continue
            rows.append({"date_game": g["officialDate"], "home_team_name": RETROSHEET_TEAM[h],
                         "visitor_team_name": RETROSHEET_TEAM[a],
                         "gametype": _API_GAMETYPE[g["gameType"]],
                         "game_number": int(g.get("gameNumber", 1)),
                         "first_pitch": _api_first_pitch(g)})
    cols = ["date_game", "home_team_name", "visitor_team_name", "gametype", "game_number", "first_pitch"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(SCHEDULE_CSV, index=False)
    n_rs = int((df["gametype"] == "regular").sum())
    print(f"  {n_rs} scheduled regular-season and {len(df) - n_rs} postseason games left in {year} -> {SCHEDULE_CSV}")
    return df


def merge_game_sources(retrosheet_df, current_df):
    """Concat Retrosheet historical + MLB Stats API current-year. Dedupes by gid so
    repeated games are kept once. Retrosheet wins for the overlap (richer metadata)."""
    if current_df is None or current_df.empty:
        return retrosheet_df
    # Drop current-year gids from Retrosheet (let MLB Stats API supply them) so we don't
    # carry stale partial-season data if Retrosheet has a few early games but not the rest.
    current_year = pd.to_datetime(current_df["date"].astype(str), format="%Y%m%d").dt.year.max()
    retro_year = pd.to_datetime(retrosheet_df["date"].astype(str), format="%Y%m%d", errors="coerce").dt.year
    retro_clean = retrosheet_df[retro_year != current_year].copy()
    combined = pd.concat([retro_clean, current_df], ignore_index=True, sort=False)
    combined = combined.drop_duplicates(subset=["gid"], keep="first")
    return combined


def prepare_game_data(raw_df):
    """Convert Retrosheet gameinfo rows into our master game frame."""
    df = raw_df.copy()
    # Parse date YYYYMMDD -> datetime
    df["date_game"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    df["year"] = df["date_game"].dt.year
    df["season"] = df["year"]  # MLB season = calendar year (no cross-year wraparound)

    # Filter to MIN_SEASON+ and games with valid scores
    df = df[df["year"] >= MIN_SEASON].copy()
    df["hruns"] = pd.to_numeric(df["hruns"], errors="coerce")
    df["vruns"] = pd.to_numeric(df["vruns"], errors="coerce")
    df = df.dropna(subset=["hruns", "vruns", "date_game"])
    df["hruns"] = df["hruns"].astype(int)
    df["vruns"] = df["vruns"].astype(int)

    # gametype: 'regular' / 'wildcard' / 'divisionseries' / 'lcs' / 'worldseries' / 'allstar'.
    # Drop All-Star + any unrecognized values; keep only games that count.
    if "gametype" not in df.columns:
        df["gametype"] = "regular"
    df["gametype"] = df["gametype"].fillna("regular").astype(str).str.lower()
    keep_types = {"regular", "wildcard", "divisionseries", "lcs", "worldseries", "playoff"}
    pre = len(df)
    df = df[df["gametype"].isin(keep_types)].copy()
    dropped = pre - len(df)
    if dropped:
        print(f"  Dropped {dropped} non-counting games (All-Star etc.).")

    # Map team codes -> canonical full names. Any unmapped code = surface a warning.
    df["home_team_name"]    = df["hometeam"].map(RETROSHEET_TEAM)
    df["visitor_team_name"] = df["visteam"].map(RETROSHEET_TEAM)
    unmapped_home = df.loc[df["home_team_name"].isna(), "hometeam"].unique()
    unmapped_away = df.loc[df["visitor_team_name"].isna(), "visteam"].unique()
    unmapped = sorted(set(unmapped_home) | set(unmapped_away))
    if unmapped:
        print(f"WARN: unmapped Retrosheet team codes (dropping {df['home_team_name'].isna().sum() + df['visitor_team_name'].isna().sum()} rows): {unmapped}")
    df = df.dropna(subset=["home_team_name", "visitor_team_name"]).copy()

    # Margins (home-team perspective)
    df["home_pts"] = df["hruns"]
    df["visitor_pts"] = df["vruns"]
    df["home_margin"] = df["hruns"] - df["vruns"]
    df["visitor_margin"] = -df["home_margin"]

    # Win flags
    df["home_win"] = (df["home_margin"] > 0).astype(int)
    df["visitor_win"] = (df["home_margin"] < 0).astype(int)
    # MLB has no ties in modern era - extra innings always determine a winner. (Pre-1969
    # there were occasional ties before suspended-game rules tightened.)
    df["is_tie"] = (df["home_margin"] == 0).astype(int)

    # Neutral site: a park that isn't the home team's main park that season and
    # hosted <=9 of its home games (Tokyo/London/Mexico City openers, 2020 bubble
    # postseason, weather relocations). Temporary homes with 10+ games count as home.
    if "site" not in df.columns:
        df["site"] = np.nan
    site = df["site"].fillna("?").astype(str)
    grp = [df["season"], df["hometeam"]]
    n_at_site = site.groupby(grp + [site]).transform("size")
    modal = site.groupby(grp).transform(lambda s: s.value_counts().idxmax())
    df["is_neutral"] = ((site != modal) & (n_at_site <= 9) & (site != "?")).astype(int)

    # First pitch (UTC ISO): the MLB Stats API's for current-year games,
    # Retrosheet's local start time converted by park otherwise.
    if "starttime" not in df.columns:
        df["starttime"] = np.nan
    api_fp = df["first_pitch"] if "first_pitch" in df.columns else pd.Series(np.nan, index=df.index)
    retro_fp = [_retro_first_pitch(d, t, s) for d, t, s in zip(df["date"], df["starttime"], df["site"])]
    df["first_pitch"] = api_fp.where(api_fp.notna(), pd.Series(retro_fp, index=df.index, dtype=object))

    # Sort + dedupe
    # gid breaks same-day ties: the default sort isn't stable, so same-day
    # games came out in a different order (and renumbered unique_game_id)
    # every run, rewriting the whole CSV daily (2026-10-15).
    df = df.drop_duplicates(subset=["gid"], keep="first").sort_values(["date_game", "gid"], kind="stable")

    # Date IDs
    df["grouped_date_id"] = df.groupby("date_game").ngroup() + 1
    df["unique_game_id"]  = np.arange(1, len(df) + 1)

    # Result strings for last-game display
    df["home_wl"]      = np.where(df["home_win"] == 1, "W", np.where(df["is_tie"] == 1, "T", "L"))
    df["visitor_wl"]   = np.where(df["visitor_win"] == 1, "W", np.where(df["is_tie"] == 1, "T", "L"))
    df["home_result"] = (
        df["home_wl"] + " " + df["home_pts"].astype(str) + "-" + df["visitor_pts"].astype(str)
        + " vs. " + df["visitor_team_name"]
    )
    df["visitor_result"] = (
        df["visitor_wl"] + " " + df["visitor_pts"].astype(str) + "-" + df["home_pts"].astype(str)
        + " @ " + df["home_team_name"]
    )

    out_cols = [
        "gid", "season", "year", "date_game",
        "visitor_team_name", "home_team_name",
        "visitor_pts", "home_pts",
        "visitor_margin", "home_margin",
        "visitor_win", "home_win", "is_tie",
        "grouped_date_id", "unique_game_id",
        "home_wl", "visitor_wl",
        "home_result", "visitor_result",
        "gametype", "is_neutral", "first_pitch",
    ]
    df = df[out_cols]
    df.to_csv(ALL_GAMES_CSV, index=False)
    print(f"  Prepared {len(df):,} games, {df['season'].min()}-{df['season'].max()}.")
    return df


# =========================================================
# WLS FAKERONJAN WLS SOLVER
# =========================================================

def _apply_margin_transform(margin, transform, cap):
    """Sign-preserving transform applied to (raw_margin - hca)."""
    m = np.asarray(margin, dtype=float)
    if transform == "raw":
        return m
    if transform == "cap":
        return np.clip(m, -cap, cap)
    raise ValueError(f"Unknown MARGIN_TRANSFORM: {transform}")


def _connected_components(teams, edges):
    """Find connected components in the team-game graph.
    teams: list of team names. edges: iterable of (home_name, away_name) tuples.
    Returns dict mapping team_name -> component_id (0-indexed)."""
    parent = {t: t for t in teams}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path compression
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for h, a in edges:
        union(h, a)

    # Map roots to component IDs
    roots = {}
    out = {}
    for t in teams:
        r = find(t)
        if r not in roots:
            roots[r] = len(roots)
        out[t] = roots[r]
    return out


def _neutral_mask(df):
    if "is_neutral" not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return df["is_neutral"].fillna(0).to_numpy().astype(bool)


# Mock games (2026-12, the fleet's shortened-season damping): every team-rating solve adds
# RIDGE_LAM mock games per team against an average opponent at a 0 margin, so a team keeps about
# E / (E + RIDGE_LAM) of its rating, E = its recency-weighted games in the window. RIDGE_LAM is 20% of a
# median team's full regular season of evidence in this window (E_full = 71.96 weighted games): a full season
# barely moves, a short one (or the first weeks of a season) is pulled toward average in proportion.
RIDGE_LAM = 14.392


def _with_mock_games(X, y, w, n_cols):
    """Append RIDGE_LAM-weighted rows pulling the first n_cols columns (team ratings) toward 0."""
    R = np.zeros((n_cols, X.shape[1]))
    R[np.arange(n_cols), np.arange(n_cols)] = 1.0
    return np.vstack([X, R]), np.concatenate([y, np.zeros(n_cols)]), np.concatenate([w, np.full(n_cols, RIDGE_LAM)])


def _solve_wls_od(window_df, hca, weighting_mode, season, hca_off_share=0.5):
    """
    Solve jointly for team BATTING + PITCHING ratings AND home-park run-
    environment factors. Each game contributes 2 rows:
      home_BAT - visitor_PIT + PARK[home] = home_runs - mu - hca * off_share
      visitor_BAT - home_PIT + PARK[home] = visitor_runs - mu + hca * def_share

    Adding PARK[home] to BOTH equations captures the well-known sabermetric
    fact that a park's run environment inflates / suppresses runs for the
    home AND visiting team equally (Coors' thin air helps every batter,
    Petco's marine layer hurts every batter, etc.). Modeling PARK as a
    separate latent variable disentangles "team's true offensive skill"
    from "team's home park's run environment" so the Rockies' BAT doesn't
    pick up Coors inflation that should be attributed to the park.

    Parameter layout: [BAT_1..n, PIT_1..n, PARK_1..n]. Constraints:
      • Per (component, league) zero-sum on BAT (existing - AL and NL
        each centered at zero within each connected component).
      • Per (component, league) zero-sum on PIT (existing).
      • Single GLOBAL zero-sum on PARK - an "average park" has factor 0,
        positive PARK = hitter's park (Coors / Yankee Stadium), negative
        PARK = pitcher's park (Petco / Marlins Park). Park environment is
        a physical property, not a league construct, so the constraint is
        cross-league.

    The main Rating is park-neutral by construction (home_margin = home -
    visitor + HCA, and PARK[home] appears on both sides of the margin so
    it cancels). After the downstream calibration delta, BAT + PIT still
    equals Rating exactly; PARK is reported separately.

    Where mu = league mean runs / team / game across the window - auto-
    computed from the data so MLB's ~4.5 runs/team/game scale is handled
    natively (vs DUNCAN's ~113 points/team/game).

    No half-equation cap (MARGIN_CAP operates on net margin in the main
    solver; the calibration delta downstream re-anchors BAT + PIT = Rating
    so the cap effectively carries through).
    """
    teams = sorted(set(window_df["home_team_name"]) | set(window_df["visitor_team_name"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_games = len(window_df)

    home_pts    = window_df["home_pts"].to_numpy(dtype=float)
    visitor_pts = window_df["visitor_pts"].to_numpy(dtype=float)
    weights     = window_df["date_weight"].to_numpy(dtype=float)
    home_names    = window_df["home_team_name"].to_numpy()
    visitor_names = window_df["visitor_team_name"].to_numpy()

    # Neutral-site games: no home edge and no home-park term
    hca_g = np.where(_neutral_mask(window_df), 0.0, hca)

    mu = (home_pts.sum() + visitor_pts.sum()) / (2 * n_games)
    h_off_share = float(hca_off_share)
    h_def_share = 1.0 - h_off_share

    # Connected components × era-aware league → one zero-sum anchor per side
    comp_map = _connected_components(teams, zip(home_names, visitor_names))
    league_lookup = {t: _team_league(t, season) for t in teams}
    anchor_groups = {}  # (comp_id, league) -> [teams]
    for t in teams:
        anchor_groups.setdefault((comp_map[t], league_lookup[t]), []).append(t)
    anchor_keys = sorted(anchor_groups.keys())

    # 2 rows per game + 2 zero-sum per (component, league) + 1 global PARK
    n_rows   = 2 * n_games + 2 * len(anchor_keys) + 1
    n_params = 3 * n_teams  # BAT, PIT, PARK
    X = np.zeros((n_rows, n_params))
    y = np.zeros(n_rows)
    w = np.zeros(n_rows)

    for i in range(n_games):
        h_idx = team_idx[home_names[i]]
        v_idx = team_idx[visitor_names[i]]
        # home_BAT - visitor_PIT + PARK[home] = home_runs - mu - hca*h_off_share
        X[2*i,     h_idx]                    = 1.0
        X[2*i,     n_teams + v_idx]          = -1.0
        if hca_g[i]:
            X[2*i,     2 * n_teams + h_idx]  = 1.0
        y_home = home_pts[i] - mu - hca_g[i] * h_off_share
        # visitor_BAT - home_PIT + PARK[home] = visitor_runs - mu + hca*h_def_share
        X[2*i + 1, v_idx]                    = 1.0
        X[2*i + 1, n_teams + h_idx]          = -1.0
        if hca_g[i]:
            X[2*i + 1, 2 * n_teams + h_idx]  = 1.0
        y_vis  = visitor_pts[i] - mu + hca_g[i] * h_def_share

        if weighting_mode == "wls":
            y[2*i]     = y_home
            y[2*i + 1] = y_vis
            w[2*i]     = weights[i]
            w[2*i + 1] = weights[i]
        else:
            raise ValueError(f"Unknown WEIGHTING_MODE: {weighting_mode}")

    # Zero-sum on BAT + PIT per (component, league)
    for k, key in enumerate(anchor_keys):
        bat_row = 2 * n_games + k
        pit_row = 2 * n_games + len(anchor_keys) + k
        for t in anchor_groups[key]:
            X[bat_row, team_idx[t]]              = 1.0
            X[pit_row, n_teams + team_idx[t]]    = 1.0
        y[bat_row] = 0.0
        y[pit_row] = 0.0
        w[bat_row] = 1.0e8
        w[pit_row] = 1.0e8

    # Global zero-sum on PARK (single constraint across all teams)
    park_row = 2 * n_games + 2 * len(anchor_keys)
    for i in range(n_teams):
        X[park_row, 2 * n_teams + i] = 1.0
    y[park_row] = 0.0
    w[park_row] = 1.0e8

    X, y, w = _with_mock_games(X, y, w, 2 * n_teams)

    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w
    sol, *_ = np.linalg.lstsq(Xw, yw, rcond=None)

    out = pd.DataFrame({
        "name":        teams,
        "rating_o":    sol[:n_teams],
        "rating_d":    sol[n_teams:2 * n_teams],
        "park_factor": sol[2 * n_teams:3 * n_teams],
    })
    return out


def _solve_wls(window_df, hca, weighting_mode, margin_transform, margin_cap, season):
    """
    Solve for team fakeronjan WLS ratings on a single rolling window.

    Zero-sum constraint is applied PER (connected component, league) - so AL and NL
    are independently centered at zero within each component. This prevents the small
    sample of inter-league games (6 WS games pre-1997, ~250 interleague + WS post-1997)
    from sloshing the cross-league baseline around. WS / interleague games still
    influence INDIVIDUAL ratings via the regression, just not league means.

    Components also handle MLB's 2020 COVID regional schedule cleanly.

    WLS via row-scaling: multiplying both X and y by sqrt(w_i) turns the weighted problem
    into an ordinary lstsq.
    """
    teams = sorted(set(window_df["home_team_name"]) | set(window_df["visitor_team_name"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_games = len(window_df)

    home_pts = window_df["home_pts"].to_numpy(dtype=float)
    visitor_pts = window_df["visitor_pts"].to_numpy(dtype=float)
    weights = window_df["date_weight"].to_numpy(dtype=float)
    home_names = window_df["home_team_name"].to_numpy()
    visitor_names = window_df["visitor_team_name"].to_numpy()

    # Connected components × era-aware league → one zero-sum anchor each
    comp_map = _connected_components(teams, zip(home_names, visitor_names))
    league_lookup = {t: _team_league(t, season) for t in teams}
    anchor_groups = {}  # (comp_id, league) -> [teams]
    for t in teams:
        anchor_groups.setdefault((comp_map[t], league_lookup[t]), []).append(t)
    anchor_keys = sorted(anchor_groups.keys())

    n_rows = n_games + len(anchor_keys)
    X = np.zeros((n_rows, n_teams))
    y = np.zeros(n_rows)
    w = np.zeros(n_rows)

    raw_margin = home_pts - visitor_pts - np.where(_neutral_mask(window_df), 0.0, hca)
    transformed = _apply_margin_transform(raw_margin, margin_transform, margin_cap)

    for i in range(n_games):
        X[i, team_idx[home_names[i]]] = 1.0
        X[i, team_idx[visitor_names[i]]] = -1.0

    if weighting_mode == "wls":
        y[:n_games] = transformed
        w[:n_games] = weights
    else:
        raise ValueError(f"Unknown WEIGHTING_MODE: {weighting_mode}")

    # One zero-sum row per (component, league) - AL and NL each centered at zero.
    for k, key in enumerate(anchor_keys):
        row = n_games + k
        for t in anchor_groups[key]:
            X[row, team_idx[t]] = 1.0
        y[row] = 0.0
        w[row] = 1.0e8

    X, y, w = _with_mock_games(X, y, w, n_teams)

    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w
    r, *_ = np.linalg.lstsq(Xw, yw, rcond=None)

    out = pd.DataFrame({"name": teams, "rating": r, "component": [comp_map[t] for t in teams]})
    out["rank"] = out["rating"].rank(ascending=False, method="min").astype(int)
    return out


def _window_for_season(season):
    """Fixed 155-game-day rolling window across all seasons.

    Why 155: ~75% of MLB's calendar regular season (~206 game-days in recent
    full years). This matches DUNCAN's calibration ratio (123 game-days = 75%
    of NBA's ~165 game-day RS), the fleet's best-calibrated model. Staying
    at ~75% keeps the window essentially within the current season at RS-end,
    so ratings track live form instead of blending in the prior year. A wider
    window (the previous 250 = ~120% of a season) pulled in ~half the prior
    season mid-year, making ratings sluggish and diluting single-season peaks.

    Why fixed not variable: short seasons (1981 strike, 1994 strike, 1995
    catch-up, 2020 COVID) used to get a proportionally shrunk window, which
    inflated tiny-sample ratings for whoever ran hot in those years.
    """
    return 155


_MIN_WINDOW = min(_window_for_season(s) for s in REGULAR_SEASON_GAMES)


# =========================================================
# RATING LOOP
# =========================================================

def compute_ratings(master_df, existing_ratings_df):
    """
    Compute per-game-day fakeronjan WLS power ratings using a fixed rolling window
    (155 game-days, ~75% of an MLB season; see _window_for_season). Skips dates already present in
    existing_ratings_df. Re-processes the most recent RECOMPUTE_TAIL_DAYS ranking_ids
    each run to absorb late-arriving data.
    """
    max_date_id = int(master_df["grouped_date_id"].max())
    min_date_id = _MIN_WINDOW

    if len(existing_ratings_df):
        all_ids = sorted(existing_ratings_df["ranking_id"].unique())
        if len(all_ids) > RECOMPUTE_TAIL_DAYS:
            tail_threshold = all_ids[-RECOMPUTE_TAIL_DAYS]
            n_dropped = int((existing_ratings_df["ranking_id"] >= tail_threshold).sum())
            existing_ratings_df = existing_ratings_df[
                existing_ratings_df["ranking_id"] < tail_threshold
            ].copy()
            print(f"  Re-processing tail {RECOMPUTE_TAIL_DAYS} game-days "
                  f"({n_dropped:,} rows dropped from ratings cache).")
        max_ranked = int(existing_ratings_df["ranking_id"].max()) if len(existing_ratings_df) else -1
        min_ranked = int(existing_ratings_df["ranking_id"].min()) if len(existing_ratings_df) else -1
    else:
        max_ranked, min_ranked = -1, -1

    print("Running GRIFFEY ratings for new data...")
    new_frames = []

    # Per-game-day -> season lookup for window sizing
    rid_to_season = (
        master_df.sort_values("grouped_date_id")
                 .drop_duplicates("grouped_date_id", keep="last")
                 .set_index("grouped_date_id")["season"]
                 .to_dict()
    )

    last_printed_ym = None
    for i in range(min_date_id, max_date_id + 1):
        if min_ranked <= i <= max_ranked:
            continue

        season_for_window = rid_to_season.get(i)
        if season_for_window is None:
            prior_ids = [k for k in rid_to_season if k < i]
            season_for_window = rid_to_season[max(prior_ids)] if prior_ids else MIN_SEASON
        window_size = _window_for_season(season_for_window)

        # Per-season window-fill gate - don't publish until this season's window is full.
        if i < window_size:
            continue

        window = master_df[
            (master_df["grouped_date_id"] >= i - (window_size - 1)) &
            (master_df["grouped_date_id"] <= i)
        ].copy()

        window["date_weight"] = (window["grouped_date_id"] - i + window_size) / window_size

        current_date = window["date_game"].max()
        season = window["season"].max()

        # Throttled progress: print once per month rather than per game-day
        current_ym = (current_date.year, current_date.month)
        if current_ym != last_printed_ym:
            pct = (i - min_date_id) / max(1, max_date_id - min_date_id) * 100
            print(f"  Ratings: {current_date.strftime('%B %Y')} ({pct:.0f}% complete)")
            last_printed_ym = current_ym

        try:
            ranked = _solve_wls(
                window,
                hca=HOME_COURT_ADJUSTMENT,
                weighting_mode=WEIGHTING_MODE,
                margin_transform=MARGIN_TRANSFORM,
                margin_cap=MARGIN_CAP,
                season=season,
            )
            ranked_od = _solve_wls_od(
                window,
                hca=HOME_COURT_ADJUSTMENT,
                weighting_mode=WEIGHTING_MODE,
                season=season,
            )
        except Exception as e:
            print(f"  [skip] grouped_date_id {i} ({current_date.date()}): {e}")
            continue

        ranked = ranked.merge(ranked_od, on="name", how="left")
        # Calibrate so BAT + PIT = Rating exactly. Shift each team's
        # (BAT_raw, PIT_raw) by a per-team delta. The split's shape
        # (BAT - PIT) is preserved; only the absolute level is anchored
        # to the main rating. Main solver's MARGIN_CAP carries through.
        # park_factor is independent of BAT/PIT and isn't touched by the
        # calibration - it stays in raw run units (negative = pitcher's
        # park, positive = hitter's park).
        delta = (ranked["rating"] - ranked["rating_o"] - ranked["rating_d"]) / 2.0
        ranked["rating_o"] = ranked["rating_o"] + delta
        ranked["rating_d"] = ranked["rating_d"] + delta
        ranked["rank_o"] = ranked["rating_o"].rank(ascending=False, method="min").astype(int)
        ranked["rank_d"] = ranked["rating_d"].rank(ascending=False, method="min").astype(int)
        ranked["park_factor_rank"] = ranked["park_factor"].rank(ascending=False, method="min").astype(int)
        ranked["ranking_date"] = current_date
        ranked["ranking_id"]   = i
        ranked["season"]       = season
        new_frames.append(ranked)

    if new_frames:
        ratings_df = pd.concat([existing_ratings_df] + new_frames, axis=0, sort=False).reset_index(drop=True)
    else:
        ratings_df = existing_ratings_df.copy()
    ratings_df.sort_values(["ranking_id", "name"], inplace=True)
    ratings_df.drop_duplicates(keep="first", inplace=True)
    ratings_df["ranking_date"] = pd.to_datetime(ratings_df["ranking_date"]).dt.date

    # MLB cache is large but compressible - use gzip like MESSI
    ratings_df.to_csv("griffey_ratings.csv.gz", index=False, compression="gzip")
    print(f"griffey_ratings.csv.gz saved ({len(ratings_df):,} rows)")
    return ratings_df


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    # Load Retrosheet historical data (cached locally to avoid hammering each run)
    if os.path.exists(LOADED_GAMES_CSV):
        raw = pd.read_csv(LOADED_GAMES_CSV, low_memory=False)
        print(f"Loaded {len(raw):,} games from local cache.")
    else:
        raw = fetch_retrosheet()
        raw.to_csv(LOADED_GAMES_CSV, index=False)
        print(f"Cached raw games to {LOADED_GAMES_CSV}")

    # Add current-year data from MLB Stats API (Retrosheet only updates annually).
    current_year = datetime.now().year
    try:
        current = fetch_mlb_stats_api(current_year)
        raw = merge_game_sources(raw, current)
        print(f"  Combined dataset: {len(raw):,} games.")
    except Exception as e:
        print(f"  WARN: MLB Stats API fetch failed ({e}). Continuing with Retrosheet only.")
    fetch_mlb_schedule(current_year)   # a failure here should fail the run, not go stale

    master = prepare_game_data(raw)
    print(f"\nMargin sanity: mean home margin = {master['home_margin'].mean():+.3f}, home win rate = {master['home_win'].mean()*100:.1f}%")

    # Ratings (incremental - load existing cache if present)
    try:
        existing_ratings = pd.read_csv("griffey_ratings.csv.gz")
    except FileNotFoundError:
        existing_ratings = pd.DataFrame(columns=["ranking_id", "ranking_date", "season", "name", "rating", "rank"])
    ratings = compute_ratings(master, existing_ratings)

    # Quick smoke: top 10 at latest snapshot
    latest_id = ratings["ranking_id"].max()
    latest = ratings[ratings["ranking_id"] == latest_id].sort_values("rating", ascending=False)
    print(f"\nTop 10 at latest snapshot ({ratings[ratings['ranking_id']==latest_id]['ranking_date'].iloc[0]}):")
    print(latest.head(10)[["rank", "name", "rating"]].to_string(index=False))
