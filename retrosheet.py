"""
Retrosheet data access layer.
Loads raw CSVs, filters to modern era, computes derived stats,
and exposes clean DataFrames for dashboard consumption.
"""

from __future__ import annotations

import datetime
import re
import warnings
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import pyarrow.parquet as pq

RAW_DIR = Path(__file__).parent / "data_files" / "retrosheet"
MODERN_START = 2020  # default cutoff year
HISTORICAL_START = 2000  # earliest supported Retrosheet season
_GID_PATTERN = re.compile(r"^[A-Z]{3}(\d{8})\d$")

_WARNED_FUTURE_RANGES: set[tuple[str, int, int]] = set()
_VALIDATION_CACHE: dict[tuple, None] = {}


class SeasonCoverageError(ValueError):
    """Raised when requested seasons fall outside coverage or fail integrity checks."""


def clear_validation_cache() -> None:
    """Clear cached season validation results."""
    _VALIDATION_CACHE.clear()


def _file_signature(path: Path) -> tuple[str, int, int] | None:
    if not path.exists():
        return None
    stat = path.stat()
    return (str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def _warn_future_once(loader_name: str, req_min: int, req_max: int, message: str) -> None:
    key = (loader_name, req_min, req_max)
    if key in _WARNED_FUTURE_RANGES:
        return
    _WARNED_FUTURE_RANGES.add(key)
    warnings.warn(message, UserWarning, stacklevel=3)


def available_seasons() -> list[int]:
    """Return sorted seasons available in historical and current gameinfo parquet files."""
    gi_primary = RAW_DIR / "gameinfo.parquet"
    if not gi_primary.exists():
        raise SeasonCoverageError(f"Missing required table 'gameinfo': {gi_primary}")
    seasons: set[int] = set()
    for path in (gi_primary, RAW_DIR / "gameinfo_current.parquet"):
        if not path.exists():
            continue
        col_names = pq.read_schema(path).names
        if "season" not in col_names:
            raise SeasonCoverageError(f"Missing required column 'season' in {path}")
        s = pd.to_numeric(pd.read_parquet(path, columns=["season"])["season"], errors="coerce")
        seasons.update(int(v) for v in s.dropna().unique())
    if not seasons:
        raise SeasonCoverageError(f"No valid seasons found in gameinfo files under {RAW_DIR}")
    return sorted(seasons)


def latest_available_season() -> int:
    """Return latest season present in gameinfo parquet files (independent of system clock)."""
    return available_seasons()[-1]


def _resolve_season_bounds(
    loader_name: str, min_year: int, max_year: int
) -> Optional[tuple[int, int]]:
    """Validate and clamp requested [min_year, max_year] against available data.

    Returns None when the requested range should yield a schema-preserving empty DataFrame.
    """
    if min_year < HISTORICAL_START:
        raise SeasonCoverageError(
            f"{loader_name}: requested season {min_year} is below minimum supported "
            f"historical season {HISTORICAL_START}."
        )
    if min_year > max_year:
        return None
    latest = latest_available_season()
    if min_year > latest:
        _warn_future_once(
            loader_name,
            min_year,
            max_year,
            f"{loader_name}: requested season range {min_year}-{max_year} starts after "
            f"latest available season {latest}; returning empty DataFrame.",
        )
        return None
    if max_year > latest:
        _warn_future_once(
            loader_name,
            min_year,
            max_year,
            f"{loader_name}: requested upper bound {max_year} exceeds latest available "
            f"season {latest}; clamping to {latest}.",
        )
        return (min_year, latest)
    return (min_year, max_year)


def _read_table_for_validation(
    primary: Path,
    supplement: Path,
    columns: list[str],
    *,
    table_name: str,
    fallback_fn: Optional[Callable[[], pd.DataFrame]] = None,
) -> pd.DataFrame:
    if not primary.exists():
        raise SeasonCoverageError(f"Missing required table '{table_name}': {primary}")
    primary_cols = pq.read_schema(primary).names
    missing = [c for c in columns if c not in primary_cols]
    if missing:
        raise SeasonCoverageError(
            f"Missing required column(s) {missing} in table '{table_name}': {primary}"
        )
    hist = pd.read_parquet(primary, columns=columns)
    for col in hist.select_dtypes("category").columns.tolist():
        hist[col] = hist[col].astype(object)
    hist["_is_current"] = False

    supp_df: Optional[pd.DataFrame] = None
    if supplement.exists():
        supp_cols = pq.read_schema(supplement).names
        missing_supp = [c for c in columns if c not in supp_cols]
        if missing_supp:
            raise SeasonCoverageError(
                f"Missing required column(s) {missing_supp} in current table "
                f"'{table_name}': {supplement}"
            )
        supp_df = pd.read_parquet(supplement, columns=columns)
        for col in supp_df.select_dtypes("category").columns.tolist():
            supp_df[col] = supp_df[col].astype(object)
    elif fallback_fn is not None:
        raw_supp = fallback_fn()
        if not raw_supp.empty:
            missing_fb = [c for c in columns if c not in raw_supp.columns]
            if missing_fb:
                raise SeasonCoverageError(
                    f"Missing required column(s) {missing_fb} in supplement fallback "
                    f"for table '{table_name}'."
                )
            supp_df = raw_supp[columns].copy()
            for col in supp_df.select_dtypes("category").columns.tolist():
                supp_df[col] = supp_df[col].astype(object)

    if supp_df is not None and not supp_df.empty:
        supp_df["_is_current"] = True
        return pd.concat([hist, supp_df], ignore_index=True)
    return hist


def validate_season_coverage(min_year: int, max_year: int) -> None:
    """Validate integrity of requested [min_year, max_year] seasons across Retrosheet tables.

    Historical rows enforce hard run cross-checks; current/supplement rows only warn.
    Results are cached using resolved file path, size, and mtime_ns.
    """
    gi_p, gi_c = RAW_DIR / "gameinfo.parquet", RAW_DIR / "gameinfo_current.parquet"
    ts_p, ts_c = RAW_DIR / "teamstats.parquet", RAW_DIR / "teamstats_current.parquet"
    bat_p, bat_c = RAW_DIR / "batting.parquet", RAW_DIR / "batting_current.parquet"
    pit_p, pit_c = RAW_DIR / "pitching.parquet", RAW_DIR / "pitching_current.parquet"

    cache_key = (
        min_year,
        max_year,
        _file_signature(gi_p),
        _file_signature(gi_c),
        _file_signature(ts_p),
        _file_signature(ts_c),
        _file_signature(bat_p),
        _file_signature(bat_c),
        _file_signature(pit_p),
        _file_signature(pit_c),
    )
    if cache_key in _VALIDATION_CACHE:
        return

    gi = _read_table_for_validation(
        gi_p,
        gi_c,
        ["gid", "date", "season", "vruns", "hruns"],
        table_name="gameinfo",
    )
    gi["season"] = pd.to_numeric(gi["season"], errors="coerce")
    gi = gi[(gi["season"] >= min_year) & (gi["season"] <= max_year)].copy()

    ts = _read_table_for_validation(
        ts_p,
        ts_c,
        ["gid", "date", "b_r", "p_r"],
        table_name="teamstats",
        fallback_fn=_teamstats_from_supplements,
    )

    def _fast_season(series: pd.Series) -> pd.Series:
        if pd.api.types.is_integer_dtype(series):
            return series // 10000
        return _extract_year(series)

    ts["_season"] = _fast_season(ts["date"])
    ts = ts[(ts["_season"] >= min_year) & (ts["_season"] <= max_year)].copy()

    bat = _read_table_for_validation(
        bat_p,
        bat_c,
        ["gid", "date", "b_r"],
        table_name="batting",
    )
    bat["_season"] = _fast_season(bat["date"])
    bat = bat[(bat["_season"] >= min_year) & (bat["_season"] <= max_year)].copy()

    pit = _read_table_for_validation(
        pit_p,
        pit_c,
        ["gid", "date", "p_r"],
        table_name="pitching",
    )
    pit["_season"] = _fast_season(pit["date"])
    pit = pit[(pit["_season"] >= min_year) & (pit["_season"] <= max_year)].copy()

    # 1. Duplicate GIDs in gameinfo
    dup_mask = gi["gid"].duplicated(keep=False)
    if dup_mask.any():
        bad = gi.loc[dup_mask, ["season", "gid"]].head(5).to_dict("records")
        raise SeasonCoverageError(
            f"seasons={min_year}-{max_year} check=duplicate_gid expected=0 "
            f"actual={int(dup_mask.sum())} sample={bad}"
        )

    # 2. Malformed GIDs in gameinfo
    gid_str = gi["gid"].astype(str)
    bad_gid_mask = ~gid_str.str.match(_GID_PATTERN)
    if bad_gid_mask.any():
        bad = gid_str[bad_gid_mask].head(5).tolist()
        raise SeasonCoverageError(
            f"seasons={min_year}-{max_year} check=malformed_gid expected=0 "
            f"actual={int(bad_gid_mask.sum())} sample={bad}"
        )

    # 3. GID season/date agreement with season/date
    if not gi.empty:
        ext_date = gid_str.str[3:11]
        gi_date = _parse_retrodate(gi["date"]).dt.strftime("%Y%m%d")
        date_mm = ext_date != gi_date
        if date_mm.any():
            bad_season = int(gi.loc[date_mm, "season"].iloc[0])
            raise SeasonCoverageError(
                f"season={bad_season} check=gid_date_mismatch expected=0 "
                f"actual={int(date_mm.sum())} "
                f"sample_gid={gid_str[date_mm].iloc[0]}"
            )
        ext_season = pd.to_numeric(ext_date.str[:4], errors="coerce")
        season_mm = ext_season != gi["season"]
        if season_mm.any():
            bad_season = int(gi.loc[season_mm, "season"].iloc[0])
            raise SeasonCoverageError(
                f"season={bad_season} check=gid_season_mismatch expected=0 "
                f"actual={int(season_mm.sum())} "
                f"sample_gid={gid_str[season_mm].iloc[0]}"
            )

    # 4. GID sets agree across gameinfo, teamstats, batting, pitching
    g_gi = set(gi["gid"].astype(str))
    for name, frame in (("teamstats", ts), ("batting", bat), ("pitching", pit)):
        g_other = set(frame["gid"].astype(str))
        if g_gi != g_other:
            missing_in_other = len(g_gi - g_other)
            extra_in_other = len(g_other - g_gi)
            raise SeasonCoverageError(
                f"seasons={min_year}-{max_year} check=gid_set_parity[{name}] "
                f"expected={len(g_gi)} actual={len(g_other)} "
                f"missing={missing_in_other} extra={extra_in_other}"
            )

    # 5. Exactly two teamstats rows per game
    if not ts.empty:
        ts_counts = ts.groupby("gid", observed=True).size()
        bad_counts = ts_counts[ts_counts != 2]
        if not bad_counts.empty:
            sample_gid = str(bad_counts.index[0])
            raise SeasonCoverageError(
                f"seasons={min_year}-{max_year} check=teamstats_rows_per_game "
                f"expected=2 actual={int(bad_counts.iloc[0])} "
                f"bad_games={len(bad_counts)} sample_gid={sample_gid}"
            )

    # 6. Run cross-checks (hard for historical, warning-only for current/supplement)
    if not gi.empty:
        gi_idx = gi.assign(
            _gid=gi["gid"].astype(str),
            _tot=pd.to_numeric(gi["vruns"], errors="coerce")
            + pd.to_numeric(gi["hruns"], errors="coerce"),
        ).set_index("_gid")

        checks = [
            ("teamstats.b_r", ts, "b_r"),
            ("teamstats.p_r", ts, "p_r"),
            ("batting.b_r", bat, "b_r"),
            ("pitching.p_r", pit, "p_r"),
        ]
        for label, frame, col in checks:
            f_gid = frame["gid"].astype(str)
            f_vals = pd.to_numeric(frame[col], errors="coerce")
            sums = f_vals.groupby(f_gid, observed=True).sum()
            is_curr_src = frame["_is_current"].groupby(f_gid, observed=True).any()
            aligned_sum = sums.reindex(gi_idx.index)
            diff = (gi_idx["_tot"] - aligned_sum).abs()
            mm_mask = diff.isna() | (diff > 1e-9)
            if not mm_mask.any():
                continue
            mm_gids = gi_idx.index[mm_mask]
            is_curr_game = gi_idx.loc[mm_gids, "_is_current"] | is_curr_src.reindex(
                mm_gids, fill_value=False
            )
            hist_gids = mm_gids[~is_curr_game]
            if len(hist_gids) > 0:
                sample = str(hist_gids[0])
                season = int(gi_idx.loc[sample, "season"])
                expected = gi_idx.loc[sample, "_tot"]
                actual = aligned_sum.loc[sample]
                raise SeasonCoverageError(
                    f"season={season} check=run_crosscheck[{label}] "
                    f"expected={expected} actual={actual} "
                    f"mismatched_games={len(hist_gids)} sample_gid={sample}"
                )
            curr_gids = mm_gids[is_curr_game]
            if len(curr_gids) > 0:
                sample = str(curr_gids[0])
                season = int(gi_idx.loc[sample, "season"])
                expected = gi_idx.loc[sample, "_tot"]
                actual = aligned_sum.loc[sample]
                warnings.warn(
                    f"Current-season run mismatch in season={season} check={label}: "
                    f"expected={expected} actual={actual} "
                    f"mismatched_games={len(curr_gids)} sample_gid={sample}",
                    UserWarning,
                    stacklevel=3,
                )

    _VALIDATION_CACHE[cache_key] = None


# ---------------------------------------------------------------------------
# Team name lookup (Retrosheet 3-letter codes → full franchise names)
# ---------------------------------------------------------------------------
TEAM_NAMES: dict[str, str] = {
    "ANA": "Angels",
    "ARI": "Diamondbacks",
    "ATH": "Athletics",
    "ATL": "Braves",
    "BAL": "Orioles",
    "BOS": "Red Sox",
    "CHA": "White Sox",
    "CHN": "Cubs",
    "CIN": "Reds",
    "CLE": "Guardians",
    "COL": "Rockies",
    "DET": "Tigers",
    "HOU": "Astros",
    "KCA": "Royals",
    "LAN": "Dodgers",
    "MIA": "Marlins",
    "MIL": "Brewers",
    "MIN": "Twins",
    "MON": "Expos",
    "NYA": "Yankees",
    "NYN": "Mets",
    "OAK": "Athletics",
    "PHI": "Phillies",
    "PIT": "Pirates",
    "SDN": "Padres",
    "SEA": "Mariners",
    "SFN": "Giants",
    "SLN": "Cardinals",
    "TBA": "Rays",
    "TEX": "Rangers",
    "TOR": "Blue Jays",
    "WAS": "Nationals",
    "WSN": "Nationals",
    "FLO": "Marlins",
    "CAL": "Angels",
    "TBD": "Rays",
}


def _team_name(code: str) -> str:
    """Return full team name, falling back to the code if not mapped."""
    return TEAM_NAMES.get(str(code).upper(), code)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_retrodate(series: pd.Series) -> pd.Series:
    """Convert YYYYMMDD integer dates to datetime."""
    return pd.to_datetime(series.astype(str), format="%Y%m%d", errors="coerce")


def _extract_year(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str[:4], errors="coerce")


def _read_with_supplement(primary: Path, supplement: Path) -> pd.DataFrame:
    """Load a parquet file, optionally concat a supplement if it exists."""
    df = pd.read_parquet(primary)
    if supplement.exists():
        supp = pd.read_parquet(supplement)
        # Cast category columns in the primary back to object so concat works.
        cat_cols = df.select_dtypes("category").columns.tolist()
        for col in cat_cols:
            df[col] = df[col].astype(object)
        df = pd.concat([df, supp], ignore_index=True)
    return df


# ---------------------------------------------------------------------------
# Game Info
# ---------------------------------------------------------------------------


def load_gameinfo(
    min_year: int = MODERN_START, max_year: int = datetime.date.today().year
) -> pd.DataFrame:
    """
    Loads gameinfo.csv and returns one row per game with key fields.
    Filters to regular-season games within [min_year, max_year].
    """
    bounds = _resolve_season_bounds("load_gameinfo", min_year, max_year)
    if bounds is not None:
        min_year, max_year = bounds
        validate_season_coverage(min_year, max_year)
    else:
        min_year, max_year = 1, 0
    df = _read_with_supplement(RAW_DIR / "gameinfo.parquet", RAW_DIR / "gameinfo_current.parquet")
    df["season"] = pd.to_numeric(df["season"], errors="coerce")
    df = df[(df["season"] >= min_year) & (df["season"] <= max_year)]
    df["date"] = _parse_retrodate(df["date"])
    df["vruns"] = pd.to_numeric(df["vruns"], errors="coerce")
    df["hruns"] = pd.to_numeric(df["hruns"], errors="coerce")
    df["attendance"] = pd.to_numeric(df["attendance"], errors="coerce")
    df["temp"] = pd.to_numeric(df["temp"], errors="coerce")
    df["windspeed"] = pd.to_numeric(df["windspeed"], errors="coerce")
    df["total_runs"] = df["vruns"] + df["hruns"]
    df["run_diff"] = df["hruns"] - df["vruns"]  # positive = home win margin
    for col in ("visteam", "hometeam", "wteam", "lteam"):
        if col in df.columns:
            df[col] = df[col].map(_team_name)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Team Stats (per game)
# ---------------------------------------------------------------------------

_TEAMSTATS_COLS = [
    "gid",
    "team",
    "stattype",
    "b_pa",
    "b_ab",
    "b_r",
    "b_h",
    "b_d",
    "b_t",
    "b_hr",
    "b_rbi",
    "b_sh",
    "b_sf",
    "b_hbp",
    "b_w",
    "b_iw",
    "b_k",
    "b_sb",
    "b_cs",
    "b_gdp",
    "p_ipouts",
    "p_bfp",
    "p_h",
    "p_hr",
    "p_r",
    "p_er",
    "p_w",
    "p_iw",
    "p_k",
    "p_hbp",
    "p_wp",
    "p_bk",
    "d_po",
    "d_a",
    "d_e",
    "d_dp",
    "date",
    "vishome",
    "opp",
    "win",
    "loss",
    "tie",
    "gametype",
]


def _teamstats_from_supplements() -> pd.DataFrame:
    """Aggregate batting_current + pitching_current into team-per-game rows.

    Used when teamstats_current.parquet is absent so load_teamstats can
    include the current season without a full retrosheet rebuild.
    """
    bat_path = RAW_DIR / "batting_current.parquet"
    if not bat_path.exists():
        return pd.DataFrame()
    bat = pd.read_parquet(bat_path)
    group_keys = [
        c for c in ["gid", "team", "date", "vishome", "opp", "win", "loss"] if c in bat.columns
    ]
    agg_cols = {
        c: (c, "sum")
        for c in [
            "b_pa",
            "b_ab",
            "b_r",
            "b_h",
            "b_d",
            "b_t",
            "b_hr",
            "b_rbi",
            "b_w",
            "b_k",
            "b_sb",
            "b_hbp",
            "b_sf",
        ]
        if c in bat.columns
    }
    bat_agg = bat.groupby(group_keys, as_index=False).agg(**agg_cols)

    pit_path = RAW_DIR / "pitching_current.parquet"
    if pit_path.exists():
        pit = pd.read_parquet(pit_path)
        pit_agg_cols = {
            c: (c, "sum")
            for c in [
                "p_ipouts",
                "p_h",
                "p_hr",
                "p_r",
                "p_er",
                "p_w",
                "p_k",
                "p_hbp",
                "p_wp",
                "p_bk",
            ]
            if c in pit.columns
        }
        pit_agg = pit.groupby(["gid", "team"], as_index=False).agg(**pit_agg_cols)
        result = bat_agg.merge(pit_agg, on=["gid", "team"], how="left")
    else:
        result = bat_agg

    result["stattype"] = "game"
    return result


def load_teamstats(
    min_year: int = MODERN_START, max_year: int = datetime.date.today().year
) -> pd.DataFrame:
    """
    Loads teamstats.csv (value rows only), filters to regular season,
    and computes derived rate stats (BA, OBP, SLG, OPS, ERA, WHIP, etc.).
    Returns one row per team per game.
    """
    bounds = _resolve_season_bounds("load_teamstats", min_year, max_year)
    if bounds is not None:
        min_year, max_year = bounds
        validate_season_coverage(min_year, max_year)
    else:
        min_year, max_year = 1, 0
    df = _read_with_supplement(RAW_DIR / "teamstats.parquet", RAW_DIR / "teamstats_current.parquet")
    # If teamstats_current.parquet hasn't been built yet, fall back to aggregating
    # from the individual batting/pitching current supplements.
    if not (RAW_DIR / "teamstats_current.parquet").exists():
        _cur = _teamstats_from_supplements()
        if not _cur.empty:
            df = pd.concat([df, _cur], ignore_index=True)
    cols = [c for c in _TEAMSTATS_COLS if c in df.columns]
    df["date"] = _parse_retrodate(df["date"])
    df["season"] = _extract_year(df["date"].dt.strftime("%Y%m%d"))
    df = df[(df["season"] >= min_year) & (df["season"] <= max_year)]

    # Numeric coerce
    num_cols = [
        c
        for c in cols
        if c not in ("gid", "team", "stattype", "vishome", "opp", "gametype", "date")
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # ----- Derived batting stats -----
    df["ip"] = df["p_ipouts"] / 3
    df["singles"] = df["b_h"] - df["b_d"] - df["b_t"] - df["b_hr"]
    # BA
    df["ba"] = (df["b_h"] / df["b_ab"]).round(3)
    # OBP = (H + BB + HBP) / (AB + BB + HBP + SF)
    df["obp"] = (
        (df["b_h"] + df["b_w"] + df["b_hbp"])
        / (df["b_ab"] + df["b_w"] + df["b_hbp"] + df["b_sf"].fillna(0))
    ).round(3)
    # SLG = (1B + 2*2B + 3*3B + 4*HR) / AB
    df["slg"] = (
        (df["singles"] + 2 * df["b_d"] + 3 * df["b_t"] + 4 * df["b_hr"]) / df["b_ab"]
    ).round(3)
    df["ops"] = (df["obp"] + df["slg"]).round(3)

    # ----- Derived pitching stats -----
    ip_safe = df["ip"].where(df["ip"] > 0)
    bb_safe = pd.to_numeric(df["p_w"], errors="coerce").where(
        pd.to_numeric(df["p_w"], errors="coerce") > 0
    )
    df["era"] = (9 * df["p_er"] / ip_safe).round(2)
    df["whip"] = ((df["p_h"] + df["p_w"]) / ip_safe).round(3)
    df["k9"] = (9 * df["p_k"] / ip_safe).round(2)
    df["bb9"] = (9 * df["p_w"] / ip_safe).round(2)
    df["k_bb"] = (pd.to_numeric(df["p_k"], errors="coerce") / bb_safe).round(2)
    df["hr9"] = (9 * df["p_hr"] / ip_safe).round(2)
    df["team"] = df["team"].map(_team_name)

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Batting (individual)
# ---------------------------------------------------------------------------

_BAT_COLS = [
    "gid",
    "id",
    "team",
    "stattype",
    "b_pa",
    "b_ab",
    "b_r",
    "b_h",
    "b_d",
    "b_t",
    "b_hr",
    "b_rbi",
    "b_w",
    "b_k",
    "b_sb",
    "b_hbp",
    "b_sf",
    "date",
    "vishome",
    "opp",
    "win",
    "loss",
    "gametype",
]


def load_batting(
    min_year: int = MODERN_START, max_year: int = datetime.date.today().year
) -> pd.DataFrame:
    bounds = _resolve_season_bounds("load_batting", min_year, max_year)
    if bounds is not None:
        min_year, max_year = bounds
        validate_season_coverage(min_year, max_year)
    else:
        min_year, max_year = 1, 0
    df = _read_with_supplement(RAW_DIR / "batting.parquet", RAW_DIR / "batting_current.parquet")
    cols = [c for c in _BAT_COLS if c in df.columns]
    df["date"] = _parse_retrodate(df["date"])
    df["season"] = _extract_year(df["date"].dt.strftime("%Y%m%d"))
    df = df[(df["season"] >= min_year) & (df["season"] <= max_year)]
    num_cols = [
        c
        for c in cols
        if c not in ("gid", "id", "team", "stattype", "vishome", "opp", "gametype", "date")
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["team"] = df["team"].map(_team_name)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Pitching (individual)
# ---------------------------------------------------------------------------

_PITCH_COLS = [
    "gid",
    "id",
    "team",
    "stattype",
    "p_ipouts",
    "p_bfp",
    "p_h",
    "p_hr",
    "p_r",
    "p_er",
    "p_w",
    "p_iw",
    "p_k",
    "p_hbp",
    "p_wp",
    "p_bk",
    "p_gs",
    "p_gf",
    "p_cg",
    "wp",
    "lp",
    "save",
    "date",
    "vishome",
    "opp",
    "win",
    "loss",
    "gametype",
]


def load_pitching(
    min_year: int = MODERN_START, max_year: int = datetime.date.today().year
) -> pd.DataFrame:
    bounds = _resolve_season_bounds("load_pitching", min_year, max_year)
    if bounds is not None:
        min_year, max_year = bounds
        validate_season_coverage(min_year, max_year)
    else:
        min_year, max_year = 1, 0
    df = _read_with_supplement(RAW_DIR / "pitching.parquet", RAW_DIR / "pitching_current.parquet")
    cols = [c for c in _PITCH_COLS if c in df.columns]
    df["date"] = _parse_retrodate(df["date"])
    df["season"] = _extract_year(df["date"].dt.strftime("%Y%m%d"))
    df = df[(df["season"] >= min_year) & (df["season"] <= max_year)]
    num_cols = [
        c
        for c in cols
        if c
        not in (
            "gid",
            "id",
            "team",
            "stattype",
            "vishome",
            "opp",
            "gametype",
            "date",
            "wp",
            "lp",
            "save",
        )
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ip"] = df["p_ipouts"] / 3
    ip_safe = df["ip"].where(df["ip"] > 0)
    df["era"] = (9 * df["p_er"] / ip_safe).round(2)
    df["whip"] = ((df["p_h"] + df["p_w"]) / ip_safe).round(3)
    df["k9"] = (9 * df["p_k"] / ip_safe).round(2)
    df["team"] = df["team"].map(_team_name)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Player registry
# ---------------------------------------------------------------------------


def load_players(
    min_year: int = MODERN_START, max_year: int = datetime.date.today().year
) -> pd.DataFrame:
    bounds = _resolve_season_bounds("load_players", min_year, max_year)
    if bounds is not None:
        min_year, max_year = bounds
    else:
        min_year, max_year = 1, 0
    df = _read_with_supplement(
        RAW_DIR / "allplayers.parquet", RAW_DIR / "allplayers_current.parquet"
    )
    df["season"] = pd.to_numeric(df["season"], errors="coerce")
    df = df[(df["season"] >= min_year) & (df["season"] <= max_year)]
    df["full_name"] = df["first"] + " " + df["last"]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Season aggregations (cached)
# ---------------------------------------------------------------------------


def season_team_batting(
    min_year: int = MODERN_START, max_year: int = datetime.date.today().year
) -> pd.DataFrame:
    """Aggregate team batting stats by season."""
    df = load_teamstats(min_year, max_year)
    agg = (
        df.groupby(["season", "team"])
        .agg(
            G=("b_ab", "count"),
            PA=("b_pa", "sum"),
            AB=("b_ab", "sum"),
            R=("b_r", "sum"),
            H=("b_h", "sum"),
            doubles=("b_d", "sum"),
            triples=("b_t", "sum"),
            HR=("b_hr", "sum"),
            RBI=("b_rbi", "sum"),
            BB=("b_w", "sum"),
            K=("b_k", "sum"),
            SB=("b_sb", "sum"),
        )
        .reset_index()
    )
    agg["singles"] = agg["H"] - agg["doubles"] - agg["triples"] - agg["HR"]
    agg["BA"] = (agg["H"] / agg["AB"]).round(3)
    agg["SLG"] = (
        (agg["singles"] + 2 * agg["doubles"] + 3 * agg["triples"] + 4 * agg["HR"]) / agg["AB"]
    ).round(3)
    agg["OPS"] = agg["SLG"]  # simplified without OBP denominator at aggregate level
    return agg


def season_team_pitching(
    min_year: int = MODERN_START, max_year: int = datetime.date.today().year
) -> pd.DataFrame:
    """Aggregate team pitching stats by season."""
    df = load_teamstats(min_year, max_year)
    agg = (
        df.groupby(["season", "team"])
        .agg(
            G=("p_ipouts", "count"),
            IPouts=("p_ipouts", "sum"),
            HA=("p_h", "sum"),
            HRA=("p_hr", "sum"),
            RA=("p_r", "sum"),
            ER=("p_er", "sum"),
            BB=("p_w", "sum"),
            SO=("p_k", "sum"),
            WP=("p_wp", "sum"),
        )
        .reset_index()
    )
    agg["IP"] = (agg["IPouts"] / 3).round(1)
    ip_s = agg["IP"].where(agg["IP"] > 0)
    agg["ERA"] = (9 * agg["ER"] / ip_s).round(2)
    agg["WHIP"] = ((agg["HA"] + agg["BB"]) / ip_s).round(3)
    agg["K9"] = (9 * agg["SO"] / ip_s).round(2)
    agg["BB9"] = (9 * agg["BB"] / ip_s).round(2)
    agg["HR9"] = (9 * agg["HRA"] / ip_s).round(2)
    return agg


def season_standings(
    min_year: int = MODERN_START, max_year: int = datetime.date.today().year
) -> pd.DataFrame:
    """W/L standings per team per season with run differential (vectorized)."""
    gi = load_gameinfo(min_year, max_year)

    # Visitor perspective
    vis = gi[["season", "visteam", "vruns", "hruns", "wteam", "lteam"]].copy()
    vis.columns = ["season", "team", "RS", "RA", "wteam", "lteam"]
    vis["W"] = (vis["team"] == vis["wteam"]).astype(int)
    vis["L"] = (vis["team"] == vis["lteam"]).astype(int)
    vis["home"] = 0

    # Home perspective
    hom = gi[["season", "hometeam", "hruns", "vruns", "wteam", "lteam"]].copy()
    hom.columns = ["season", "team", "RS", "RA", "wteam", "lteam"]
    hom["W"] = (hom["team"] == hom["wteam"]).astype(int)
    hom["L"] = (hom["team"] == hom["lteam"]).astype(int)
    hom["home"] = 1

    df = pd.concat([vis, hom], ignore_index=True)

    overall = (
        df.groupby(["season", "team"])
        .agg(
            W=("W", "sum"),
            L=("L", "sum"),
            RS=("RS", "sum"),
            RA=("RA", "sum"),
        )
        .reset_index()
    )

    home_df = (
        df[df["home"] == 1]
        .groupby(["season", "team"])
        .agg(
            Home_W=("W", "sum"),
            Home_L=("L", "sum"),
        )
        .reset_index()
    )
    away_df = (
        df[df["home"] == 0]
        .groupby(["season", "team"])
        .agg(
            Away_W=("W", "sum"),
            Away_L=("L", "sum"),
        )
        .reset_index()
    )

    agg = overall.merge(home_df, on=["season", "team"]).merge(away_df, on=["season", "team"])
    agg["G"] = agg["W"] + agg["L"]
    agg["WPct"] = (agg["W"] / agg["G"]).round(3)
    agg["RD"] = agg["RS"] - agg["RA"]
    agg["RD_per_G"] = (agg["RD"] / agg["G"]).round(2)
    agg["RS_per_G"] = (agg["RS"] / agg["G"]).round(2)
    agg["RA_per_G"] = (agg["RA"] / agg["G"]).round(2)
    agg["PythWPct"] = (agg["RS"] ** 2 / (agg["RS"] ** 2 + agg["RA"] ** 2)).round(3)
    return agg.sort_values(["season", "WPct"], ascending=[True, False]).reset_index(drop=True)


def expanding_team_stats(
    min_year: int = MODERN_START, max_year: int = datetime.date.today().year
) -> pd.DataFrame:
    """Point-in-time team stats: one row per (gid, team), computed using only
    games strictly BEFORE this game within the same season.

    Early in a season (few/no prior games), falls back to the team's full
    PRIOR season stats.

    Returns columns: gid, team, season,
      WPct, PythWPct, RS_per_G, RA_per_G, RD_per_G,
      ERA, WHIP, K9, BA, SLG, games_played_prior
    """
    gi = load_gameinfo(min_year, max_year)[
        ["gid", "date", "season", "hometeam", "visteam", "hruns", "vruns", "wteam", "lteam"]
    ].dropna(subset=["date"])

    vis = gi.rename(columns={"visteam": "team", "vruns": "RS", "hruns": "RA"})[
        ["gid", "date", "season", "team", "RS", "RA", "wteam", "lteam"]
    ].copy()
    hom = gi.rename(columns={"hometeam": "team", "hruns": "RS", "vruns": "RA"})[
        ["gid", "date", "season", "team", "RS", "RA", "wteam", "lteam"]
    ].copy()
    long = pd.concat([vis, hom], ignore_index=True)
    long["W"] = (long["team"] == long["wteam"]).astype(int)
    long["L"] = (long["team"] == long["lteam"]).astype(int)
    long = long.drop(columns=["wteam", "lteam"])

    ts = load_teamstats(min_year, max_year)[
        [
            "gid",
            "team",
            "b_ab",
            "b_h",
            "b_d",
            "b_t",
            "b_hr",
            "p_ipouts",
            "p_h",
            "p_er",
            "p_w",
            "p_k",
        ]
    ].rename(
        columns={
            "b_ab": "AB",
            "b_h": "H",
            "b_d": "D2",
            "b_t": "D3",
            "b_hr": "HR",
            "p_ipouts": "IPouts",
            "p_h": "HA",
            "p_er": "ER",
            "p_w": "BB",
            "p_k": "SO",
        }
    )

    long = long.merge(ts, on=["gid", "team"], how="left")
    long = long.sort_values(["season", "team", "date", "gid"]).reset_index(drop=True)

    cum_cols = ["W", "L", "RS", "RA", "AB", "H", "D2", "D3", "HR", "IPouts", "HA", "ER", "BB", "SO"]
    long[cum_cols] = long[cum_cols].fillna(0)
    grp = long.groupby(["season", "team"], sort=False)
    cum_inclusive = grp[cum_cols].cumsum()
    prior = cum_inclusive - long[cum_cols]
    prior.columns = [f"prior_{c}" for c in cum_cols]
    long = pd.concat([long, prior], axis=1)

    g = long["prior_W"] + long["prior_L"]
    long["games_played_prior"] = g
    g_safe = g.where(g > 0)
    long["WPct"] = (long["prior_W"] / g_safe).round(3)
    long["RS_per_G"] = (long["prior_RS"] / g_safe).round(2)
    long["RA_per_G"] = (long["prior_RA"] / g_safe).round(2)
    long["RD_per_G"] = long["RS_per_G"] - long["RA_per_G"]
    long["PythWPct"] = (
        long["prior_RS"] ** 2 / (long["prior_RS"] ** 2 + long["prior_RA"] ** 2)
    ).round(3)

    ip_safe = (long["prior_IPouts"] / 3).where(long["prior_IPouts"] > 0)
    long["ERA"] = (9 * long["prior_ER"] / ip_safe).round(2)
    long["WHIP"] = ((long["prior_HA"] + long["prior_BB"]) / ip_safe).round(3)
    long["K9"] = (9 * long["prior_SO"] / ip_safe).round(2)

    ab_safe = long["prior_AB"].where(long["prior_AB"] > 0)
    singles = long["prior_H"] - long["prior_D2"] - long["prior_D3"] - long["prior_HR"]
    long["BA"] = (long["prior_H"] / ab_safe).round(3)
    long["SLG"] = (
        (singles + 2 * long["prior_D2"] + 3 * long["prior_D3"] + 4 * long["prior_HR"]) / ab_safe
    ).round(3)

    out_cols = [
        "gid",
        "team",
        "season",
        "games_played_prior",
        "WPct",
        "PythWPct",
        "RS_per_G",
        "RA_per_G",
        "RD_per_G",
        "ERA",
        "WHIP",
        "K9",
        "BA",
        "SLG",
    ]
    out = long[out_cols].copy()

    warmup_year = max(min_year - 1, MODERN_START)
    prior_season_stats = (
        season_standings(warmup_year, max_year)[
            ["season", "team", "WPct", "PythWPct", "RS_per_G", "RA_per_G", "RD_per_G"]
        ]
        .merge(
            season_team_pitching(warmup_year, max_year)[["season", "team", "ERA", "WHIP", "K9"]],
            on=["season", "team"],
            how="left",
        )
        .merge(
            season_team_batting(warmup_year, max_year)[["season", "team", "BA", "SLG"]],
            on=["season", "team"],
            how="left",
        )
    )
    prior_season_stats = prior_season_stats.copy()
    prior_season_stats["season"] = prior_season_stats["season"] + 1
    prior_season_stats = prior_season_stats.rename(
        columns={
            c: f"{c}_prevseason" for c in prior_season_stats.columns if c not in ("season", "team")
        }
    )

    out = out.merge(prior_season_stats, on=["season", "team"], how="left")
    fill_threshold = 10
    low_sample = out["games_played_prior"] < fill_threshold
    for col in [
        "WPct",
        "PythWPct",
        "RS_per_G",
        "RA_per_G",
        "RD_per_G",
        "ERA",
        "WHIP",
        "K9",
        "BA",
        "SLG",
    ]:
        prev_col = f"{col}_prevseason"
        out.loc[low_sample, col] = out.loc[low_sample, col].fillna(out.loc[low_sample, prev_col])
        out[col] = out[col].fillna(out[prev_col])
    out = out.drop(columns=[c for c in out.columns if c.endswith("_prevseason")])

    return out


def head_to_head(
    team_a: str,
    team_b: str,
    min_year: int = MODERN_START,
    max_year: int = datetime.date.today().year,
) -> pd.DataFrame:
    """All games between two franchises in the date window."""
    gi = load_gameinfo(min_year, max_year)
    mask = ((gi["visteam"] == team_a) & (gi["hometeam"] == team_b)) | (
        (gi["visteam"] == team_b) & (gi["hometeam"] == team_a)
    )
    df = gi[mask].copy()
    df["a_runs"] = df.apply(lambda r: r["vruns"] if r["visteam"] == team_a else r["hruns"], axis=1)
    df["b_runs"] = df.apply(lambda r: r["vruns"] if r["visteam"] == team_b else r["hruns"], axis=1)
    df["a_win"] = (df["wteam"] == team_a).astype(int)
    return df.sort_values("date").reset_index(drop=True)


def rolling_team_form(
    team: str,
    window: int = 10,
    min_year: int = MODERN_START,
    max_year: int = datetime.date.today().year,
) -> pd.DataFrame:
    """Rolling N-game averages for a single team (runs scored/allowed, win rate)."""
    gi = load_gameinfo(min_year, max_year)
    vis = gi[gi["visteam"] == team][["date", "season", "vruns", "hruns", "wteam"]].copy()
    vis.rename(columns={"vruns": "RS", "hruns": "RA"}, inplace=True)
    hom = gi[gi["hometeam"] == team][["date", "season", "hruns", "vruns", "wteam"]].copy()
    hom.rename(columns={"hruns": "RS", "vruns": "RA"}, inplace=True)
    combined = pd.concat([vis, hom]).sort_values("date").reset_index(drop=True)
    combined["W"] = (combined["wteam"] == team).astype(int)
    for col in ("RS", "RA", "W"):
        combined[f"roll_{col}_{window}"] = (
            combined[col].rolling(window, min_periods=1).mean().round(3)
        )
    combined["roll_RD"] = combined[f"roll_RS_{window}"] - combined[f"roll_RA_{window}"]
    return combined


def season_batting_leaders(
    min_year: int = MODERN_START, max_year: int = datetime.date.today().year, min_pa: int = 300
) -> pd.DataFrame:
    """Individual batter season totals, filtered to qualified hitters."""
    bat = load_batting(min_year, max_year)
    agg = (
        bat.groupby(["season", "id", "team"], observed=False)
        .agg(
            PA=("b_pa", "sum"),
            AB=("b_ab", "sum"),
            R=("b_r", "sum"),
            H=("b_h", "sum"),
            doubles=("b_d", "sum"),
            triples=("b_t", "sum"),
            HR=("b_hr", "sum"),
            RBI=("b_rbi", "sum"),
            BB=("b_w", "sum"),
            K=("b_k", "sum"),
            SB=("b_sb", "sum"),
        )
        .reset_index()
    )
    agg = agg[agg["PA"] >= min_pa]
    agg["singles"] = agg["H"] - agg["doubles"] - agg["triples"] - agg["HR"]
    agg["BA"] = (agg["H"] / agg["AB"]).round(3)
    agg["SLG"] = (
        (agg["singles"] + 2 * agg["doubles"] + 3 * agg["triples"] + 4 * agg["HR"]) / agg["AB"]
    ).round(3)
    players = load_players(min_year, max_year)[["id", "full_name", "season"]].drop_duplicates()
    agg = agg.merge(players, on=["id", "season"], how="left")
    agg["full_name"] = agg["full_name"].fillna(agg["id"])
    return agg.sort_values(["season", "BA"], ascending=[True, False]).reset_index(drop=True)


def season_pitching_leaders(
    min_year: int = MODERN_START, max_year: int = datetime.date.today().year, min_ip: float = 100.0
) -> pd.DataFrame:
    """Individual pitcher season totals, filtered to qualified starters."""
    pit = load_pitching(min_year, max_year)
    agg = (
        pit.groupby(["season", "id", "team"], observed=False)
        .agg(
            IPouts=("p_ipouts", "sum"),
            H=("p_h", "sum"),
            HR=("p_hr", "sum"),
            R=("p_r", "sum"),
            ER=("p_er", "sum"),
            BB=("p_w", "sum"),
            SO=("p_k", "sum"),
            HBP=("p_hbp", "sum"),
            WP=("p_wp", "sum"),
            GS=("p_gs", "sum"),
        )
        .reset_index()
    )
    agg["IP"] = (agg["IPouts"] / 3).round(1)
    agg = agg[agg["IP"] >= min_ip]
    ip_s = agg["IP"].where(agg["IP"] > 0)
    bb_s = agg["BB"].where(agg["BB"] > 0)
    agg["ERA"] = (9 * agg["ER"] / ip_s).round(2)
    agg["WHIP"] = ((agg["H"] + agg["BB"]) / ip_s).round(3)
    agg["K9"] = (9 * agg["SO"] / ip_s).round(2)
    agg["BB9"] = (9 * agg["BB"] / ip_s).round(2)
    agg["K_BB"] = (agg["SO"] / bb_s).round(2)
    players = load_players(min_year, max_year)[["id", "full_name", "season"]].drop_duplicates()
    agg = agg.merge(players, on=["id", "season"], how="left")
    agg["full_name"] = agg["full_name"].fillna(agg["id"])
    return agg.sort_values(["season", "ERA"]).reset_index(drop=True)


def team_list(
    min_year: int = MODERN_START, max_year: int = datetime.date.today().year
) -> list[str]:
    gi = load_gameinfo(min_year, max_year)
    teams = sorted(set(gi["visteam"].dropna()) | set(gi["hometeam"].dropna()))
    return teams
