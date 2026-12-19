"""Unit tests for PR2a Retrosheet loader season-coverage and integrity contract."""

from __future__ import annotations

import datetime
import os
import warnings
from pathlib import Path

import pandas as pd
import pytest

import retrosheet as rs
from scripts import precompute_data


def _write_season_dataset(
    raw_dir: Path,
    *,
    hist_seasons: tuple[int, ...] = (2015, 2020),
    include_current: bool = False,
    current_season: int = 2026,
    include_teamstats_current: bool = True,
    tied_game: bool = False,
    hist_run_mismatch: bool = False,
    curr_run_mismatch: bool = False,
    duplicate_gid: bool = False,
    malformed_gid: bool = False,
    gid_date_mismatch: bool = False,
    drop_batting_gid: bool = False,
    extra_teamstats_row: bool = False,
) -> None:
    """Create minimal synthetic Retrosheet parquet files under raw_dir."""
    gi_rows, ts_rows, bat_rows, pit_rows, pl_rows = [], [], [], [], []

    for season in hist_seasons:
        gid = f"NYA{season}04010" if not malformed_gid else f"BAD_{season}"
        date_val = int(f"{season}0401")
        if gid_date_mismatch and season == hist_seasons[0]:
            date_val = int(f"{season}0402")
        vruns = 3
        hruns = 3 if tied_game else 5
        wteam = "" if tied_game else "NYA"
        lteam = "" if tied_game else "BOS"

        gi_rows.append(
            {
                "gid": gid,
                "visteam": "BOS",
                "hometeam": "NYA",
                "date": date_val,
                "vruns": vruns,
                "hruns": hruns,
                "wteam": wteam,
                "lteam": lteam,
                "attendance": 40000,
                "temp": 65,
                "windspeed": 5,
                "season": season,
            }
        )
        if duplicate_gid and season == hist_seasons[0]:
            gi_rows.append(gi_rows[-1].copy())

        home_br = hruns + (1 if (hist_run_mismatch and season == hist_seasons[0]) else 0)
        for team, opp, vh, br, pr, win, loss in (
            ("BOS", "NYA", "v", vruns, hruns, 0, 0 if tied_game else 1),
            ("NYA", "BOS", "h", home_br, vruns, 0 if tied_game else 1, 0),
        ):
            ts_rows.append(
                {
                    "gid": gid,
                    "team": team,
                    "stattype": "value",
                    "b_pa": 35,
                    "b_ab": 32,
                    "b_r": br,
                    "b_h": 8,
                    "b_d": 2,
                    "b_t": 0,
                    "b_hr": 1,
                    "b_rbi": br,
                    "b_w": 3,
                    "b_k": 7,
                    "b_sb": 0,
                    "b_hbp": 0,
                    "b_sf": 0,
                    "p_ipouts": 27,
                    "p_h": 8,
                    "p_hr": 1,
                    "p_r": pr,
                    "p_er": pr,
                    "p_w": 3,
                    "p_k": 7,
                    "p_hbp": 0,
                    "p_wp": 0,
                    "p_bk": 0,
                    "date": date_val,
                    "vishome": vh,
                    "opp": opp,
                    "win": win,
                    "loss": loss,
                }
            )
            if not (drop_batting_gid and season == hist_seasons[0]):
                bat_rows.append(
                    {
                        "gid": gid,
                        "id": f"bat_{team.lower()}_{season}",
                        "team": team,
                        "b_pa": 35,
                        "b_ab": 32,
                        "b_r": br,
                        "b_h": 8,
                        "b_d": 2,
                        "b_t": 0,
                        "b_hr": 1,
                        "b_rbi": br,
                        "b_w": 3,
                        "b_k": 7,
                        "b_sb": 0,
                        "b_hbp": 0,
                        "b_sf": 0,
                        "date": date_val,
                        "vishome": vh,
                        "opp": opp,
                        "win": win,
                        "loss": loss,
                    }
                )
            pit_rows.append(
                {
                    "gid": gid,
                    "id": f"pit_{team.lower()}_{season}",
                    "team": team,
                    "p_ipouts": 27,
                    "p_h": 8,
                    "p_hr": 1,
                    "p_r": pr,
                    "p_er": pr,
                    "p_w": 3,
                    "p_k": 7,
                    "p_hbp": 0,
                    "p_wp": 0,
                    "p_bk": 0,
                    "p_gs": 1,
                    "p_gf": 0,
                    "p_cg": 1,
                    "wp": "",
                    "lp": "",
                    "save": "",
                    "date": date_val,
                    "vishome": vh,
                    "opp": opp,
                    "win": win,
                    "loss": loss,
                }
            )
            pl_rows.append(
                {
                    "id": f"bat_{team.lower()}_{season}",
                    "first": "Test",
                    "last": team,
                    "season": season,
                }
            )
        if extra_teamstats_row and season == hist_seasons[0]:
            ts_rows.append(ts_rows[-1].copy())

    pd.DataFrame(gi_rows).to_parquet(raw_dir / "gameinfo.parquet", index=False)
    pd.DataFrame(ts_rows).to_parquet(raw_dir / "teamstats.parquet", index=False)
    pd.DataFrame(bat_rows).to_parquet(raw_dir / "batting.parquet", index=False)
    pd.DataFrame(pit_rows).to_parquet(raw_dir / "pitching.parquet", index=False)
    pd.DataFrame(pl_rows).to_parquet(raw_dir / "allplayers.parquet", index=False)

    if include_current:
        gid = f"ATL{current_season}06170"
        date_val = int(f"{current_season}0617")
        vruns, hruns = 2, 4
        gi_c = pd.DataFrame(
            [
                {
                    "gid": gid,
                    "date": date_val,
                    "season": current_season,
                    "visteam": "NYN",
                    "hometeam": "ATL",
                    "vruns": vruns,
                    "hruns": hruns,
                    "wteam": "ATL",
                    "lteam": "NYN",
                    "gametype": "regular",
                    "attendance": 35000,
                    "temp": 80,
                    "windspeed": 4,
                }
            ]
        )
        br_home = hruns + (1 if curr_run_mismatch else 0)
        ts_c_rows, bat_c_rows, pit_c_rows = [], [], []
        for team, opp, vh, br, pr, win, loss in (
            ("NYN", "ATL", "v", vruns, hruns, 0, 1),
            ("ATL", "NYN", "h", br_home, vruns, 1, 0),
        ):
            ts_c_rows.append(
                {
                    "gid": gid,
                    "team": team,
                    "date": date_val,
                    "vishome": vh,
                    "opp": opp,
                    "win": win,
                    "loss": loss,
                    "b_pa": 34,
                    "b_ab": 30,
                    "b_r": br,
                    "b_h": 7,
                    "b_d": 1,
                    "b_t": 0,
                    "b_hr": 1,
                    "b_rbi": br,
                    "b_w": 4,
                    "b_k": 8,
                    "b_sb": 0,
                    "b_hbp": 0,
                    "b_sf": 0,
                    "p_ipouts": 27,
                    "p_h": 7,
                    "p_hr": 1,
                    "p_r": pr,
                    "p_er": pr,
                    "p_w": 4,
                    "p_k": 8,
                    "p_hbp": 0,
                    "p_wp": 0,
                    "p_bk": 0,
                    "stattype": "game",
                }
            )
            bat_c_rows.append(
                {
                    "gid": gid,
                    "id": f"cbat_{team.lower()}",
                    "team": team,
                    "b_pa": 34,
                    "b_ab": 30,
                    "b_r": br,
                    "b_h": 7,
                    "b_d": 1,
                    "b_t": 0,
                    "b_hr": 1,
                    "b_rbi": br,
                    "b_w": 4,
                    "b_k": 8,
                    "b_sb": 0,
                    "b_hbp": 0,
                    "b_sf": 0,
                    "date": date_val,
                    "vishome": vh,
                    "opp": opp,
                    "win": win,
                    "loss": loss,
                }
            )
            pit_c_rows.append(
                {
                    "gid": gid,
                    "id": f"cpit_{team.lower()}",
                    "team": team,
                    "p_ipouts": 27,
                    "p_h": 7,
                    "p_hr": 1,
                    "p_r": pr,
                    "p_er": pr,
                    "p_w": 4,
                    "p_k": 8,
                    "p_hbp": 0,
                    "p_wp": 0,
                    "p_bk": 0,
                    "p_gs": 1,
                    "p_gf": 0,
                    "p_cg": 1,
                    "wp": "",
                    "lp": "",
                    "save": "",
                    "date": date_val,
                    "vishome": vh,
                    "opp": opp,
                    "win": win,
                    "loss": loss,
                }
            )
        gi_c.to_parquet(raw_dir / "gameinfo_current.parquet", index=False)
        if include_teamstats_current:
            pd.DataFrame(ts_c_rows).to_parquet(raw_dir / "teamstats_current.parquet", index=False)
        pd.DataFrame(bat_c_rows).to_parquet(raw_dir / "batting_current.parquet", index=False)
        pd.DataFrame(pit_c_rows).to_parquet(raw_dir / "pitching_current.parquet", index=False)
        pd.DataFrame(
            [{"id": "cbat_atl", "first": "Cur", "last": "ATL", "season": current_season}]
        ).to_parquet(raw_dir / "allplayers_current.parquet", index=False)


@pytest.fixture(autouse=True)
def _reset_caches():
    rs.clear_validation_cache()
    rs._WARNED_FUTURE_RANGES.clear()
    yield
    rs.clear_validation_cache()
    rs._WARNED_FUTURE_RANGES.clear()


def test_historical_2010_2019_returns_actual_data(tmp_path, monkeypatch):
    _write_season_dataset(tmp_path, hist_seasons=(2010, 2015, 2019, 2020))
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    gi = rs.load_gameinfo(2010, 2019)
    ts = rs.load_teamstats(2010, 2019)
    bat = rs.load_batting(2010, 2019)
    pit = rs.load_pitching(2010, 2019)
    pl = rs.load_players(2010, 2019)

    assert sorted(gi["season"].astype(int).unique()) == [2010, 2015, 2019]
    assert len(ts) == 6
    assert len(bat) == 6
    assert len(pit) == 6
    assert sorted(pl["season"].astype(int).unique()) == [2010, 2015, 2019]


def test_below_2000_raises_season_coverage_error(tmp_path, monkeypatch):
    _write_season_dataset(tmp_path, hist_seasons=(2020,))
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    with pytest.raises(rs.SeasonCoverageError, match="below minimum supported"):
        rs.load_gameinfo(1995, 1999)


def test_future_season_returns_empty_with_schema_and_dtypes(tmp_path, monkeypatch):
    _write_season_dataset(tmp_path, hist_seasons=(2020, 2025), include_current=True)
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    normal = rs.load_gameinfo(2025, 2025)
    with pytest.warns(UserWarning, match="starts after latest available season 2026"):
        future = rs.load_gameinfo(2027, 2027)

    # Compare dtypes against the legacy empty-path baseline on the same pandas
    # version (equivalent to pre-PR2a load_gameinfo(1, 0), without hitting the
    # <2000 SeasonCoverageError guard).
    baseline = rs._read_with_supplement(
        tmp_path / "gameinfo.parquet", tmp_path / "gameinfo_current.parquet"
    )
    baseline["season"] = pd.to_numeric(baseline["season"], errors="coerce")
    baseline = baseline[(baseline["season"] >= 1) & (baseline["season"] <= 0)]
    baseline["date"] = rs._parse_retrodate(baseline["date"])
    baseline["vruns"] = pd.to_numeric(baseline["vruns"], errors="coerce")
    baseline["hruns"] = pd.to_numeric(baseline["hruns"], errors="coerce")
    baseline["attendance"] = pd.to_numeric(baseline["attendance"], errors="coerce")
    baseline["temp"] = pd.to_numeric(baseline["temp"], errors="coerce")
    baseline["windspeed"] = pd.to_numeric(baseline["windspeed"], errors="coerce")
    baseline["total_runs"] = baseline["vruns"] + baseline["hruns"]
    baseline["run_diff"] = baseline["hruns"] - baseline["vruns"]
    for col in ("visteam", "hometeam", "wteam", "lteam"):
        if col in baseline.columns:
            baseline[col] = baseline[col].map(rs._team_name)
    baseline = baseline.reset_index(drop=True)

    assert future.empty
    assert list(future.columns) == list(normal.columns)
    assert future.dtypes.to_dict() == baseline.dtypes.to_dict()


def test_span_into_future_clamps_and_warns(tmp_path, monkeypatch):
    _write_season_dataset(tmp_path, hist_seasons=(2020, 2025), include_current=True)
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    with pytest.warns(UserWarning, match="clamping to 2026"):
        out = rs.load_gameinfo(2020, 2028)

    assert set(out["season"].astype(int).unique()) == {2020, 2025, 2026}


def test_future_warning_deduplicated_per_function_and_range(tmp_path, monkeypatch):
    _write_season_dataset(tmp_path, hist_seasons=(2020,), include_current=True)
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rs.load_gameinfo(2027, 2027)
        rs.load_gameinfo(2027, 2027)
        rs.load_teamstats(2027, 2027)
        rs.load_gameinfo(2027, 2028)

    future_msgs = [str(w.message) for w in caught if "latest available season" in str(w.message)]
    assert len(future_msgs) == 3


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"duplicate_gid": True}, "duplicate_gid"),
        ({"malformed_gid": True}, "malformed_gid"),
        ({"gid_date_mismatch": True}, "gid_date_mismatch"),
        ({"drop_batting_gid": True}, "gid_set_parity"),
        ({"extra_teamstats_row": True}, "teamstats_rows_per_game"),
    ],
)
def test_historical_integrity_violations_raise(tmp_path, monkeypatch, kwargs, match):
    _write_season_dataset(tmp_path, hist_seasons=(2019, 2020), **kwargs)
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    with pytest.raises(rs.SeasonCoverageError, match=match):
        rs.load_gameinfo(2019, 2019)


def test_current_season_run_mismatch_warns_only(tmp_path, monkeypatch):
    _write_season_dataset(
        tmp_path, hist_seasons=(2020,), include_current=True, curr_run_mismatch=True
    )
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    with pytest.warns(UserWarning, match="Current-season run mismatch"):
        out = rs.load_gameinfo(2026, 2026)

    assert len(out) == 1


def test_historical_run_mismatch_raises(tmp_path, monkeypatch):
    _write_season_dataset(tmp_path, hist_seasons=(2019,), hist_run_mismatch=True)
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    with pytest.raises(rs.SeasonCoverageError, match="run_crosscheck"):
        rs.load_gameinfo(2019, 2019)


def test_supplement_fallback_is_validated_same_source_path(tmp_path, monkeypatch):
    _write_season_dataset(
        tmp_path,
        hist_seasons=(2020,),
        include_current=True,
        include_teamstats_current=False,
        curr_run_mismatch=True,
    )
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    assert not (tmp_path / "teamstats_current.parquet").exists()
    with pytest.warns(UserWarning, match="Current-season run mismatch"):
        ts = rs.load_teamstats(2026, 2026)
    assert len(ts) == 2


def test_validation_checks_only_requested_seasons(tmp_path, monkeypatch):
    _write_season_dataset(tmp_path, hist_seasons=(2018, 2020), hist_run_mismatch=True)
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    # 2018 has a run mismatch, but requesting 2020 only should pass cleanly.
    out = rs.load_gameinfo(2020, 2020)
    assert len(out) == 1

    with pytest.raises(rs.SeasonCoverageError, match="run_crosscheck"):
        rs.load_gameinfo(2018, 2018)


def test_missing_table_or_column_produces_clear_error(tmp_path, monkeypatch):
    _write_season_dataset(tmp_path, hist_seasons=(2020,))
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    (tmp_path / "batting.parquet").unlink()
    with pytest.raises(rs.SeasonCoverageError, match="Missing required table 'batting'"):
        rs.load_gameinfo(2020, 2020)

    _write_season_dataset(tmp_path, hist_seasons=(2020,))
    bat = pd.read_parquet(tmp_path / "batting.parquet").drop(columns=["b_r"])
    bat.to_parquet(tmp_path / "batting.parquet", index=False)
    rs.clear_validation_cache()
    with pytest.raises(rs.SeasonCoverageError, match="Missing required column"):
        rs.load_gameinfo(2020, 2020)


def test_tied_games_do_not_fail_integrity(tmp_path, monkeypatch):
    _write_season_dataset(tmp_path, hist_seasons=(2020,), tied_game=True)
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    out = rs.load_gameinfo(2020, 2020)
    assert len(out) == 1
    assert out.loc[0, "vruns"] == out.loc[0, "hruns"]


def test_default_season_safe_when_calendar_is_2027(tmp_path, monkeypatch):
    _write_season_dataset(tmp_path, hist_seasons=(2020,), include_current=True, current_season=2026)
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    class _FakeDate(datetime.date):
        @classmethod
        def today(cls):
            return cls(2027, 1, 1)

    monkeypatch.setattr(rs.datetime, "date", _FakeDate)
    assert rs.latest_available_season() == 2026
    with pytest.warns(UserWarning, match="clamping to 2026"):
        out = rs.load_gameinfo(2020, rs.datetime.date.today().year)
    assert set(out["season"].astype(int).unique()) == {2020, 2026}


def test_validator_cache_invalidated_when_parquet_changes(tmp_path, monkeypatch):
    _write_season_dataset(tmp_path, hist_seasons=(2020,))
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    assert len(rs.load_gameinfo(2020, 2020)) == 1
    assert len(rs._VALIDATION_CACHE) == 1

    # Mutate underlying file so mtime_ns/size change and introduce a run mismatch.
    ts_path = tmp_path / "teamstats.parquet"
    ts = pd.read_parquet(ts_path)
    ts.loc[0, "b_r"] = 99
    ts.to_parquet(ts_path, index=False)
    st = ts_path.stat()
    os.utime(ts_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    with pytest.raises(rs.SeasonCoverageError, match="run_crosscheck"):
        rs.load_gameinfo(2020, 2020)


def test_default_behavior_safe_after_cache_clear(tmp_path, monkeypatch):
    _write_season_dataset(tmp_path, hist_seasons=(2020,), include_current=True)
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    first = rs.load_gameinfo(2020, 2026)
    rs.clear_validation_cache()
    second = rs.load_gameinfo(2020, 2026)
    pd.testing.assert_frame_equal(first, second)


def test_expanding_team_stats_warmup_clamp_preserved(tmp_path, monkeypatch):
    # Early 2020 game must NOT receive 2019 prior-season fallback because
    # warmup_year = max(min_year - 1, MODERN_START) remains in place.
    _write_season_dataset(tmp_path, hist_seasons=(2019, 2020))
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    out = rs.expanding_team_stats(2020, 2020)
    assert not out.empty
    assert (out["games_played_prior"] == 0).all()
    assert out["WPct"].isna().all()
    assert out["ERA"].isna().all()
    assert out["BA"].isna().all()


def test_precompute_min_year_is_2020():
    assert precompute_data.MIN_YEAR == 2020


def test_cache_invalidated_when_fallback_current_files_change(tmp_path, monkeypatch):
    _write_season_dataset(
        tmp_path,
        hist_seasons=(2020,),
        include_current=True,
        include_teamstats_current=False,
    )
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    assert not (tmp_path / "teamstats_current.parquet").exists()
    rs.validate_season_coverage(2026, 2026)
    assert len(rs._VALIDATION_CACHE) == 1

    # Modify batting_current.parquet -> cache must invalidate and re-run.
    bat_c_path = tmp_path / "batting_current.parquet"
    bat_c = pd.read_parquet(bat_c_path)
    bat_c.loc[0, "b_r"] = 99
    bat_c.to_parquet(bat_c_path, index=False)
    st = bat_c_path.stat()
    os.utime(bat_c_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    with pytest.warns(UserWarning, match="Current-season run mismatch.*batting.b_r"):
        rs.validate_season_coverage(2026, 2026)
    assert len(rs._VALIDATION_CACHE) == 2

    # Modify pitching_current.parquet -> cache must invalidate and re-run.
    pit_c_path = tmp_path / "pitching_current.parquet"
    pit_c = pd.read_parquet(pit_c_path)
    pit_c.loc[0, "p_r"] = 88
    pit_c.to_parquet(pit_c_path, index=False)
    st = pit_c_path.stat()
    os.utime(pit_c_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    with pytest.warns(UserWarning, match="Current-season run mismatch.*pitching.p_r"):
        rs.validate_season_coverage(2026, 2026)
    assert len(rs._VALIDATION_CACHE) == 3


def test_cache_not_reused_when_raw_dir_changes(tmp_path, monkeypatch):
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    _write_season_dataset(dir_a, hist_seasons=(2020,))
    _write_season_dataset(dir_b, hist_seasons=(2020,), hist_run_mismatch=True)

    monkeypatch.setattr(rs, "RAW_DIR", dir_a)
    rs.validate_season_coverage(2020, 2020)
    assert len(rs._VALIDATION_CACHE) == 1

    monkeypatch.setattr(rs, "RAW_DIR", dir_b)
    with pytest.raises(rs.SeasonCoverageError, match="run_crosscheck"):
        rs.validate_season_coverage(2020, 2020)


def test_cache_invalidated_when_required_source_removed(tmp_path, monkeypatch):
    _write_season_dataset(tmp_path, hist_seasons=(2020,))
    monkeypatch.setattr(rs, "RAW_DIR", tmp_path)

    rs.validate_season_coverage(2020, 2020)
    assert len(rs._VALIDATION_CACHE) == 1

    (tmp_path / "batting.parquet").unlink()
    with pytest.raises(rs.SeasonCoverageError, match="Missing required table 'batting'"):
        rs.validate_season_coverage(2020, 2020)
