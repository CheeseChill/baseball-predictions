"""Regression tests for extra_features.team_consistency (PR1).

Fixture-based: patches the gameinfo loader so no tracked or untracked data is needed.
"""

import pandas as pd

from src.models import extra_features as ef

NYA = ef._code_to_name("NYA")
BOS = ef._code_to_name("BOS")


def _gameinfo() -> pd.DataFrame:
    # 2022: NYA scores high, BOS low. 2023 is deliberately the opposite, so a
    # missing season+1 shift would produce visibly different numbers.
    games = {
        2022: ([9, 8, 7, 1], [1, 2, 3, 8]),
        2023: ([1, 1, 1, 1], [9, 9, 9, 9]),
    }
    rows = []
    for season, (home_runs, away_runs) in games.items():
        for i in range(4):
            rows.append(
                {
                    "gid": f"{season}{i}",
                    "season": season,
                    "hometeam": "NYA",
                    "visteam": "BOS",
                    "hruns": home_runs[i],
                    "vruns": away_runs[i],
                }
            )
    return pd.DataFrame(rows)


def test_team_consistency_runs_and_publishes_prior_season(monkeypatch):
    monkeypatch.setattr(ef, "_load_gameinfo_csv", lambda *a, **k: _gameinfo())

    out = ef.team_consistency(2023, 2023)

    assert list(out.columns) == ["season", "team", "con_r", "con_ra"]
    # Season N games are published as N+1, so max_year=2023 also yields 2024 rows.
    assert set(out["season"]) == {2023, 2024}
    row = out[out["season"] == 2023].set_index("team")
    # 2022 league median runs = 5. NYA scored >5 in 3/4 games and allowed <5 in 3/4.
    assert row.loc[NYA, "con_r"] == 0.75
    assert row.loc[NYA, "con_ra"] == 0.75
    assert row.loc[BOS, "con_r"] == 0.25
    assert row.loc[BOS, "con_ra"] == 0.25


def test_team_consistency_never_publishes_a_season_before_it_completes(monkeypatch):
    monkeypatch.setattr(ef, "_load_gameinfo_csv", lambda *a, **k: _gameinfo())

    out = ef.team_consistency(2022, 2023)

    # Games of 2022 are published as season 2023; nothing is published as 2022.
    assert 2022 not in set(out["season"])
