import pandas as pd
from src.generate_charts import normalize, compute_score_and_rank

def test_normalize_simple():
    df = pd.DataFrame(
        {
            "A": [10, 20],
            "B": [5, 10]
        },
        index=pd.date_range("2025-01-01", periods=2)
    )
    norm = normalize(df)
    assert norm.iloc[0].tolist() == [1.0, 1.0]
    assert norm.iloc[-1]["A"] == 2.0

def test_ranking_basic():
    df = pd.DataFrame(
        {
            "A": [1, 2, 3],
            "B": [1, 1, 1]
        },
        index=pd.date_range("2025-01-01", periods=3)
    )
    result = compute_score_and_rank(df)
    assert "rank" in result.columns
    assert result.loc["A", "rank"] != result.loc["B", "rank"]

