import numpy as np
import pandas as pd

from cesnet import features


def make_metrics_df(entities=("e1", "e2"), metrics=("flows", "bytes"), periods=32):
    index = pd.date_range("2024-01-01", periods=periods, freq="10T", tz="UTC")
    rng = np.random.default_rng(42)
    arrays = []
    for entity in entities:
        data = rng.normal(loc=100, scale=10, size=(periods, len(metrics)))
        df = pd.DataFrame(data, index=index, columns=metrics)
        df.columns = pd.MultiIndex.from_product([[entity], metrics], names=["entity", "metric"])
        arrays.append(df)
    return pd.concat(arrays, axis=1).sort_index(axis=1)


def test_feature_matrix_contains_expected_levels():
    metrics_df = make_metrics_df()
    feature_df = features.build_feature_matrix(metrics_df)
    assert not feature_df.empty
    # verify multi-index structure
    assert feature_df.columns.names == ["entity", "metric", "feature"]
    # ensure z-score features present
    zscore_cols = [col for col in feature_df.columns if col[-1].startswith("zscore")]
    assert zscore_cols
    # confirm robust scaling produced finite values
    assert np.isfinite(feature_df.to_numpy()).all()
