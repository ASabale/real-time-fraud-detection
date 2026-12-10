import pandas as pd

from batch.temporal_split import temporal_split


def test_temporal_split_default_windows():
    df = pd.DataFrame(
        {
            "month": [0, 1, 2, 3, 4, 5, 6, 7],
            "fraud_bool": [0, 0, 1, 0, 1, 0, 1, 0],
        }
    )
    train, val, dev_test, test, windows = temporal_split(df)

    assert windows["train"] == [0, 1, 2, 3, 4]
    assert windows["val"] == [5]
    assert windows["dev_test"] == [6]
    assert windows["test"] == [7]
    assert set(train["month"].unique()) == {0, 1, 2, 3, 4}
    assert set(val["month"].unique()) == {5}
    assert set(dev_test["month"].unique()) == {6}
    assert set(test["month"].unique()) == {7}

