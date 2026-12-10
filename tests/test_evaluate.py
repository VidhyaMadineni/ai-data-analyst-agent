import pandas as pd

from analyst.evaluate import missing_values


def test_column_names_and_order_do_not_matter():
    ref = pd.DataFrame({"country": ["UK", "France"], "rev": [10.0, 5.0]})
    got = pd.DataFrame({"total_revenue": [5.004, 10.0], "Country": ["france", "uk"]})
    assert missing_values(ref, got) == []


def test_percentage_as_fraction_matches():
    assert missing_values(pd.DataFrame({"p": [85.5]}), pd.DataFrame({"share": [0.855]})) == []


def test_wrong_number_is_reported():
    assert missing_values(pd.DataFrame({"n": [100.0]}), pd.DataFrame({"n": [90.0]})) == ["100"]
