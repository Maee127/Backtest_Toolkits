import unittest

import numpy as np
import pandas as pd

from backtest_toolkit import (
    backtest,
    disjoint_halves,
    ma_cross_signal,
    trade_returns,
    validate_signal,
)


class BacktestToolkitTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            {"close": [100.0, 110.0, 99.0, 101.0]},
            index=pd.date_range("2024-01-01", periods=4, freq="D"),
        )

    def test_signal_must_match_index(self):
        with self.assertRaises(ValueError):
            validate_signal(self.df, pd.Series([1, 0, 1, 0]))

    def test_signal_must_be_binary_without_missing_values(self):
        index = self.df.index
        with self.assertRaises(ValueError):
            validate_signal(self.df, pd.Series([1, 0, 2, 0], index=index))
        with self.assertRaises(ValueError):
            validate_signal(self.df, pd.Series([1, 0, np.nan, 0], index=index))

    def test_moving_average_is_not_look_ahead(self):
        signal = ma_cross_signal(
            pd.DataFrame({"close": [1, 2, 3, 4, 5]}),
            fast=2,
            slow=3,
        )
        self.assertEqual(signal.iloc[1], 0)
        self.assertTrue(signal.isin([0, 1]).all())

    def test_backtest_charges_entry_exit_and_is_shifted(self):
        signal = pd.Series([1, 1, 0, 0], index=self.df.index)
        bt = backtest(self.df, signal, cost_bps=100)

        self.assertTrue((bt["position"].iloc[:2] == [0, 1]).all())
        self.assertEqual(bt["cost"].iloc[1], 0.01)
        self.assertEqual(bt["cost"].iloc[2], 0)
        self.assertEqual(bt["cost"].iloc[3], 0.01)

    def test_trade_returns_include_exit_cost(self):
        index = pd.date_range("2024-01-01", periods=5, freq="D")
        bt = pd.DataFrame(
            {
                "position": [1, 1, 0, 0, 1],
                "strat_ret": [0.10 - 0.01, 0.05, -0.01, 0.0, 0.02 - 0.01],
            },
            index=index,
        )

        trades = trade_returns(bt)
        expected = (1 + bt["strat_ret"].iloc[:3]).prod() - 1
        self.assertEqual(len(trades), 2)
        self.assertAlmostEqual(trades.iloc[0], expected)
        self.assertAlmostEqual(trades.iloc[1], 0.01)

    def test_disjoint_halves_do_not_overlap(self):
        bt = pd.DataFrame({"value": range(5)}, index=range(5))
        first, second = disjoint_halves(bt)
        self.assertEqual(len(first), 2)
        self.assertEqual(len(second), 3)
        self.assertTrue(set(first.index).isdisjoint(second.index))


if __name__ == "__main__":
    unittest.main()
