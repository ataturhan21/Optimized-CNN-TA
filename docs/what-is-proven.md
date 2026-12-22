# What is proven

Each claim this project makes, with its proof. The tests are in [`tests/`](https://github.com/ataturhan21/Optimized-CNN-TA/tree/main/tests), and [GitHub Actions](https://github.com/ataturhan21/Optimized-CNN-TA/actions/workflows/checks.yml) runs them. "Start run" is `./start.sh`, whose output is on the [demo page](index.md).

| Claim | Proof | State |
| --- | --- | --- |
| A fresh clone runs with 1 command | Start run; the `start` job in GitHub Actions repeats it | proven |
| Image windows for the CNN keep the right label and order | `test_image_windows.py`: `test_middle_label_column_is_not_replaced_by_last_feature`, `test_each_window_uses_its_last_rows_label` | proven |
| Wrong window lengths and labels stop with a clear error | `test_image_windows.py`: `test_invalid_window_length_and_labels_fail_explicitly` | proven |
| Scaling learns from the training period only | `test_scaling.py`: `test_holdout_does_not_set_scaling_parameters` | proven |
| Scaling never changes the hold, buy and sell labels | `test_scaling.py`: `test_training_without_sell_class_preserves_all_labels` | proven |
| Feature selection keeps the most informative feature | `test_feature_selection.py`: `test_anova_keeps_the_most_informative_features` | proven |
| Support and resistance give 1 level per cluster | `test_support_resistance.py`: `test_each_cluster_gives_1_level_when_a_day_is_both_high_and_low` | proven |
| Economic data from FRED is filled forward | `test_fred_data.py`, with a fake reader | proven |
| The EMA crossover strategy, Sharpe ratio and largest drop run on daily prices | Start run, on made-up prices | proven |
| The 4 saved model files can be read | Start run: weights counted in each file | proven |

## Not proven yet

| Claim | What is missing | State |
| --- | --- | --- |
| Accuracy or profit of the CNN, GRU, LSTM and MLP models | No run of the current code on market data is recorded | not proven |
| 1 strategy beats another, or beats buy and hold | A repeatable backtest on market data, with trading costs | not proven |
| The numbers in the notebook and the research article | They were not reproduced with the current code | not proven |
| The full backtest and its charts work with current packages | A run with TensorFlow, TA-Lib and current Yahoo Finance data | not proven |
| The saved models load in current TensorFlow | Only the file contents were read, no model was loaded | not proven |
