# Optimized-CNN-TA

**Live demo:** <https://ataturhan21.github.io/Optimized-CNN-TA/> (a recorded run on made-up prices)

A notebook-based research project for comparing trading strategies built with technical analysis, machine learning, and deep learning. No strategy is shown to be better than another: see [what is proven, and what is not](docs/what-is-proven.md).

This is research and educational code, not financial advice.

## Start with 1 command

```bash
./start.sh
```

It needs [uv](https://docs.astral.sh/uv/getting-started/installation/) and an internet connection for the packages. It runs the project's own label, feature, image-window, price-level, strategy and risk functions on made-up prices. It does not run the neural networks or the full backtest. On Windows, run it in Git Bash or WSL.

## Explore the project

| Resource | Contents |
| --- | --- |
| [Main notebook](notebooks/CNN-TA.ipynb) | The experiment workflow |
| [Source modules](src/) | Data preparation, feature engineering, neural networks, strategies, and backtesting |
| [Saved models](models/) | CNN, GRU, LSTM, and MLP model files |
| [Research article](https://drive.google.com/file/d/1s4Az5HqdqpjbkPw00iGHiUh8bYuAJOHp/view?usp=share_link) | The accompanying write-up |
| [Related paper](https://www.sciencedirect.com/science/article/pii/S1568494618302151) | A published article on the CNN-TA approach |

Start with the notebook to inspect the experiments, then follow the source modules for implementation details.

## Environment

[`requirements.txt`](requirements.txt) records the original development environment. It includes platform-specific dependencies (for example `tensorflow-intel` and `pywinpty` for Windows), so it needs adaptation before installation on another machine.

The bundled `TA_Lib-0.4.24-cp37-cp37m-win_amd64.whl` targets CPython 3.7 on 64-bit Windows. Use an appropriate TA-Lib installation for your environment.

Review the notebook's data and model paths before running its cells. The repository preserves the research implementation; this documentation update does not establish compatibility with current package versions or reproduce the experiment results.

## Offline checks

Feature scaling is fitted on the training period. The `Label` column is kept separate from numeric features so a training period missing a class cannot change the meanings of hold, buy, and sell labels.

CI runs these checks with Python 3.12 and only NumPy, pandas, and scikit-learn:

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3 scikit-learn==1.8.0
python -m unittest discover -s tests -v
```

They verify label preservation, training-only scaling, input immutability, and explicit errors for unsupported scaling and feature-selection methods. Image-window checks also verify label alignment when `Label` is not the final column, trailing-window order, and explicit shape errors. Further checks run the support/resistance clustering on synthetic prices and the FRED forward fill with a fake reader. The tests do not download data, run TensorFlow, or run a backtest.

## Copyright

© Ata Turhan. All rights reserved. This repository has no open-source license: its code may not be copied, modified or redistributed.
