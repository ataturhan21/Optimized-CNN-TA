# Trading strategies with technical analysis: recorded run

This is the real output of 1 command, `./start.sh`. It runs the project's own label, feature, image-window, price-level, strategy and risk functions.

**The prices are made up:** random numbers from a fixed seed. The numbers below show that the code works. They say nothing about a real market, and they are not financial advice.

```text
Made-up prices: 600 days from a fixed seed (not market data)
Labels: 529 hold, 36 buy, 35 sell
Features kept by the ANOVA test: 8 of 12
Image windows for the CNN: (443, 8, 8, 1) training, (93, 8, 8, 1) test
Support levels:      42.73   62.64   80.43   99.23
Resistance levels:   59.31   79.58   92.03  101.34

Strategy on the made-up prices   Sharpe   largest drop
  buy and hold                    -1.62        -51.7%
  EMA 10/20 crossover             -0.99        -18.7%

Saved models (file contents only, no prediction made)
  best_CNN_2D_model.h5         46,915 weights
  best_GRU_model.h5            78,179 weights
  best_LSTM_model.h5          103,523 weights
  best_MLP_model.h5            19,939 weights

OK: 5 of 5 checks passed
```

The neural networks and the full backtest are not part of this run: they need TensorFlow, TA-Lib and market data.

## Run it yourself

```bash
git clone https://github.com/ataturhan21/Optimized-CNN-TA.git
cd Optimized-CNN-TA
./start.sh
```

It needs [uv](https://docs.astral.sh/uv/getting-started/installation/) and an internet connection for the packages.

[What is proven, and what is not](what-is-proven.md) · [Source code](https://github.com/ataturhan21/Optimized-CNN-TA) · [Notebook](https://github.com/ataturhan21/Optimized-CNN-TA/blob/main/notebooks/CNN-TA.ipynb)
