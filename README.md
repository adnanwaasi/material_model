# material_model

A notebook for forecasting raw-material prices, aimed at alloy steel, plastics and flat steel and taking macro factors such as inflation and exchange rates into account. The current implementation predicts next week's **Hot Rolled Coil (HRC) futures** price with an **LSTM + attention** model in Keras. The model uses weekly price and volume history, merged with a monthly macroeconomic indicator release.

## What the notebook does (`main.ipynb`)

1. **Load and clean weekly HRC futures data** (`fin_dataset.csv`: `Date, Price, Open, High, Low, Vol., Change %`): parse day-first dates, strip thousands separators and `%`, convert volumes like `1.33K` into numbers, and drop rows with missing values.
2. **Load the supporting macro data** (`support_fin_data.csv`: `Date, time, Reference, Actual, Previous, Consensus`): keep `Actual` and `Consensus` (both percentages) and parse the dates.
3. **Merge** the two datasets on `Year` + `Month` (left join), then drop rows that did not match.
4. **Features**: `Price, Actual, Year, Month, Vol., Consensus`, scaled to [0, 1] with `MinMaxScaler`. A separate scaler fitted on `Price` is used to reverse the scaling on predictions.
5. **Sequences**: a 10-step lookback window predicts a 1-step horizon (`create_sequences`), with a chronological 80/20 train/test split. The training data has shape (299, 10, 6).
6. **Model** (`build_attention_lstm_model`):
   - `LSTM(64, return_sequences=True, return_state=True)`
   - Keras `Attention(use_scale=True)`, with the final hidden state as the query and the LSTM outputs as the values
   - The last LSTM step is concatenated with the attention context, then `Dense(32, relu) -> Dropout(0.2) -> Dense(1, linear)`
   - About 22k parameters, trained for 20 epochs with batch size 32
7. **Forecast and validation**: predict the next price from the last 10 rows. Then try two extra files: daily HRC data (`Hot Rolled Coil Futures Historical Data.csv`) and a small monthly file (`validation_material.csv`, prices in CNY/mt).

## Tech stack

Python, pandas, NumPy, scikit-learn (`MinMaxScaler`), TensorFlow / Keras, Matplotlib, Jupyter.

## Project structure

```
.
├── main.ipynb   # the full pipeline: cleaning, merging, sequencing, LSTM-attention model, forecast
└── notes.txt    # project goal: target materials (alloy steel, plastics, flat steel) and factors (inflation, exchange rates)
```

## Setup

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib jupyter
```

The CSV files the notebook reads are **not committed**. Place them next to `main.ipynb`:

| File | Used for |
| --- | --- |
| `fin_dataset.csv` | Weekly HRC futures prices (training data) |
| `support_fin_data.csv` | Monthly macro indicator with `Actual` and `Consensus` values |
| `Hot Rolled Coil Futures Historical Data.csv` | Daily HRC prices used as a test set |
| `validation_material.csv` | Monthly validation figures (CNY/mt) |

## Usage

```bash
jupyter notebook main.ipynb
```

Run the cells from top to bottom. The forecast cell prints `Predicted Future Price`.

## Known limitations / TODO

- Only HRC steel is modelled so far. Plastics, other steels and exchange rates from `notes.txt` are not implemented yet, and the hard-coded WPI list (`year2025`) is defined but never used.
- The source data is sorted newest-first and is not re-sorted before windowing, so the sequences run backwards in time.
- After the month-level merge, only 5 rows of the daily test file have matching macro data, and the notebook notes this is too little data.
- The validation step refits the feature scaler on `validation_material.csv`, whose columns differ from the training features. With 11 rows and a 10-step lookback, the sequence split is degenerate.
- There is no saved model, `requirements.txt` or script entry point. Everything lives in the notebook.
