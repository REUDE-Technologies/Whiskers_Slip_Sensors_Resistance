## Streamlit export viewer (up to 6 datasets)

### Run

```bash
python3 -m streamlit run streamlit_app.py
```

### Input formats

- **Instrument export text**: header lines + a table with `Scan Relative Time` and `CH*` columns.
- **CSV**: must include a time column named `t` (seconds). Channel columns can be `CH1`, `CH2`, … or any numeric columns.

### What you can do

- Overlay time series across datasets (choose channels + time window)
- Normalize (z-score) per channel and/or smooth with a rolling mean window
- For each dataset: correlation matrix + lag matrix (max |xcorr| within ±N seconds)
- Compare one channel across all datasets + summary stats

