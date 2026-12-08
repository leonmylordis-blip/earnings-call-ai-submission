# Read the Call, Beat the Open: An AI Edge in Earnings Calls

AI for Finance (MiF AG-1) capstone, Type A: applied project with real data.

The project tests whether machine-learning models that read earnings-call transcripts can predict returns. It uses about 16,000 calls from 308 S&P 500 firms between 2012 and 2025, and measures returns at four horizons:

1. the move before the first tradable open;
2. the entry day;
3. the first week;
4. the following quarter.

## Reproduce

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute capstone_earnings_calls.ipynb --ExecutePreprocessor.timeout=-1
```

The full run takes under two hours on a 2-core CPU. Most of that is the sentence-embedding step, which takes about 40 minutes; set `FAST=1` to skip it. Every table (`out/table_*.csv`, `out/results.json`) and every figure (`out/figs/`) in the manuscript is written by the notebook.

The same pipeline runs from the command line:
```bash
python src/build_text.py      # 1. parse calls and build text features (out/text_features.pkl)
python src/run_models.py      # 2-3. event panel and walk-forward models at four horizons
python src/report.py          # 4. tables and figures
```

## Data

| Source | Content | Access |
|---|---|---|
| Hugging Face `kurry/sp500_earnings_transcripts` (MIT licence) | 16,852 call transcripts split by speaker, with the call date and start time | Public, downloaded by `src/data_public.py` |
| Bloomberg: total-return index, open and close prices, monthly market cap | 310 tickers, Dec 2011 to Aug 2025, daily | Bloomberg (included with the course's permission) |
| Bloomberg `EARN_ANN_DT_TIME_HIST_WITH_EPS` | Announcement dates and times, actual and consensus EPS | Bloomberg (included with the course's permission) |
| Bloomberg: SPX, SPXT and SPY | Market benchmarks | Bloomberg (included with the course's permission) |
| Kenneth French Data Library | Daily Fama-French 5 factors plus momentum | Public |

The three Bloomberg exports are included in `data/bloomberg/` (`BBG_pull_v1_values.xlsx` index sheet, `BBG_pull_v2_values.xlsx` returns, earnings and market cap, `BBG_pull_v3_values.xlsx` open and close prices), shared for this course with the instructor's permission. To refresh or extend them, open the templates in `data/bloomberg/templates/` on any Bloomberg terminal: the Excel formulas fill automatically in about 10 minutes.

## Design choices that prevent look-ahead bias

- **Timing.** Calls are assumed to last 75 minutes. A trade can start only at the first market open after the call ends. Day 0 is the call date if the call starts before 16:00 New York time; otherwise it is the next trading day.
- **Scaling.** Every input is ranked against calls from the previous 365 days only. The TF-IDF vocabulary is fitted on 2012–2014 calls.
- **Firm-relative text features.** These compare a call with the same firm's earlier calls only.
- **Walk-forward estimation.** Models are refit every January from 2016 to 2025. Training rows must have a target window that closed before the test year starts: an embargo of 10 to 91 days, depending on the horizon. Validation uses the last 12 months of the training window.
- **Portfolio cutoffs.** Quintile cutoffs come from the previous 91 days of forecasts.

## Structure

```
src/data_public.py   public downloads (transcripts, factors)
src/text.py          call parsing (scripted remarks vs. Q&A) and dictionary features
src/build_text.py    text features, including Q-A evasiveness from TF-IDF and sentence embeddings
src/events.py        Bloomberg reader, event alignment, abnormal returns, trailing ranks
src/intraday.py      first-tradable-open timing, pre-open move, open-to-close and 5-day returns
src/models.py        OLS, elastic net, random forest, gradient boosting, neural net (walk-forward)
src/evaluate.py      rank IC, out-of-sample R², portfolios, costs, factor alphas
src/report.py        every table and figure
```

## Where the headline numbers come from

| Number in the manuscript and slides | File |
|---|---|
| Explained variation and rank IC by layer (numbers → + script → + live Q&A) | `out/table_layers.csv` |
| Hit rates (e.g. 67% → 72% for the 10% most bullish calls), fifth/tenth spreads, $ on a $10m pair, best case and likely | `out/table_desk.csv` |
| Which parts of the call carry the signal | `out/table_speakers.csv` |
| Forecast accuracy and Diebold-Mariano tests by model and horizon | `out/table_accuracy.csv`, `out/table_text_increment.csv` |
| Tradable strategies after the open | `out/table_portfolios.csv` |

The "likely" column applies an outside assumption (`LIKELY_SHARE = 1/3` in `src/report.py`), taken from published intraday studies rather than estimated from this data.

## Use of generative AI

Claude (Anthropic) assisted with the research design, the code and the drafting, as declared in the manuscript. The author is responsible for every result.
