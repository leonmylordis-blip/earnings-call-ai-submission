"""Download the public inputs: earnings-call transcripts (Hugging Face, MIT licence) and Fama-French factors."""
import os, io, zipfile, urllib.request
import pandas as pd

HF = "https://huggingface.co/datasets/kurry/sp500_earnings_transcripts/resolve/main/parquet_files/part-0.parquet"
FF = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FF_FILES = ["F-F_Research_Data_5_Factors_2x3_daily_CSV.zip", "F-F_Momentum_Factor_daily_CSV.zip"]


def transcripts(tickers, out="data/public/transcripts_314.pkl", start="2011-12-01"):
    """Stream the 3.5 GB parquet file and keep only our firms (about 1.3 GB in memory at peak)."""
    if os.path.exists(out):
        return pd.read_pickle(out)
    import fsspec, pyarrow.parquet as pq
    f = fsspec.open(HF, "rb", block_size=8 * 2**20).open()
    keep = []
    for b in pq.ParquetFile(f).iter_batches(batch_size=500, columns=["symbol", "year", "quarter", "date", "structured_content"]):
        d = b.to_pandas()
        keep.append(d[d.symbol.isin(set(tickers)) & (pd.to_datetime(d.date) >= start)])
    d = pd.concat(keep); os.makedirs(os.path.dirname(out), exist_ok=True); d.to_pickle(out)
    return d


def factors(folder="data/public"):
    os.makedirs(folder, exist_ok=True)
    for f in FF_FILES:
        if not os.path.exists(f"{folder}/{f.replace('_CSV.zip', '.csv')}"):
            req = urllib.request.Request(FF + f, headers={"User-Agent": "Mozilla/5.0"})
            zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(req, timeout=60).read())).extractall(folder)
