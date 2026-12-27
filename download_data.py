"""Download the official CONSTRAINT 2021 English splits into data/ and check their sizes."""
import os, urllib.request
import pandas as pd

URL = "https://huggingface.co/datasets/nanyy1025/covid_fake_news/resolve/main/{}.csv"
SIZES = {"train": 6420, "val": 2140, "test": 2140}
os.makedirs("data", exist_ok=True)
for name, n in SIZES.items():
    path = f"data/constraint_{name}.csv"
    urllib.request.urlretrieve(URL.format(name), path)
    rows = len(pd.read_csv(path))
    assert rows == n, f"{name}: expected {n} rows, got {rows}"
    print(name, rows)
