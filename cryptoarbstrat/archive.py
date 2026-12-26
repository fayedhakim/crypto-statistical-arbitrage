"""Read Binance spot klines from the public monthly and daily ZIP archives."""

from __future__ import annotations

import csv
import io
import math
import re
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd
import requests


class BinanceArchive:
    base = "https://data.binance.vision"
    catalog = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
    namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

    def __init__(self, cache: Path):
        self.cache = cache

    @staticmethod
    def _get(url, **kwargs):
        for attempt in range(3):
            try:
                response = requests.get(url, timeout=(10, 45), **kwargs)
                if response.status_code == 404:
                    return None
                if response.status_code != 429 and response.status_code < 500:
                    response.raise_for_status()
                    return response
                response.raise_for_status()
            except requests.RequestException as error:
                if (
                    error.response is not None
                    and error.response.status_code < 500
                    and error.response.status_code != 429
                ) or attempt == 2:
                    raise
                time.sleep(2**attempt)

    def symbols(self, quote: str) -> list[str]:
        prefix = "data/spot/monthly/klines/"
        params = {"list-type": "2", "delimiter": "/", "prefix": prefix}
        result = set()
        while True:
            response = self._get(self.catalog, params=params)
            if response is None:
                raise RuntimeError("Binance archive catalog is unavailable")
            tree = ET.fromstring(response.content)
            for item in tree.findall("s3:CommonPrefixes/s3:Prefix", self.namespace):
                symbol = item.text.removeprefix(prefix).rstrip("/")
                if symbol.endswith(quote) and re.fullmatch(r"[A-Z0-9]+", symbol):
                    result.add(symbol)
            cursor = tree.findtext("s3:NextContinuationToken", namespaces=self.namespace)
            if not cursor:
                return sorted(result)
            params["continuation-token"] = cursor

    def _read_file(self, symbol, interval, frequency, stamp):
        name = f"{symbol}-{interval}-{stamp}.zip"
        key = f"data/spot/{frequency}/klines/{symbol}/{interval}/{name}"
        path = self.cache / key
        contents = None
        if not path.exists():
            response = self._get(f"{self.base}/{key}")
            if response is None:
                return None
            contents = response.content
        rows = []
        with zipfile.ZipFile(io.BytesIO(contents) if contents is not None else path) as archive:
            with archive.open(name.removesuffix(".zip") + ".csv") as stream:
                for row in csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
                    if not row or row[0].strip().lower() in {"open_time", "open time"}:
                        continue
                    timestamp = int(row[0])
                    timestamp //= 1_000_000 if timestamp >= 10**15 else 1_000
                    opening, high, low, close, volume = map(float, row[1:6])
                    quote_volume = float(row[7])
                    values = (low, high, opening, close, volume, quote_volume)
                    if not all(map(math.isfinite, values)) or min(values[:4]) <= 0 or min(values[4:]) < 0:
                        raise ValueError(f"Invalid OHLCV row in {name}")
                    rows.append((timestamp, *values))
        if contents is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                temp.write(contents)
                pending = Path(temp.name)
            pending.replace(path)
        return rows

    def candles(self, symbol: str, interval: str, start: pd.Timestamp, end: pd.Timestamp):
        """Yield open timestamps in the half-open UTC range [start, end)."""
        month = start.normalize().replace(day=1)
        # Monthly archives are published after month-end. Daily files bridge the lag.
        recent = pd.Timestamp.now(tz="UTC").normalize().replace(day=1) - pd.DateOffset(months=1)
        lower, upper = int(start.timestamp()), int(end.timestamp())
        while month < end:
            next_month = month + pd.DateOffset(months=1)
            rows = self._read_file(symbol, interval, "monthly", month.strftime("%Y-%m"))
            if rows is None and month >= recent:
                rows = []
                day = max(month, start.normalize())
                while day < min(next_month, end):
                    rows.extend(self._read_file(symbol, interval, "daily", day.strftime("%Y-%m-%d")) or [])
                    day += pd.Timedelta(days=1)
            yield from (row for row in (rows or []) if lower <= row[0] < upper)
            month = next_month
