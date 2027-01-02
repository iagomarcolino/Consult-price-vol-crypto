"""Atualiza cotações e fechamentos diários de cripto com a mesma coleta."""
import json
import math
import os
import re
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# Em uma célula, o diretório de trabalho do Colab costuma ser /content.
IN_CELL = "__file__" not in globals()
ROOT = Path.cwd() if IN_CELL else Path(__file__).resolve().parent
if not IN_CELL and ROOT.name == "scripts":
    ROOT = ROOT.parent
DATA = ROOT / "data"
LOOKBACK = "400d"
INTERVAL = "1d"
TRADING_DAYS = 252
WINDOWS = {"weekly": 5, "monthly": 21, "quarterly": 63, "semiannual": 126}


def load_symbols(path):
    """Preserva o primeiro nome por ticker e aceita apresentações em setores distintos."""
    return parse_symbols(path.read_text(encoding="utf-8-sig"))


def parse_symbols(text):
    assets = json.loads(text)["assets"]
    if not isinstance(assets, list) or not assets:
        raise ValueError("Catálogo vazio ou inválido")
    ids, positions, sectors, symbols = set(), set(), {}, {}
    for i, asset in enumerate(assets, 1):
        if not isinstance(asset, dict):
            raise ValueError(f"Registro inválido: {i}")
        for key in ("id", "symbol", "name", "displaySymbol", "sector"):
            value = asset.get(key)
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError(f"Registro {i}: {key} inválido")
        for key in ("sectorOrder", "order", "decimals"):
            if type(asset.get(key)) is not int:
                raise ValueError(f"Registro {i}: {key} deve ser inteiro")
        sector, rank = asset["sector"], asset["sectorOrder"]
        pos = (sector, asset["order"])
        if min(rank, asset["order"]) < 1 or not 0 <= asset["decimals"] <= 20:
            raise ValueError(f"Registro {i}: ordem ou precisão inválida")
        if asset["id"] in ids or pos in positions or sectors.setdefault(sector, rank) != rank:
            raise ValueError(f"Registro {i}: ID, posição ou ordem de setor inconsistente")
        sym = asset["symbol"]
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]*", sym):
            raise ValueError(f"Símbolo inválido: {sym}")
        ids.add(asset["id"])
        positions.add(pos)
        symbols.setdefault(sym, asset["name"])
    return symbols


def _safe_float(x, ndigits=None):
    try:
        value = float(x)
    except (ValueError, TypeError, OverflowError):
        return None
    if not math.isfinite(value):
        return None
    return value if ndigits is None else round(value, ndigits)


def empty_quote(sym, name):
    return {
        "symbol": sym, "name": name, "price": None, "close_d1": None,
        "change_pts": None, "change_pct": None, "daily_7d": [],
        "vol_annual": None, "vol_semiannual": None, "vol_quarterly": None,
        "vol_monthly": None, "vol_weekly": None,
    }


def read_history(path, symbols, start, today):
    """Recupera só os valores realmente observados e ainda dentro da janela."""
    history = {sym: {} for sym in symbols}
    if not path.exists():
        return history
    previous = json.loads(path.read_text(encoding="utf-8"))
    if previous.get("version") != 1 or not isinstance(previous.get("data"), dict):
        raise ValueError("Formato de history.json desconhecido. Arquivo preservado.")
    for sym, points in previous["data"].items():
        if sym not in history:
            continue
        for day, value in points:
            when = date.fromisoformat(day)
            if start <= when < today:
                number = _safe_float(value)
                if number is None or number <= 0:
                    raise ValueError(f"Histórico inválido: {sym}, {day}")
                history[sym][day] = number
    return history


def write_outputs(outputs):
    """Prepara e valida os dois arquivos antes de substituir cada destino atomicamente."""
    staged = {}
    try:
        for path, payload in outputs.items():
            compact = path.name == "history.json"
            text = json.dumps(payload, ensure_ascii=False, allow_nan=False,
                              indent=None if compact else 2,
                              separators=(",", ":") if compact else None) + "\n"
            if path.is_file() and path.read_text(encoding="utf-8") == text:
                continue
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                             delete=False, prefix=path.name + ".") as f:
                staged[path] = Path(f.name)
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
        for path, tmp in staged.items():
            os.replace(tmp, path)
    finally:
        for tmp in staged.values():
            tmp.unlink(missing_ok=True)


def _extract_close_df(df: pd.DataFrame) -> pd.DataFrame:
    """Extrai a matriz de fechamentos (Close) para 1 ou vários tickers."""
    if df is None or df.empty:
        return pd.DataFrame()

    if "Close" in df.columns:
        close = df["Close"]
        if isinstance(close, pd.Series):
            close = close.to_frame()
        return close

    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            close = df.xs("Close", axis=1, level=0, drop_level=True)
            if isinstance(close, pd.Series):
                close = close.to_frame()
            return close

    return pd.DataFrame()


def _ann_vol_from_logret_window(logret: pd.DataFrame, window: int) -> pd.Series:
    """
    Vol anualizada estimada usando apenas os últimos 'window' retornos diários.
    Retorna Series indexada pelos tickers.
    """
    if logret is None or logret.empty:
        return pd.Series(dtype="float64")

    tail = logret.tail(window)

    # Precisa de pelo menos 2 observações para std com ddof=1
    if len(tail.index) < 2:
        return pd.Series(index=logret.columns, dtype="float64")

    return tail.std(axis=0, ddof=1) * np.sqrt(TRADING_DAYS)


def _try_get_live_price(sym: str):
    """
    Tenta puxar o preço 'agora' via fast_info/info.
    Se falhar, retorna None.
    """
    try:
        t = yf.Ticker(sym)
        fi = getattr(t, "fast_info", None)
        if fi and "lastPrice" in fi and fi["lastPrice"] is not None:
            return _safe_float(fi["lastPrice"])
    except Exception:
        pass

    try:
        t = yf.Ticker(sym)
        info = getattr(t, "info", None) or {}
        p = info.get("regularMarketPrice", None)
        if p is not None:
            return _safe_float(p)
    except Exception:
        pass

    return None


def _to_utc_day_index(idx) -> pd.DatetimeIndex:
    """
    Converte índice para UTC e normaliza para dia (00:00 UTC).
    - Se vier tz-naive, assume UTC (comum no yfinance).
    """
    idx = pd.to_datetime(idx)
    if getattr(idx, "tz", None) is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    return idx.normalize()


def _clean_close_index(close: pd.DataFrame, today_utc) -> pd.DataFrame:
    """
    Corrige o BUG do 'dia que não existe' / 'dia adiantado':
    - padroniza índice em UTC-day
    - remove datas duplicadas (keep=last)
    - remove qualquer linha no futuro (em relação ao hoje UTC)
    """
    if close is None or close.empty:
        return pd.DataFrame()

    close2 = close.copy()
    close2.index = _to_utc_day_index(close2.index)
    close2 = close2[~close2.index.duplicated(keep="last")]

    close2 = close2.loc[close2.index <= today_utc]
    return close2.sort_index()


def main():
    catalog = DATA / "assets_crypto.json"
    if IN_CELL:
        DATA.mkdir(exist_ok=True)
        if not catalog.exists() and (ROOT / catalog.name).is_file():
            catalog = ROOT / catalog.name
    if IN_CELL and not catalog.exists():
        from urllib.request import urlopen

        url = ("https://raw.githubusercontent.com/iagomarcolino/"
               "Consult-price-vol-crypto/main/data/assets_crypto.json")
        print("Consultando catálogo de criptomoedas no GitHub...")
        try:
            with urlopen(url, timeout=20) as response:
                raw = response.read()
        except OSError as exc:
            raise RuntimeError(
                f"Falha ao baixar o catálogo. Envie assets_crypto.json para {ROOT} "
                "e execute a célula novamente."
            ) from exc
        symbols = parse_symbols(raw.decode("utf-8-sig"))
    else:
        symbols = load_symbols(catalog)
    now = datetime.now(timezone.utc)
    midnight = pd.Timestamp(now).normalize()
    today = midnight.date()
    start = (midnight - pd.DateOffset(years=1)).date()
    history_path = DATA / "history.json"
    history = read_history(history_path, symbols, start, today)
    results = []
    tickers = list(symbols)

    for offset in range(0, len(tickers), 100):
        batch = tickers[offset:offset + 100]
        try:
            df = yf.download(
                tickers=batch, period=LOOKBACK, interval=INTERVAL,
                auto_adjust=False, progress=False, threads=True, group_by="column",
            )
        except Exception as exc:
            print(f"[WARN] Falha na coleta do lote: {exc}")
            results.extend(empty_quote(sym, symbols[sym]) for sym in batch)
            continue

        close = _clean_close_index(_extract_close_df(df), midnight)
        if len(batch) == 1 and list(close.columns) == ["Close"]:
            close = close.rename(columns={"Close": batch[0]})
        close = close.reindex(columns=batch).astype(float)
        close = close.where(np.isfinite(close) & (close > 0))
        # Preserva os parâmetros originais. Nunca preencher lacunas nos retornos.
        logret = np.log(close / close.shift(1))
        vols = {"annual": logret.std(axis=0, ddof=1) * np.sqrt(TRADING_DAYS)}
        for label, window in WINDOWS.items():
            vols[label] = _ann_vol_from_logret_window(logret, window)

        for sym in batch:
            quote = empty_quote(sym, symbols[sym])
            results.append(quote)
            s = close[sym].dropna()
            if s.empty:
                print(f"[WARN] Sem histórico novo para {sym}.")
                continue

            # Hoje ainda está em andamento. A cotação recente continua em marketdata.
            for idx, value in s.items():
                day = idx.date()
                if start <= day < today:
                    history[sym][day.isoformat()] = float(value)

            live = _try_get_live_price(sym)
            price = live if live is not None and live > 0 else float(s.iloc[-1])
            prev = float(s.iloc[-2]) if len(s) >= 2 else None
            quote["price"] = _safe_float(price, 6)
            quote["close_d1"] = _safe_float(prev, 6)
            if prev:
                change = price - prev
                quote["change_pts"] = _safe_float(change, 6)
                quote["change_pct"] = _safe_float(change / prev, 8)
            quote["daily_7d"] = [
                {"date": idx.date().isoformat(), "close": _safe_float(value, 6)}
                for idx, value in s.tail(7).items()
            ]
            for label, series in vols.items():
                quote["vol_" + label] = _safe_float(series.get(sym), 8)

    valid = sum(row["price"] is not None for row in results)
    if not valid:
        raise RuntimeError("Coleta sem preços válidos. Arquivos anteriores preservados.")

    market = {
        "generated_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "yfinance", "interval": INTERVAL, "lookback": LOOKBACK,
        "trading_days": TRADING_DAYS, "count": len(results), "data": results,
    }
    annual = {
        "version": 1, "source": "yfinance", "interval": INTERVAL, "timezone": "UTC",
        "start_inclusive": start.isoformat(), "end_exclusive": today.isoformat(),
        "count": len(history),
        "data": {sym: sorted(points.items()) for sym, points in history.items()},
    }
    write_outputs({history_path: annual, DATA / "marketdata.json": market})
    for path in (DATA / "marketdata.json", history_path):
        print(f"{path}: {path.stat().st_size / 1024:.1f} KiB")
    print(f"Preços válidos: {valid}/{len(results)}. Histórico UTC: [{start}, {today}).")


if __name__ == "__main__":
    main()
