"""Listing schema, cleaning, validation and encoding of ad details."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import load_config

IMAR_CATEGORIES = [
    "Konut", "Ticari", "Ticari + Konut", "Villa", "Turizm",
    "Sanayi", "Tarla", "Bağ & Bahçe", "Depo & Antrepo", "Diğer",
]
TAPU_CODES = {  # ordinal: strength of title
    "Müstakil Tapulu": 3, "Kat İrtifakı": 3, "Kat Mülkiyeti": 3,
    "Hisseli Tapu": 2, "Tahsis": 1, "Zilliyet": 0, "Belirtilmemiş": np.nan,
}
KIMDEN = ["Sahibinden", "Emlak Ofisinden", "İnşaat Firmasından", "Bankadan"]

# columns every new-listing upload must have (template: templates/listings_template.csv)
REQUIRED_UPLOAD_COLS = ["latitude", "longitude", "fiyat_tl", "m2", "imar_durumu"]
OPTIONAL_UPLOAD_COLS = ["ilan_no", "ilan_tarihi", "mahalle", "emsal", "gabari", "tapu_durumu", "kimden"]
PRIVATE_COLS = ["url", "ilan_no"]   # never published


def _tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower().strip()


def _canon(value, options, aliases=None, default=None):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    v = _tr_lower(str(value))
    if aliases:
        for k, target in aliases.items():
            if k in v:
                return target
    for o in options:
        if _tr_lower(o) == v:
            return o
    return default


IMAR_ALIASES = {
    "ticari + konut": "Ticari + Konut", "ticari+konut": "Ticari + Konut", "konut + ticari": "Ticari + Konut",
    "tarla": "Tarla", "arazi": "Tarla", "bağ": "Bağ & Bahçe", "bahçe": "Bağ & Bahçe", "depo": "Depo & Antrepo", "sanayi": "Sanayi",
    "villa": "Villa", "turizm": "Turizm",
}
TAPU_ALIASES = {"müstakil": "Müstakil Tapulu", "hisseli": "Hisseli Tapu", "irtifak": "Kat İrtifakı",
                "mülkiyet": "Kat Mülkiyeti", "tahsis": "Tahsis", "zilliyet": "Zilliyet"}


def parse_number(x, thousands: bool = True):
    """Parse Turkish formatted numbers: '1.250.000 TL' -> 1250000, '1,5' -> 1.5, 'Belirtilmemiş' -> NaN.

    thousands=False for coordinates and ratios, where '29.528' is a decimal number, not 29528."""
    if x is None:
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip()
    if not s or _tr_lower(s) in {"belirtilmemiş", "serbest", "yok", "-", "nan"}:
        return np.nan
    s = re.sub(r"[^\d,.\-]", "", s)
    if "," in s and "." in s:          # 1.250.000,50
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:                     # 1,5
        s = s.replace(",", ".")
    elif thousands and (s.count(".") > 1 or re.fullmatch(r"\d{1,3}(\.\d{3})+", s)):   # 1.250.000
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def clean_listings(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise raw listing columns and compute the label unit_tl_m2 = Fiyat / m²."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    for c in ["fiyat_tl", "m2", "emsal", "gabari", "latitude", "longitude"]:
        if c not in df:
            df[c] = np.nan
        df[c] = df[c].map(lambda v, t=c in ("fiyat_tl", "m2"): parse_number(v, thousands=t))
    for c in ["imar_durumu", "tapu_durumu", "kimden", "ilan_tarihi", "ilan_no"]:
        if c not in df:
            df[c] = None
    df["imar_durumu"] = df["imar_durumu"].map(lambda v: _canon(v, IMAR_CATEGORIES, IMAR_ALIASES, "Diğer"))
    df["tapu_durumu"] = df["tapu_durumu"].map(lambda v: _canon(v, list(TAPU_CODES), TAPU_ALIASES, "Belirtilmemiş"))
    df["kimden"] = df["kimden"].map(lambda v: _canon(v, KIMDEN, None, "Belirtilmemiş"))
    df["ilan_tarihi"] = pd.to_datetime(df["ilan_tarihi"], errors="coerce", dayfirst=True).dt.strftime("%Y-%m-%d")
    df["unit_tl_m2"] = df["fiyat_tl"] / df["m2"]
    return df


def validate_listings(df: pd.DataFrame, require_price: bool = True) -> list[str]:
    """Return a list of human readable error messages (empty list = valid)."""
    errors: list[str] = []
    cols = [c.strip().lower() for c in df.columns]
    req = REQUIRED_UPLOAD_COLS if require_price else ["latitude", "longitude"]
    missing = [c for c in req if c not in cols]
    if missing:
        return [f"Missing required column(s): {', '.join(missing)}. "
                f"Required: {', '.join(req)}. See the template file."]
    if len(df) == 0:
        return ["The file has no rows."]
    d = clean_listings(df)
    lon0, lat0, lon1, lat1 = load_config()["study_area"]["bbox"]
    for i, r in d.iterrows():
        row = i + 2  # header + 1-based
        if np.isnan(r.latitude) or np.isnan(r.longitude):
            errors.append(f"Row {row}: latitude/longitude is empty or not a number.")
            continue
        if not (-90 <= r.latitude <= 90 and -180 <= r.longitude <= 180):
            errors.append(f"Row {row}: invalid coordinate ({r.latitude}, {r.longitude}).")
            continue
        if not (lon0 <= r.longitude <= lon1 and lat0 <= r.latitude <= lat1):
            hint = " (latitude and longitude may be swapped)" if (lon0 <= r.latitude <= lon1 and lat0 <= r.longitude <= lat1) else ""
            errors.append(f"Row {row}: point ({r.latitude:.5f}, {r.longitude:.5f}) is outside the study area{hint}.")
        if require_price:
            if not (r.fiyat_tl > 0):
                errors.append(f"Row {row}: fiyat_tl must be a positive number.")
            if not (r.m2 > 0):
                errors.append(f"Row {row}: m2 must be a positive number.")
        if not np.isnan(r.emsal) and not (0 < r.emsal <= 10):
            errors.append(f"Row {row}: emsal {r.emsal} is out of range (0–10).")
    return errors


def encode_ad_features(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric model features from the ad details."""
    out = pd.DataFrame(index=df.index)
    out["area_m2"] = df["m2"].astype(float)
    out["log_area"] = np.log1p(out["area_m2"])
    out["emsal"] = df["emsal"].astype(float)
    out["gabari"] = df["gabari"].astype(float)
    out["tapu_code"] = df["tapu_durumu"].map(TAPU_CODES).astype(float)
    out["kimden_sahibi"] = (df["kimden"] == "Sahibinden").astype(int)
    for cat in IMAR_CATEGORIES:
        out[f"imar_{slug(cat)}"] = (df["imar_durumu"] == cat).astype(int)
    return out


def slug(s: str) -> str:
    t = _tr_lower(s)
    for a, b in zip("çğıöşü", "cgiosu"):
        t = t.replace(a, b)
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")
