START = "2000-01-01"

FRED_SERIES = {
    "DEXSIUS": "SGD per USD",
    "DEXJPUS": "JPY per USD",
    "DEXUSAL": "USD per AUD",
    "DEXCHUS": "CNY per USD",
    "DEXKOUS": "KRW per USD",
    "DEXINUS": "INR per USD",
    "DEXTHUS": "THB per USD",
    "DEXMAUS": "MYR per USD",
    "DEXTAUS": "TWD per USD",
    "DEXHKUS": "HKD per USD",
    "DEXUSNZ": "USD per NZD",
    "DGS2": "US 2-year Treasury yield, %",
    "DGS10": "US 10-year Treasury yield, %",
}

FX_MAP = {
    "SGD": ("DEXSIUS", "invert"),
    "JPY": ("DEXJPUS", "invert"),
    "AUD": ("DEXUSAL", "as_is"),
    "CNY": ("DEXCHUS", "invert"),
    "KRW": ("DEXKOUS", "invert"),
    "INR": ("DEXINUS", "invert"),
    "THB": ("DEXTHUS", "invert"),
    "MYR": ("DEXMAUS", "invert"),
    "TWD": ("DEXTAUS", "invert"),
    "HKD": ("DEXHKUS", "invert"),
    "NZD": ("DEXUSNZ", "as_is"),
}

CORE = ["SGD", "JPY", "AUD", "CNY"]

BIS_POLICY_AREAS = {"JP": "JPY", "AU": "AUD", "CN": "CNY", "US": "USD"}

FIRM_EXPOSURE_SGD_M = {"USD": 40.0, "JPY": 12.0, "AUD": 8.0, "CNY": 15.0}
HEDGE_INSTRUMENTS = ["USD", "JPY"]
OUT_OF_SAMPLE_START = "2020-01-01"

SGD_RATE_PCT = 1.55
OPTION_TENOR_YEARS = 0.5
