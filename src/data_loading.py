# -*- coding: utf-8 -*-
from __future__ import annotations

import pandas as pd
from pandas.api.types import is_numeric_dtype
from typing import Dict, Tuple, Optional
from datasets import load_dataset

ORIGIN = "2025-01-01 00:00:00"
CTX_LEN = 512
PRED_LEN = 96
BEAM_LIMIT: Optional[int] = 100

def _hours_id_to_datetime(s: pd.Series, base: pd.Timestamp) -> pd.Series:
    if not is_numeric_dtype(s):
        s = pd.to_numeric(s, errors="coerce")
    return base + pd.to_timedelta(s.astype("Int64"), unit="h")

def _hf_split_to_df(ds_split, base_hour_offset: int) -> pd.DataFrame:
    df = ds_split.to_pandas()
    if "Time" in df.columns:
        df = df.rename(columns={"Time": "date"})
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "date"})
    base = pd.Timestamp(ORIGIN) + pd.to_timedelta(base_hour_offset, unit="h")
    df["date"] = _hours_id_to_datetime(df["date"], base)
    df = df.sort_values("date").reset_index(drop=True)
    non_time = [c for c in df.columns if c != "date"]
    non_time_sorted = sorted(non_time)
    keep = non_time_sorted if BEAM_LIMIT is None else non_time_sorted[:BEAM_LIMIT]
    return df[["date"] + keep]

def load_dlprb_from_hf() -> Dict[str, pd.DataFrame]:
    ds = load_dataset("netop/Beam-Level-Traffic-Timeseries-Dataset", "DLPRB")
    df_train = _hf_split_to_df(ds["train_0w_5w"], base_hour_offset=0)
    df_wk6   = _hf_split_to_df(ds["test_5w_6w"],  base_hour_offset=840)
    df_wk11  = _hf_split_to_df(ds["test_10w_11w"], base_hour_offset=1680)
    return {"train": df_train, "wk6": df_wk6, "wk11": df_wk11}

def load_modality_from_hf(modality: str):
    HF_DATASET = "netop/Beam-Level-Traffic-Timeseries-Dataset"
    ds = load_dataset(HF_DATASET, modality)
    df_train = _hf_split_to_df(ds["train_0w_5w"], base_hour_offset=0)
    df_wk6   = _hf_split_to_df(ds["test_5w_6w"],  base_hour_offset=840)
    df_wk11  = _hf_split_to_df(ds["test_10w_11w"], base_hour_offset=1680)
    df_wk11.columns = [modality+'_'+x if x!='date' else x for x in df_wk11.columns]
    df_train = pd.concat([df_train, df_wk6], ignore_index=True).sort_values("date").reset_index(drop=True)
    df_train.columns = [modality+'_'+x if x!='date' else x for x in df_train.columns]
    return df_train, df_wk11

def combine_splits(dfs: Dict[str, pd.DataFrame]):
    import pandas as pd
    df_all = pd.concat([dfs["train"], dfs["wk6"], dfs["wk11"]], ignore_index=True).sort_values("date").reset_index(drop=True)
    n_train = len(dfs["train"])
    n_wk6   = len(dfs["wk6"])
    n_wk11  = len(dfs["wk11"])
    ranges = {
        "train": (0, n_train),
        "wk6":   (n_train, n_train + n_wk6),
        "wk11":  (1680, 1680+168)
    }
    return df_all, ranges

def to_ttm_inputs(df_all: pd.DataFrame):
    timestamp_column = "date"
    id_columns = []
    target_columns = [c for c in df_all.columns if c != "date"]
    return {
        "timestamp_column": timestamp_column,
        "id_columns": id_columns,
        "target_columns": target_columns,
        "control_columns": [],
    }
