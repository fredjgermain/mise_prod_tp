from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd
import pandera.pandas as pa
from portion import Interval

from common.app.ports import IRepository


type Transformer = Callable[[pd.DataFrame, Interval], pd.DataFrame]
type Featurer = Callable[[pd.DataFrame], pd.DataFrame]
type FutureFetcher = Callable[[Interval], pd.DataFrame]

# (curated table, curated schema, transformer, featurer, future fetcher)
type Source = tuple[str, type[pa.DataFrameModel], Transformer, Featurer, FutureFetcher]


@dataclass
class ForecastConfig:
    start: datetime                  # first hour to return
    end: datetime                    # last hour to return (included)

    model_path: Path                 # joblib file written by training
    repo: IRepository

    time_field: str                  # "time": hourly timestamp in the featured frame
    target: str                      # "Y"
    pred: str                        # "Y_pred"

    target_source: Source            # taxi
    exog_sources: list[Source]       # weather, holiday

    history_hours: int = 14 * 24 + 1     # hours of history taxi_features needs before an hour
