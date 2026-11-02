import pandas as pd
from datetime import datetime

import pandas as pd 
import pandera.pandas as pa 


def split(featured: pd.DataFrame, split_time: datetime) -> tuple[pd.DataFrame, pd.DataFrame]:
    '''
    Split an already-featured frame at split_time.

    Feature engineering must run over the whole series *before* this, not on each side
    separately: the lag and rolling features reach back up to 336 hours, so a test set built
    on its own has no history for its first two weeks and silently loses those rows to
    dropna(). Splitting afterwards lets test rows use real observed history, which is what
    would be known at prediction time anyway — the features only ever look backwards.
    '''
    train = featured[featured['time'] < split_time].copy()
    test = featured[featured['time'] >= split_time].copy()
    return train, test


def schema_validations(data:pd.DataFrame, schema: type[pa.DataFrameModel]) -> pd.DataFrame:
    try:
        schema.validate(data, lazy=True)
        return pd.DataFrame(columns=['index', 'column', 'check', 'error_type'])
    except pa.errors.SchemaErrors as e:
        cases:pd.DataFrame = e.failure_cases
        df = cases[['index', 'column', 'check']].reset_index(drop=True)
        df['error_type'] = pa.errors.SchemaErrors.__name__
        return df