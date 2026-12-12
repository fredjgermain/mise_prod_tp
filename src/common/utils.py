import pandas as pd
import portion as P
from portion import Interval

from datetime import datetime
import pandera.pandas as pa 


def snap_interval(interval: Interval, step: str) -> Interval:
    '''Closed interval from the step containing interval.lower to the one containing interval.upper.
    [2026-12-04 18:00, 2026-12-06 05:00] with '1D' -> [2026-12-04, 2026-12-06]. Unchanged on its own grid.'''
    if interval.empty:
        return interval
    return P.closed(pd.Timestamp(interval.lower).floor(step), pd.Timestamp(interval.upper).floor(step))


def split_dataset(featured: pd.DataFrame, split_time: datetime) -> tuple[pd.DataFrame, pd.DataFrame]:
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


def cut_interval(interval: Interval, cut: pd.Timestamp, step: str | pd.Timedelta) -> tuple[Interval, Interval]:
    '''Split `interval` at `cut`: (part up to cut, included), (part from cut + step).'''
    left = interval & P.closed(-P.inf, cut)
    right = interval & P.closed(cut + pd.Timedelta(step), P.inf)     # '1D', '1h' or a Timedelta
    return left, right



def schema_validations(data:pd.DataFrame, schema: type[pa.DataFrameModel]) -> pd.DataFrame:
    try:
        schema.validate(data, lazy=True)
        return pd.DataFrame(columns=['index', 'column', 'check', 'error_type'])
    except pa.errors.SchemaErrors as e:
        cases:pd.DataFrame = e.failure_cases
        df = cases[['index', 'column', 'check']].reset_index(drop=True)
        df['error_type'] = pa.errors.SchemaErrors.__name__
        return df


def time_range(interval: Interval, time_delta: str) -> pd.DatetimeIndex:
    '''Every step of `time_delta` ('1h', '1D') inside `interval`. Open bounds and unions are respected.'''
    if interval.empty:
        return pd.DatetimeIndex([])
    times = pd.date_range(pd.Timestamp(interval.lower).ceil(time_delta),
                          pd.Timestamp(interval.upper).floor(time_delta), freq=time_delta)
    return times[[t in interval for t in times]]



# def parse_cli_options(argv: list[str] | None = None) -> dict:
#     '''
#     Parse options from a cli, return cli options in a dict 
#     '''
#     def parse_value(value: str):
#         try:
#             return json.loads(value)          # "5" -> 5, "0.3" -> 0.3, "true" -> True
#         except json.JSONDecodeError:
#             return value                      # "2025-04-01" and other text stay strings

#     tokens = sys.argv[1:] if argv is None else argv
#     config = {}
#     i = 0
#     while i < len(tokens):
#         token = tokens[i]
#         if not token.startswith("--"):
#             raise SystemExit(f"value '{token}' has no --option before it")
#         key = token.removeprefix("--")

#         has_value = i + 1 < len(tokens) and not tokens[i + 1].startswith("--")
#         config[key] = parse_value(tokens[i + 1]) if has_value else None
#         i += 2 if has_value else 1
#     return config