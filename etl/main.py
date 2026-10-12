import pandas as pd 
import pandera.pandas as pa
from src.domain.weather import weather_fetch_realized, WeatherSchema

df = weather_fetch_realized('2026-10-01', '2026-10-06')

types = { k:str(t) for k, t in df.dtypes.to_dict().items()} 


print(df.shape)


def continuity_validation(data: pd.DataFrame, time_field: str, time_delta: str) -> pd.DataFrame:
    """
    partly with Claude 

    Return rows adjacent to a gap larger than `time_delta` in `time_field`.
    """
    times = data[time_field].sort_values()
    gap_before = times.diff() > pd.Timedelta(time_delta)
    gap_after = gap_before.shift(-1, fill_value=False)
    broken = times.index[gap_before | gap_after]
    return pd.DataFrame(
        {"errors": [{time_field: "Discontinuity"} for _ in broken]},
        index=broken,
    )


def schema_validation(data: pd.DataFrame, schema: type[pa.DataFrameModel]) -> pd.DataFrame: # [index, errors]
    '''
    partly with Claude 
    '''
    try:
        schema.validate(data, lazy=True)
        return pd.DataFrame(columns=["errors"])
    except pa.errors.SchemaErrors as e:
        cases:pd.DataFrame = e.failure_cases
        is_global = cases["index"].isna()

        global_errors = {}
        for row in cases[is_global].itertuples(index=False):
            if row.check == "column_in_dataframe":
                global_errors[row.failure_case] = "missing column"
            elif row.check.startswith("dtype("):
                expected = row.check.removeprefix("dtype('").removesuffix("')")
                global_errors[row.column] = f"wrong dtype should be {expected}"
            else:
                global_errors[row.column] = row.check

        row_errors = {
            idx: dict(zip(g["column"], g["check"]))
            for idx, g in cases[~is_global].astype({"index": int}).groupby("index")
        }

        index = data.index if global_errors else list(row_errors)
        errors = {i: global_errors | row_errors.get(i, {}) for i in index}
        return pd.Series(errors, name="errors").to_frame()



invalid = schema_validation(df, WeatherSchema) 
valid, quarantine = df.drop(index=invalid.index), df.loc[invalid.index] 

print(invalid) 

