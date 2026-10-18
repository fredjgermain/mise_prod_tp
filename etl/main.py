import pandas as pd 
import pandera.pandas as pa 
from src.domain.weather import weather_fetch_realized, WeatherSchema 

df = weather_fetch_realized('2026-10-01', '2026-10-05') 

df2 = weather_fetch_realized('2026-10-08', '2026-10-12') 

types = { k:str(t) for k, t in df.dtypes.to_dict().items()} 


print(df.shape)
print(df2.shape)



class DiscontinuityError(Exception):
    pass 


def continuity_validation(data: pd.DataFrame, time_field: str, time_delta: str) -> pd.DataFrame:
    """
    partly with Claude 

    Return rows adjacent to a gap larger than `time_delta` in `time_field`.
    """
    times = data[time_field].sort_values()
    gap_before = times.diff() > pd.Timedelta(time_delta)
    gap_after = gap_before.shift(-1, fill_value=False)
    broken = times.index[gap_before | gap_after]

    res = pd.DataFrame([{'index':i, 'column':time_field, 'check':'Discontinuity'} for i in broken])
    res['error_type'] = DiscontinuityError.__name__
    return res



# def continuity_validation(data: pd.DataFrame, time_field: str, time_delta: str) -> pd.DataFrame:
#     """
#     partly with Claude 

#     Return rows adjacent to a gap larger than `time_delta` in `time_field`.
#     """
#     times = data[time_field].sort_values()
#     gap_before = times.diff() > pd.Timedelta(time_delta)
#     gap_after = gap_before.shift(-1, fill_value=False)
#     broken = times.index[gap_before | gap_after]
#     return pd.DataFrame(
#         {"errors": [{time_field: "Discontinuity"} for _ in broken]},
#         index=broken,
#     )




def schema_validation(data: pd.DataFrame, schema: type[pa.DataFrameModel]) -> pd.DataFrame: # [index, errors]
    '''
    partly with Claude 

    
    '''
    try:
        schema.validate(data, lazy=True)
        return pd.DataFrame(columns=["error"])
    except pa.errors.SchemaErrors as e:
        cases:pd.DataFrame = e.failure_cases
        df = cases[['index', 'column', 'check']].reset_index(drop=True)
        df['error_type'] = pa.errors.SchemaErrors.__name__
        #df = df.set_index("index")
        return df



# def schema_validation(data: pd.DataFrame, schema: type[pa.DataFrameModel]) -> pd.DataFrame: # [index, errors]
#     '''
#     partly with Claude 
#     '''
#     try:
#         schema.validate(data, lazy=True)
#         return pd.DataFrame(columns=["errors"])
#     except pa.errors.SchemaErrors as e:
#         cases:pd.DataFrame = e.failure_cases
#         is_global = cases["index"].isna()

#         print(cases)

#         global_errors = {}
#         for row in cases[is_global].itertuples(index=False):
#             if row.check == "column_in_dataframe":
#                 global_errors[row.failure_case] = "missing column"
#             elif row.check.startswith("dtype("):
#                 expected = row.check.removeprefix("dtype('").removesuffix("')")
#                 global_errors[row.column] = f"wrong dtype should be {expected}"
#             else:
#                 global_errors[row.column] = row.check

#         row_errors = {
#             idx: dict(zip(g["column"], g["check"]))
#             for idx, g in cases[~is_global].astype({"index": int}).groupby("index")
#         }

#         index = data.index if global_errors else list(row_errors)
#         errors = {i: global_errors | row_errors.get(i, {}) for i in index}
#         return pd.Series(errors, name="errors").to_frame()


# invalid = schema_validation(df, WeatherSchema) 
# 

def testing_schema_validation(data:pd.DataFrame):
    data.loc[5, 'tmin'] = -200 # insert invalid data. 
    invalid = schema_validation(data, WeatherSchema) 
    return invalid
    #valid, quarantine = df.drop(index=invalid.index), df.loc[invalid.index] 
    #valid, quarantine = data.drop(index=invalid.index), data.loc[invalid.index] 

    # print('invalid')
    # print(invalid) 
    # print('valid')
    # print(valid) 
    # print('quarantine')
    # print(quarantine)


df = pd.concat([df, df2]).reset_index(drop=True) 

#df = df.sample(frac=1).reset_index(drop=True) 

errors = pd.concat([testing_schema_validation(df), continuity_validation(df, 'date', '1D')] )
print(errors)

#results = continuity_validation(df, 'date', '1D') 
#print(results)
