import pandas as pd 




# def validate_schema(data: pd.DataFrame, schema: dict[str, str]) -> dict[str, SchemaError]:
#     '''
#     Part with Claude 
    
#     takes data and schema 
#     validate data's types against expected schema 
#     returns a dictionary of drifting or incorrect fields types. 
#         an empty dictionary is expected if all fields are valid. 
#     '''
#     result = {}
#     for field, expected in schema.items():
#         if field not in data.columns:
#             result[field] = MissingField(field)
#             continue

#         actual, expected_dtype = data[field].dtype, pandas_dtype(expected)
#         if actual == expected_dtype:
#             continue

#         error = DriftingType if actual.kind == expected_dtype.kind else IncorrectType
#         result[field] = error(field, expected_dtype, actual)
#     return result



# # test discontinuity from run. 
# def find_discontinuity(s: pd.Series, freq: str | pd.Timedelta | None = None) -> pd.Series: 
#     '''
#     -- With Claude
    
#     takes a time serie and a timedelta (daily:1D, hourly:1h) 
#     return time discontinuity 
#     '''
#     deltas = s.diff().dropna() 
#     step = pd.Timedelta(freq) if freq is not None else deltas.min() 
#     return s[s.diff() > step] 



def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Removes leading/trailing whitespace, lowercase, replace whitespaces with '_' """
    df = df.copy()
    df.columns = (
      df.columns
      .str.strip()                 # remove leading/trailing whitespace
      .str.lower()                 # lowercase
      .str.replace(r"\s+", "_", regex=True)  # replace whitespace with "_"
    )
    return df

