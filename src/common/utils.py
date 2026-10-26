import pandas as pd 
import pandera.pandas as pa 



def schema_validations(data:pd.DataFrame, schema: type[pa.DataFrameModel]) -> pd.DataFrame:
    try:
        schema.validate(data, lazy=True)
        return pd.DataFrame(columns=['index', 'column', 'check', 'error_type'])
    except pa.errors.SchemaErrors as e:
        cases:pd.DataFrame = e.failure_cases
        df = cases[['index', 'column', 'check']].reset_index(drop=True)
        df['error_type'] = pa.errors.SchemaErrors.__name__
        return df