# For schema validation 
import pandera.pandas as pa 
from pandera.typing import Series 



# TABLE -----------------------------------------------------------------
QUARANTINE_PK = 'qid' 
QUARANTINE_TABLE = 'quarantined' 



# SCHEMA ----------------------------------------------------------------------
class QuarantineSchema(pa.DataFrameModel): 
    qid:Series[str] = pa.Field(unique=True) 
    run_id:Series[str] = pa.Field(default='') 
    payload:Series[dict] = pa.Field(default={}) 
    error:Series[str] = pa.Field(default=None) 

