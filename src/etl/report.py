from dataclasses import dataclass
from datetime import datetime 
from portion import Interval

import pandera.pandas as pa
from pandera.typing import Series 
import portion as P

def _fmt_time(t) -> str:
    return t.strftime("%Y-%m-%d %H:%M")

# TABLE -----------------------------------------------------------------
REPORT_PK = 'run_id'
REPORT_TABLE = 'etl_reports'


# SCHEMA ----------------------------------------------------------------------
class ETLReportSchema(pa.DataFrameModel):
    run_id: Series[str] = pa.Field(unique=True)
    pipeline_name: Series[str]
    interval: Series[str]                      # portion string, e.g. "[2026-04-01T00:00:00,2026-08-05T00:00:00]"

    start_time: Series[pa.DateTime]
    end_time: Series[pa.DateTime]
    duration_s: Series[float] = pa.Field(ge=0)

    n_fetched: Series[int] = pa.Field(ge=0)
    n_raw: Series[int] = pa.Field(ge=0)
    n_curated: Series[int] = pa.Field(ge=0)
    n_quarantined: Series[int] = pa.Field(ge=0)

    time_field: Series[str]
    time_delta: Series[str]

    raw_table: Series[str]
    curated_table: Series[str]
    quarantine_table: Series[str]

    raw_schema: Series[str]                    # schema class name
    curated_schema: Series[str]

    status: Series[str] = pa.Field(isin=['success', 'failed'])
    error_type: Series[str] = pa.Field(nullable=True)
    error: Series[str] = pa.Field(nullable=True)


@dataclass
class ETLReport:
    run_id:str
    interval:Interval # tuple[datetime, datetime] 

    start_time:datetime 
    end_time:datetime 
    duration_s:float 

    n_fetched:int 
    n_raw:int 
    n_curated:int 
    n_quarantined:int 


    pipeline_name:str 
    
    time_field:str 
    time_delta:str 

    raw_table:str 
    curated_table:str 
    quarantine_table:str 

    raw_schema:pa.DataFrameModel 
    curated_schema:pa.DataFrameModel 
    
    error:Exception | None = None 

    def __str__(self) -> str:
        
        status = "FAILED" if self.error else "OK"
        lines = [
            f"-- {self.pipeline_name} | {status} | {self.duration_s:.2f} s | run {self.run_id[:8]}",
            f"   interval  {P.to_string(self.interval, conv=_fmt_time)}",
            f"   rows      fetched {self.n_fetched} | raw {self.n_raw} | curated {self.n_curated} | quarantined {self.n_quarantined}",
            f"   tables    {self.raw_table} -> {self.curated_table}",
        ]
        if self.error is not None:
            error = str(self.error).replace("\n", "\n             ")      # indent the "caused by" line
            lines.append(f"   error     {error}")
        return "\n".join(lines)