from dataclasses import dataclass 

from common.source import SourceConfig  
from common.ports import IRepository 


@dataclass(frozen=True) 
class ETLConfig(SourceConfig): 
    pipeline_name:str 
    quarantine_table:str 
    report_table:str 
    repo:IRepository 
