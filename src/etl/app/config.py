from dataclasses import dataclass 

from common.app.domainconfig import DomainConfig 
from common.app.ports import IRepository 


@dataclass
class ETLConfig(DomainConfig):   
    quarantine_table:str 
    report_table:str 
    repo:IRepository 
