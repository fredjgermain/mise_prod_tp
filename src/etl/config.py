from dataclasses import dataclass 

from common.domainconfig import DomainConfig 
from common.ports import IRepository 


@dataclass
class ETLConfig(DomainConfig):   
    quarantine_table:str 
    report_table:str 
    repo:IRepository 
