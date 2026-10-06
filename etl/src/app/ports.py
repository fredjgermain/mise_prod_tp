import pandas as pd 
from dataclasses import dataclass
from typing import Callable
from .filter import Filter 

from datetime import datetime
import portion as P
from portion import Interval

    # compare intervals
    # difference 
    # union 

@dataclass
class IDataSource:
    _fetch_func:Callable[[tuple[datetime, datetime]], pd.DataFrame]
    
    def fetch(self, interval:Interval) -> pd.DataFrame:
        self._fetch_func(interval)
        pass
        return 


class IRepository:

    def create(table:str, data:list[dict]) -> list[dict]:
        pass 

    def read(table:str, filter:Filter|None = None) -> list[dict]:
        pass 

    def update(table:str, filter:Filter, data:list[dict]) -> list[dict]:
        pass 

    def upsert(table:str, data:list[dict]) -> list[dict]:
        pass 

    def delete(table:str, filter:Filter|None = None) -> list[dict]:
        pass 



class IDataSourceError(Exception): 
    pass 

class IRepositoryError(Exception): 
    pass 