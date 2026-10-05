import pandas as pd 
from dataclasses import dataclass
from ..app.interval import Interval 
from ..app.ports import IDataSource


@dataclass
class DataSource(IDataSource): 
    
    def fetch(self, intervals:Interval) -> pd.DataFrame:
        ''' 
        Takes an interval object 
        fetches and returns each sub interval 
        ''' 

        fetched = pd.concat([ self._fetch_func(start, end) for (start, end) in intervals ]) # get start/end 
        return fetched


