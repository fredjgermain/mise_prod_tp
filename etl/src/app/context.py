from datetime import datetime 
from .interval import Interval 


# change to dataclass for convenience ?
class ETLContext:
    def __init__(self, interval:Interval, curated_interval:Interval = None, missing_interval:Interval = None): 
        self.run_id:str = '' # generate run id 
        self.interval:Interval = interval 
        self.curated_interval:Interval = curated_interval
        self.missing_interval:Interval = missing_interval

        self.start_time:datetime = datetime.now()
        self.end_time:datetime | None = None 

        self.n_raw:int = 0 
        self.n_curated:int = 0 
        self.n_quarantined:int = 0 

        self.error:Exception | None = None 

    

    