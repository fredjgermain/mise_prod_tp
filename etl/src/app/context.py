from dataclasses import dataclass
from datetime import datetime 
import portion as P
from portion import Interval


# change to dataclass for convenience ?
@dataclass
class ETLContext:
    run_id:str 

    interval:Interval 
    start_time:datetime 

    end_time:datetime | None = None 
    curated_interval:Interval | None = None 
    missing_interval:Interval | None = None 

    # force: replace raw with freshly fetched data. 
    refresh_raw = False 

    n_raw:int = 0 
    n_curated:int = 0 
    n_quarantined:int = 0 

    error:Exception | None = None 


    # def __init__(self, interval:Interval): 
    #     self.run_id:str = '' # generate run id 
    #     self.interval:Interval = interval 
    #     self.curated_interval:Interval = None 
    #     self.missing_interval:Interval = None 

    #     self.start_time:datetime = datetime.now()
    #     self.end_time:datetime | None = None 

    #     self.force = False

    #     self.n_raw:int = 0 
    #     self.n_curated:int = 0 
    #     self.n_quarantined:int = 0 

    #     self.error:Exception | None = None 

    

    