from dataclasses import dataclass
from datetime import datetime 
import portion as P
from portion import Interval


# change to dataclass for convenience ?
@dataclass
class ETLContext:
    interval:Interval
    run_id:str = '' # generate run id 
    curated_interval:Interval = None 
    missing_interval:Interval = None 

    start_time:datetime = datetime.now()
    end_time:datetime | None = None 

    force = False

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

    

    