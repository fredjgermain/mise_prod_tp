from dataclasses import dataclass
from datetime import datetime


@dataclass 
class Interval: 
    start:datetime 
    end:datetime 

    def closed() -> 'Interval': 
        pass 