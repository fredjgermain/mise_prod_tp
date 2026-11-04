from pathlib import Path 

import common.domain.weather as weather 
import common.domain.taxi as taxi 
import common.domain.holiday as holiday 
import etl.app.quarantine as quarantine 
import etl.app.report as report 

from common.app.ports import IRepository 
from common.infra.local_repository import LocalRepository 



def reset_db(db_path:Path): 
    db_path.unlink(missing_ok=True) 

def init_repo(db_path:Path, tables_conf:list = []) -> IRepository: 
    # if DB does not exist 
    repo = LocalRepository(str(db_path)) 
    for table, schema, pk in tables_conf: 
        repo.create_table(table, schema, pk) # primary key could be composed of several columns 

    return repo 


