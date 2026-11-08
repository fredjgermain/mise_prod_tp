from pathlib import Path 

from common.app.ports import IRepository 
from common.infra.local_repository import LocalRepository 


DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "local.db"     # tp/data/local.db

def reset_db(db_path:Path): 
    db_path.unlink(missing_ok=True) 

def init_repo(db_path:Path, tables_conf:list = []) -> IRepository: 
    # if DB does not exist 
    repo = LocalRepository(str(db_path)) 
    for table, schema, pk in tables_conf: 
        repo.create_table(table, schema, pk) # primary key could be composed of several columns 

    return repo 


