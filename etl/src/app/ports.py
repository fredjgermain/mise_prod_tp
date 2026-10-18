from .filter import Filter 



class IRepositoryError(Exception): 
    pass 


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

