from .filter import Filter 
import pandera.pandas as pa 


class IRepositoryError(Exception): 
    pass 


class IRepository:

    def has_table(table:str) -> bool: 
        pass 

    def create_table(self, table: str, schema: type[pa.DataFrameModel], primary_key: list[str]) -> None:
        pass 

    def create(self, table:str, data:list[dict]) -> list[dict]:
        pass 

    def read(self, table: str, filter: Filter | None = None, columns: list[str] | None = None) -> list[dict]:
        pass 

    def update(self, table:str, filter:Filter, data:list[dict]) -> list[dict]:
        pass 

    def upsert(self, table:str, data:list[dict]) -> list[dict]:
        pass 

    def delete(self, table:str, filter:Filter|None = None) -> list[dict]:
        pass 

