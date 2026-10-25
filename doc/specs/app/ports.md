== Ports 
IDataSource 
- fetcher:Callable[interval, arg] -> dataframe 
+ fetch(interval, args) -> dataframe 

IRepository 
+ create(table:str, data:list[dict]) -> list[dict] 
+ read(table:str, filter:Filter|None) -> list[dict] 
+ update(table:str, filter:Filter, data:list[dict]) -> list[dict] 
+ delete(table:str, filter:Filter) -> list[dict] 
+ upsert(table:str, data:Filter, on:tuple[str, ...]) -> list[dict] 

== Ports Error 
IRepositoryError 
IDataSourceError 
