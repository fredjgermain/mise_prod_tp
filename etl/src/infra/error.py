from ..app.ports import IDataSourceError, IRepositoryError



class DatasourceError(IDataSourceError): 
    pass 

class RepositoryError(IRepositoryError): 
    pass 

