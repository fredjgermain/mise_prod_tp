
class ETLError(Exception):
    pass 

class ETLFailure(ETLError):
    pass 

class ExtractionError(ETLError):
    pass

class TransformationError(ETLError):
    pass

class LoadingError(ETLError):
    pass 

class DiscontinuityError(ETLError):
    pass