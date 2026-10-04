


class ETLFailure(Exception):
    pass 


class ExtractionError(Exception):
    pass

class TransformationError(Exception):
    pass

class LoadingError(Exception):
    pass 

class DiscontinuityError(Exception):
    pass