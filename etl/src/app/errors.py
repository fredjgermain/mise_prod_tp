class ETLError(Exception):
    '''
    Base for pipeline errors.
    print(e) -> "[Stage] message (key=value, ...)" + the original error, if raised with `from e`
    '''
    stage = "ETL"
    default_message = "pipeline error"

    def __init__(self, message: str | None = None, **details):
        self.message = message or self.default_message
        self.details = details          # e.g. table='raw_weather', n_rows=3
        super().__init__(self.message)

    def __str__(self) -> str:
        text = f"[{self.stage}] {self.message}"
        if self.details:
            text += " (" + ", ".join(f"{k}={v}" for k, v in self.details.items()) + ")"
        if self.__cause__ is not None:
            text += f"\n  caused by {type(self.__cause__).__name__}: {self.__cause__}"
        return text


class ETLFailure(ETLError):
    default_message = "pipeline failed"

class ExtractionError(ETLError):
    stage = "Extraction"
    default_message = "could not fetch or store raw data"

class TransformationError(ETLError):
    stage = "Transformation"
    default_message = "could not validate or transform data"

class LoadingError(ETLError):
    stage = "Loading"
    default_message = "could not load curated data"