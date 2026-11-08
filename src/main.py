from dataclasses import dataclass
from datetime import date
import tyro

@dataclass
class Config:
    start: date | None = None
    end: date | None = None
    arg1: str | None = None

config = tyro.cli(Config)

print(config)

