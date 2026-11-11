import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import tyro

import common.domain.weather as weather
import common.domain.taxi as taxi
import common.domain.holiday as holiday
from common.infra.local_repository import LocalRepository
from forecasting.config import ForecastConfig
from forecasting.pipeline import ForecastPipeline
from init_db import DEFAULT_DB

MODEL_PATH = Path(__file__).parent.parent / "artifacts" / "model.joblib"

TARGET_SOURCE = (taxi.CURATED_TABLE, taxi.TaxiCuratedSchema, taxi.taxi_transformer, taxi.taxi_features, taxi.taxi_future)
EXOG_SOURCES = [
    (weather.CURATED_TABLE, weather.WeatherCuratedSchema, weather.weather_transformer, weather.weather_features, weather.weather_future),
    (holiday.CURATED_TABLE, holiday.HolidayCuratedSchema, holiday.holiday_transformer, holiday.holiday_features, holiday.holiday_future),
]


@dataclass
class ForecastCliDto:
    start: datetime
    end: datetime
    db: Path = DEFAULT_DB


def main(argv: list[str] | None = None) -> int:
    args = tyro.cli(ForecastCliDto, args=argv)
    config = ForecastConfig(
        start=args.start, end=args.end,
        model_path=MODEL_PATH, repo=LocalRepository(str(args.db)),
        time_field="time", target="Y", pred="Y_pred",
        target_source=TARGET_SOURCE, exog_sources=EXOG_SOURCES,
    )
    context = ForecastPipeline(config).run()
    print(context.forecasted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
