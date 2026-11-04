# Open-Meteo weather APIs

Notes on the three Open-Meteo APIs relevant to `src/common/domain/weather.py`, checked against the live APIs on **2026-11-03** (local time) for New York (`latitude=40.71, longitude=-74.01`). Limits move with the current date; the dates below are the ones observed that day.

| API | Endpoint | Used in the project |
|---|---|---|
| Archive (historical weather) | `https://archive-api.open-meteo.com/v1/archive` | `weather_fetch_realized` |
| Forecast | `https://api.open-meteo.com/v1/forecast` | `weather_fetch_forecast` |
| Historical Forecast | `https://historical-forecast-api.open-meteo.com/v1/forecast` | not yet |

No API key is needed. Errors come back as HTTP 400 with a JSON body such as `{"error": true, "reason": "Parameter 'end_date' is out of allowed range ..."}`. The `reason` text is the most useful debugging information.

## Archive API

**What it is:** a reanalysis, i.e. a weather model re-run after the fact with observations fed in. The closest thing to measured values. The default `best_match` blends several sources.

**Limits (observed):**

- Dates from **1940-01-01** up to **today in UTC**. Anything outside fails: `Parameter 'start_date' is out of allowed range from 1940-01-01 to 2026-11-04`.
- The pure reanalysis (ERA5, `models=era5`) **lags about 5–6 days**: on 2026-11-03, ERA5 had values up to 2026-10-28, then nulls.
- The default `best_match` has **no gap**: it fills the most recent days from another model, up to the end of the UTC day. In the evening in New York, that already includes tomorrow (local).

**Remember:**

- **The last week or so is not reanalysis.** Those days are model values, probably revised later when ERA5 catches up. A dataset fetched today and re-fetched next week can differ on its last few days.
- `best_match` is not the same as ERA5 even on older days (2026-10-25: 19.0 °C with `best_match`, 18.3 °C with `era5`). Don't mix the two.
- Dates past the limit raise an error rather than returning nulls. Requesting `end_date` = "today" from local time is usually safe; "tomorrow" may fail depending on the hour.

## Forecast API

**What it is:** weather model predictions. Default `best_match` picks the best models for the location. For the US that includes high-resolution NOAA models.

**Limits (observed):**

| Parameter | Allowed |
|---|---|
| `forecast_days` | 0 to **16** (error message: `Allowed range 0 to 16`). Default 7 |
| `past_days` | 0 to **93** (error message: `Allowed range 0 to 93`; the docs say 92) |
| `start_date` / `end_date` | from **93 days back to 15 days ahead** (on 2026-11-03: `2026-08-03 to 2026-11-19`) |

`start_date` / `end_date` can replace `forecast_days` / `past_days` to ask for an exact range, within those limits.

**Remember:**

- **"Today" is the UTC date unless `timezone` is set** (see Time zones below). With the default, `forecast_days=1` returned 2026-11-04 on the evening of 2026-11-03 in New York.
- **The last forecast day can contain nulls**: with `forecast_days=16`, one value of the 16th day was null.
- **`past_days` values are not observations.** They are the forecast models' own predictions for those days, stitched together after the fact. See the comparison below.
- Forecast quality drops with distance: days 1–3 are reasonably reliable, days 10–16 much less.

## Historical Forecast API

**What it is:** past forecasts, archived. For any past date, it gives what the forecast models predicted for that day. Same parameters and variables as the Forecast API, but with `start_date` / `end_date` over a long period.

**Limits (observed, for New York with `best_match`):**

- **2017-01-01: all nulls. 2019-01-01 onwards: values.** Coverage starts somewhere between, and depends on the model and location. Open-Meteo documents data from 2022 for most models and earlier for some.
- It also returns the current forecast into the future (it returned up to 2026-11-10 on 2026-11-03).

**Why it matters:** a model trained on archive data and then fed forecasts receives inputs that behave differently from its training data (see the comparison below). Training on historical forecasts gives the model inputs like the ones it will receive in production, at the cost of a shorter history (from 2019 here instead of 1940).

## Archive vs forecast `past_days`: overlapping days are not the same

The archive (`A`) and the forecast with `past_days=92` (`F`) were compared for New York, 2026-10-01 to 2026-11-02:

| Variable | What was observed |
|---|---|
| `temperature_2m_max` / `min` | Close: usually within about 1 °C. The forecast tmax is usually a bit higher |
| `windspeed_10m_mean` | Forecast consistently higher, often by 2–5 km/h |
| `precipitation_sum` | Can differ a lot: 10-02 was 0.4 (A) vs 15.1 mm (F), 10-11 was 48.1 vs 23.7 mm. Light rain in the archive (0.2–1.7 mm) is often 0 in the forecast |
| `weathercode` | Differs on light-rain days: archive 51/53 (drizzle) or 61/63 (rain) where the forecast gives 3 (overcast) |

Samples (A / F):

| Date | tmax | tmin | prcp | wind | code |
|---|---|---|---|---|---|
| 2026-10-01 | 24.3 / 25.0 | 17.0 / 17.3 | 0.50 / 0.00 | 6.7 / 7.1 | 53 / 3 |
| 2026-10-02 | 29.0 / 30.0 | 19.0 / 18.6 | 0.40 / 15.10 | 10.2 / 11.6 | 51 / 65 |
| 2026-10-05 | 20.9 / 21.7 | 12.7 / 12.9 | 0.20 / 0.00 | 9.5 / 14.0 | 51 / 3 |
| 2026-10-11 | 15.6 / 16.0 | 12.5 / 13.5 | 48.10 / 23.70 | 9.9 / 11.1 | 65 / 63 |
| 2026-10-16 | 23.9 / 22.6 | 13.6 / 13.9 | 5.20 / 0.00 | 10.9 / 10.5 | 63 / 3 |
| 2026-10-26 | 21.7 / 22.8 | 6.8 / 6.4 | 0.00 / 0.00 | 6.9 / 8.1 | 0 / 0 |

They differ because they are different data sources: reanalysis with observations (archive) versus predictions with no observations fed back in (forecast).

**Consequences for the project:**

- **Use the archive wherever it has data.** `past_days` only fills gaps, and with the archive's `best_match` reaching today, there usually is no gap.
- **Training/production mismatch.** The model is trained on archive values but fed forecast values for future days. Expect differences, mostly for precipitation, wind and the weathercode-based flags.
- **The flags are affected most.** The daily `weathercode` is the most severe condition of the day, so a single hour of drizzle gives 51/53. `weather_wrangle` maps 51/53/55 to `icy_rain`, so the archive turns that flag on for every drizzle day, while the forecast mostly doesn't.
- **If the mismatch matters,** train on the Historical Forecast API (see above).

## Things to be careful about (all APIs)

- **Time zones.** Without `timezone`, daily values are computed over **UTC days** (midnight to midnight GMT), which is 19:00 to 19:00 in New York (20:00 in summer). Daily sums and min/max then mix two local days, and "today" switches at 19:00 local. The taxi data is in local time, so add `"timezone": "America/New_York"` to the parameters. Then `time` is the local date and the days line up.
- **Units.** Defaults: temperature °C, wind **km/h**, precipitation **mm**, snowfall **cm** (not mm). Change them with `temperature_unit`, `wind_speed_unit`, `precipitation_unit` if needed, and keep them the same for training and forecasting.
- **Variable names.** `weathercode` and `windspeed_10m_mean` are older spellings of `weather_code` and `wind_speed_10m_mean`. Both are still accepted.
- **Coordinates are snapped to the model grid.** The response's `latitude` / `longitude` / `elevation` may differ slightly from the request, and from one model or API to another.
- **Errors.** `weather_fetch_realized` and `weather_fetch_forecast` read `data["daily"]` directly. On an API error that raises a `KeyError`, which hides the `reason`. Check `res.raise_for_status()` or `data.get("error")` first.
- **Usage limits.** The free tier is for non-commercial use, with a cap on calls per minute, hour and day. Long ranges with many variables count as several calls. One request per pipeline run is fine; fetching year by year in a loop can hit the minute limit.
- **Weathercode meanings** ([WMO codes](https://open-meteo.com/en/docs#weather_variable_documentation)): 51/53/55 are drizzle (light, moderate, dense), not freezing; 56/57 are freezing drizzle; 66/67 are freezing rain; 71–77 are snow; 95/96/99 are thunderstorms (96/99 with hail). `weather_wrangle` currently groups 51/53/55 + hail + 56/57 into `icy_rain`, and 66/67 into nothing. Worth checking this is the intended meaning.

## How `weather_forecast` uses them

1. Past days: archive, from the interval start to yesterday, keeping only rows without nulls.
2. Every remaining day (today and later, plus any archive gap): forecast, with `past_days` for the gap and `forecast_days` for the future.
3. Interval limit: at most 15 days after today, the forecast's limit.

## Sources

- [Archive API documentation](https://open-meteo.com/en/docs/historical-weather-api)
- [Forecast API documentation](https://open-meteo.com/en/docs)
- [Historical Forecast API documentation](https://open-meteo.com/en/docs/historical-forecast-api)
- [Terms and usage limits](https://open-meteo.com/en/terms)
