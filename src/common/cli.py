import argparse
from pathlib import Path

import pandas as pd
import portion as P

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "local.db"     # tp/data/local.db


def date_arg(value: str) -> pd.Timestamp:
    '''argparse type: "2026-08-05" or "2026-08-05 23:00" -> Timestamp.'''
    try:
        return pd.Timestamp(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"invalid date '{value}', expected YYYY-MM-DD[ HH:MM]") from e


def add_interval_args(parser: argparse.ArgumentParser, required: bool = True) -> None:
    parser.add_argument("--start", type=date_arg, required=required, help="interval start, included (YYYY-MM-DD[ HH:MM])")
    parser.add_argument("--end", type=date_arg, required=required, help="interval end, included (YYYY-MM-DD[ HH:MM])")


def interval_from_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> P.Interval:
    if args.start > args.end:
        parser.error(f"--start ({args.start}) is after --end ({args.end})")     # prints usage, exits with code 2
    return P.closed(args.start, args.end)


def add_db_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help=f"SQLite file (default: {DEFAULT_DB})")
