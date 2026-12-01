"""Export: normalized DataFrame to one Parquet file per acquisition day."""

from __future__ import annotations

import datetime as dt
import logging
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)


def write_daily_parquet(
    df: pd.DataFrame,
    output_dir: Path,
    *,
    mission: str | None = None,
    merge_existing: bool = True,
) -> list[Path]:
    """Write ``df`` as daily Parquet files, named after the acquisition date.

    Rows are grouped by the calendar day of :obj:`start_time`; each group is
    written to ``{mission}_ocean_YYYYMMDD.parquet`` in ``output_dir`` with the
    PyArrow engine, Snappy compression and no index (see schema guarantee in
    ``AGENTS.md`` section 7).

    Args:
        df: DataFrame produced by :func:`~metadata_asf.extract.to_dataframe`;
            must provide a UTC-aware ``start_time`` column.
        output_dir: destination directory, created if missing (parents included);
            it is *not* cleared before writing, so this function can be re-run
            to top up a partial catalog day by day.
        mission: label used in the file names; falls back to the single
            ``platform`` value of the DataFrame, or ``"asf"`` when that is not
            available either.
        merge_existing: when ``True`` (default) and the target file already
            exists, the new rows are **unioned** with the rows of the existing
            file instead of replacing them: duplicate ``granule_id`` values keep
            the fresh row, and rows only present in the old file are retained so
            a re-harvest can never silently drop products a degraded or partial
            search no longer returns (issue #26). When ``False``, the existing
            file is replaced wholesale (legacy behaviour).

    Returns:
        The list of written file paths, sorted chronologically. Empty when
        ``df`` has no row.

    Raises:
        ValueError: if ``start_time`` is missing or not a UTC-aware datetime column.
    """
    if "start_time" not in df.columns:
        raise ValueError("df has no 'start_time' column; nothing can be grouped by day")

    dtype = df["start_time"].dtype
    if not isinstance(dtype, pd.DatetimeTZDtype):
        raise ValueError(
            f"'start_time' must be a timezone-aware datetime column, got dtype {dtype!s}"
        )
    if dtype.tz != dt.timezone.utc:
        raise ValueError(f"'start_time' must be pinned to UTC, got timezone {dtype.tz!s}")

    label = _resolve_mission_label(df, mission)
    output_dir.mkdir(parents=True, exist_ok=True)

    if df.empty:
        return []

    groups = df.groupby(df["start_time"].dt.date, sort=True)
    written: list[Path] = []
    bar = tqdm(
        groups,
        desc="Écriture Parquet",
        total=len(groups),
        disable=not sys.stdout.isatty(),
    )
    for day, chunk in bar:
        path = output_dir / f"{label}_ocean_{day:%Y%m%d}.parquet"
        if path.exists():
            existing = pd.read_parquet(path)
            # Warn on the fresh rows *before* merging: a re-harvest coming back with far
            # fewer rows than the file already holds signals a degraded API (issue #26).
            _warn_if_shrunken(path, existing, chunk)
            if merge_existing:
                chunk = _merge_existing(path, existing, chunk)
        chunk.to_parquet(path, engine="pyarrow", compression="snappy", index=False)
        size_ko = path.stat().st_size / 1024
        logger.info("Écrit %s — %d acquisitions (%.1f Ko)", path, len(chunk), size_ko)
        written.append(path)

    return sorted(written)


def _merge_existing(path: Path, existing: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    """Union ``fresh`` with the rows of the existing file at ``path``.

    The fresh rows are appended after the old ones and the result is de-duplicated on
    ``granule_id`` keeping the last occurrence, i.e. the fresh row wins a collision. Rows
    only present in the old file are retained, so a re-harvest whose search came back
    degraded or partial can never drop products already on disk (issue #26). The old
    file's columns are projected onto the fresh schema so a schema drift does not leak
    stale columns into the new file.

    Args:
        path: the existing target file (used only in log messages).
        existing: rows read from ``path``.
        fresh: the new rows about to be written.

    Returns:
        The unioned, de-duplicated DataFrame.
    """
    old = existing[[column for column in fresh.columns if column in existing.columns]]
    combined = pd.concat([old, fresh], ignore_index=True)
    if "granule_id" in combined.columns:
        combined = combined.drop_duplicates(subset=["granule_id"], keep="last")
    old_ids = set(existing["granule_id"]) if "granule_id" in existing.columns else set()
    fresh_ids = set(fresh["granule_id"]) if "granule_id" in fresh.columns else set()
    added = len(fresh_ids - old_ids)
    kept = len(old_ids - fresh_ids)
    logger.info(
        "Merged %s: %d fresh + %d previous row(s) -> %d row(s) (%d new, %d kept from "
        "the previous version).",
        path.name,
        len(fresh),
        len(existing),
        len(combined),
        added,
        kept,
    )
    return combined


def _warn_if_shrunken(path: Path, existing: pd.DataFrame, fresh: pd.DataFrame) -> None:
    """Warn when the fresh search returns far fewer rows than the file already holds.

    A re-harvest that comes back with less than half of the rows of the previous version
    may indicate a degraded API response or a clobbering bug; the file is still written
    (the union keeps the old rows), but the anomaly must be visible in the run log
    (issue #26).
    """
    if len(existing) and len(fresh) * 2 < len(existing):
        logger.warning(
            "%s: fresh search returned %d row(s) but the previous version holds %d; the "
            "union keeps the old rows — check the ASF API for this day.",
            path.name,
            len(fresh),
            len(existing),
        )


def _resolve_mission_label(df: pd.DataFrame, mission: str | None) -> str:
    """Pick the ``{mission}`` part of the daily file names."""
    if mission:
        return mission
    if "platform" in df.columns and not df.empty and df["platform"].notna().any():
        platforms = df["platform"].dropna().unique()
        if len(platforms) == 1:
            return str(platforms[0])
    return "asf"


__all__ = ["write_daily_parquet"]
