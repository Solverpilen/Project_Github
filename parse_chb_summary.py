#!/usr/bin/env python3
"""
Parse CHB-MIT summary text files into phase annotation CSV rows.

Example:
    python parse_chb_summary.py \
        --summary chb01-summary.txt \
        --output chb01_full_phase_annotations.csv

Optional:
    python parse_chb_summary.py \
        --summary chb01-summary.txt \
        --output annotations.csv \
        --preictal-window 300
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def parse_time_to_seconds(time_text: str) -> int:
    """
    Convert times like:
        11:42:54
        1:44:37
        24:44:29

    into seconds.

    Some CHB summary files use 24:xx:xx instead of rolling over to 00:xx:xx,
    so we allow hours greater than 23.
    """
    parts = time_text.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Expected HH:MM:SS time, got: {time_text!r}")

    hours, minutes, seconds = map(int, parts)
    return hours * 3600 + minutes * 60 + seconds


def get_file_duration_seconds(start_time: str, end_time: str) -> int:
    """
    Compute EDF duration from File Start Time and File End Time.

    Handles normal same-day times and rollover-style times.
    """
    start_sec = parse_time_to_seconds(start_time)
    end_sec = parse_time_to_seconds(end_time)

    # If the end time rolled back past midnight, add 24 hours.
    if end_sec < start_sec:
        end_sec += 24 * 3600

    return end_sec - start_sec


def infer_patient_id(file_name: str) -> str:
    """
    Infer patient ID from EDF filename.

    Example:
        chb01_03.edf -> chb01
    """
    return file_name.split("_")[0]


def parse_summary_blocks(summary_text: str) -> list[dict]:
    """
    Parse each EDF file block in a CHB-MIT summary text file.

    Returns dictionaries like:
        {
            "file": "chb01_03.edf",
            "start_time": "13:43:04",
            "end_time": "14:43:04",
            "duration_sec": 3600,
            "seizures": [(2996, 3036)]
        }
    """
    file_block_pattern = re.compile(
        r"File Name:\s*(?P<file>\S+)\s*"
        r"File Start Time:\s*(?P<start_time>[0-9:]+)\s*"
        r"File End Time:\s*(?P<end_time>[0-9:]+)\s*"
        r"Number of Seizures in File:\s*(?P<n_seizures>\d+)"
        r"(?P<body>.*?)(?=\nFile Name:|\Z)",
        flags=re.DOTALL,
    )

    seizure_pattern = re.compile(
        r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s*seconds\s*"
        r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s*seconds",
        flags=re.IGNORECASE,
    )

    blocks: list[dict] = []

    for match in file_block_pattern.finditer(summary_text):
        file_name = match.group("file")
        start_time = match.group("start_time")
        end_time = match.group("end_time")
        n_seizures = int(match.group("n_seizures"))
        body = match.group("body")

        seizures = [
            (int(start), int(end))
            for start, end in seizure_pattern.findall(body)
        ]

        if len(seizures) != n_seizures:
            raise ValueError(
                f"{file_name}: summary says {n_seizures} seizure(s), "
                f"but parsed {len(seizures)} seizure start/end pair(s)."
            )

        blocks.append(
            {
                "file": file_name,
                "start_time": start_time,
                "end_time": end_time,
                "duration_sec": get_file_duration_seconds(start_time, end_time),
                "seizures": seizures,
            }
        )

    return blocks


def add_row(
    rows: list[dict],
    patient: str,
    file_name: str,
    sampling_rate_hz: int | None,
    label: str,
    start_sec: int,
    end_sec: int,
    notes: str,
) -> None:
    """
    Add one annotation row, ignoring zero-length or negative-length segments.
    """
    duration_sec = end_sec - start_sec

    if duration_sec <= 0:
        return

    rows.append(
        {
            "patient": patient,
            "file": file_name,
            "sampling_rate_hz": sampling_rate_hz,
            "label": label,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "duration_sec": duration_sec,
            "notes": notes,
        }
    )


def summary_to_annotations(
    summary_text: str,
    preictal_window_sec: int = 300,
) -> pd.DataFrame:
    """
    Convert a CHB-MIT summary file into an annotation dataframe.

    Labels:
        interictal = no seizure / non-seizure segment
        preictal   = window before seizure
        ictal      = seizure segment
    """
    sampling_rate_match = re.search(
        r"Data Sampling Rate:\s*(\d+)\s*Hz",
        summary_text,
        flags=re.IGNORECASE,
    )
    sampling_rate_hz = (
        int(sampling_rate_match.group(1))
        if sampling_rate_match
        else None
    )

    rows: list[dict] = []
    blocks = parse_summary_blocks(summary_text)

    for block in blocks:
        file_name = block["file"]
        patient = infer_patient_id(file_name)
        file_duration_sec = block["duration_sec"]
        seizures = sorted(block["seizures"])

        if not seizures:
            add_row(
                rows=rows,
                patient=patient,
                file_name=file_name,
                sampling_rate_hz=sampling_rate_hz,
                label="interictal",
                start_sec=0,
                end_sec=file_duration_sec,
                notes="no_seizure_in_file",
            )
            continue

        cursor = 0

        for seizure_start, seizure_end in seizures:
            if seizure_start < 0 or seizure_end > file_duration_sec:
                raise ValueError(
                    f"{file_name}: seizure ({seizure_start}, {seizure_end}) "
                    f"is outside file duration {file_duration_sec}s."
                )

            if seizure_end <= seizure_start:
                raise ValueError(
                    f"{file_name}: seizure end must be after start: "
                    f"{seizure_start} -> {seizure_end}"
                )

            preictal_start = max(cursor, seizure_start - preictal_window_sec)

            add_row(
                rows=rows,
                patient=patient,
                file_name=file_name,
                sampling_rate_hz=sampling_rate_hz,
                label="interictal",
                start_sec=cursor,
                end_sec=preictal_start,
                notes="before_preictal",
            )

            add_row(
                rows=rows,
                patient=patient,
                file_name=file_name,
                sampling_rate_hz=sampling_rate_hz,
                label="preictal",
                start_sec=preictal_start,
                end_sec=seizure_start,
                notes=f"{preictal_window_sec // 60}_minutes_before_seizure"
                if preictal_window_sec % 60 == 0
                else f"{preictal_window_sec}_seconds_before_seizure",
            )

            add_row(
                rows=rows,
                patient=patient,
                file_name=file_name,
                sampling_rate_hz=sampling_rate_hz,
                label="ictal",
                start_sec=seizure_start,
                end_sec=seizure_end,
                notes="seizure_period",
            )

            cursor = seizure_end

        add_row(
            rows=rows,
            patient=patient,
            file_name=file_name,
            sampling_rate_hz=sampling_rate_hz,
            label="interictal",
            start_sec=cursor,
            end_sec=file_duration_sec,
            notes="after_ictal",
        )

    return pd.DataFrame(
        rows,
        columns=[
            "patient",
            "file",
            "sampling_rate_hz",
            "label",
            "start_sec",
            "end_sec",
            "duration_sec",
            "notes",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse CHB-MIT summary text into ML annotation CSV."
    )

    parser.add_argument(
        "--summary",
        required=True,
        type=Path,
        help="Path to a CHB-MIT summary .txt file.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path where the output annotation CSV should be saved.",
    )
    parser.add_argument(
        "--preictal-window",
        type=int,
        default=300,
        help="Seconds before seizure to label as preictal. Default: 300.",
    )

    args = parser.parse_args()

    summary_text = args.summary.read_text(encoding="utf-8", errors="replace")

    annotations = summary_to_annotations(
        summary_text=summary_text,
        preictal_window_sec=args.preictal_window,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    annotations.to_csv(args.output, index=False)

    print(f"Saved {len(annotations)} annotation rows to {args.output}")


if __name__ == "__main__":
    main()
