import argparse

import mne
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
BASE_DIR = Path("C:/Users/JChum/physionet.org/files/chbmit/1.0.0")


EPOCH_LENGTH_SEC = 5.0
EPOCH_OVERLAP_SEC = 0.0

global GLOBAL_SEGMENT_ID

ANNOTATION_CSV = Path("C:/Users/JChum/physionet.org/files/chbmit/1.0.0/chb01")
EDF_DIR = Path(r"chb01")
OUTPUT_BASE_DIR = Path("experiment_2/sliced_eeg_segments")

def create_fixed_length_epochs(raw_segment, duration=EPOCH_LENGTH_SEC, overlap=EPOCH_OVERLAP_SEC):
    """
    Split a Raw EEG segment into fixed-length epochs.
    """
    epochs = mne.make_fixed_length_epochs(
        raw_segment,
        duration=duration,
        overlap=overlap,
        preload=True,
        reject_by_annotation=True,
        verbose=False,
    )

    return epochs

def clean_raw_eeg(raw):
    """
    Basic EEG preprocessing pipeline.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw EEG recording.

    Returns
    -------
    raw : mne.io.Raw
        Cleaned EEG recording.
    """

    # ----------------------------------------
    # Remove slow drift / very high frequencies
    # ----------------------------------------
    raw.filter(
        l_freq=0.5,
        h_freq=40,
        verbose=False
    )

    # ----------------------------------------
    # Remove mains electricity noise
    # CHB-MIT is US data -> 60 Hz
    # ----------------------------------------
    raw.notch_filter(
        freqs=60,
        verbose=False
    )

    # ----------------------------------------
    # Optional:
    # Resample to reduce compute cost
    # Keep 256 for now unless needed
    # ----------------------------------------
    # raw.resample(128)

    return raw 

def load_annotations(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = {"file", "label", "start_sec", "duration_sec"}
    missing = required_cols - set(df.columns)

    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    return df


def slice_file_segments(edf_path: Path, file_annotations: pd.DataFrame):
    print(f"\nLoading {edf_path.name}...")

    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    raw.set_meas_date(None)
    raw.set_annotations(None)
    segments = []

    # goes through each annotation for the edf file, and applies the slicing operation to create separate segments and
    # appends them to a list of segments

    for _, row in file_annotations.iterrows():
        label = row["label"]
        onset = float(row["start_sec"])
        duration = float(row["duration_sec"])
        end_time = onset + duration

        print(
            f"  Slicing {label}: "
            f"{onset:.1f}s → {end_time:.1f}s "
            f"({duration:.1f}s)"
        )

        print("Before crop:", raw.times[0], raw.times[-1])

        segment = raw.copy().crop(
            tmin=onset,
            tmax=end_time,
            include_tmax=False
        )

        print("After crop original:", segment.times[0], segment.times[-1])
        print("Segment:", segment.times[0], segment.times[-1])



        segments.append({
            "file": edf_path.name,
            "label": label,
            "onset_sec": onset,
            "duration_sec": duration,
            "end_sec": end_time,
            "raw_segment": segment,
        })

    return segments

def process_all_chb_folders():
    
    GLOBAL_SEGMENT_ID = 0
    # iterate through everything inside 1.0.0
    for folder in BASE_DIR.iterdir():

        all_segments = []

        # skip non-directories
        if not folder.is_dir():
            continue

        # only process folders beginning with "chb"
        if not folder.name.startswith("chb"):
            continue

        print(f"\nProcessing folder: {folder.name}")

        # find annotation CSV
        annotation_csv = folder / f"{folder.name}_full_phase_annotations.csv"

        # skip if annotation file missing
        if not annotation_csv.exists():
            print(f"Missing annotation CSV: {annotation_csv}")
            continue

        # output directory for this patient
        output_dir = OUTPUT_BASE_DIR / folder.name
        output_dir.mkdir(parents=True, exist_ok=True)

        # load annotation dataframe
        df = pd.read_csv(annotation_csv)

        # create all EEG segments
        segments = create_annotate_filter_eeg_readings(
            annotation_path=annotation_csv,
            output_path=output_dir,
            edf_dir=folder,
            dataframe=df,
        )
        all_segments.extend(segments)

        GLOBAL_SEGMENT_ID = save_epochs(all_segments, OUTPUT_BASE_DIR, GLOBAL_SEGMENT_ID)


def create_annotate_filter_eeg_readings(annotation_path: Path, output_path: Path, edf_dir: Path, dataframe: pd.DataFrame) -> list:

    annotations = load_annotations(dataframe)

    all_segments = []

    for file_name, file_annotations in annotations.groupby("file", sort=False):
        edf_path = edf_dir / file_name

        if not edf_path.exists():
            print(f"Skipping missing EDF file: {edf_path}")
            continue

        segments = slice_file_segments(edf_path, file_annotations)
        all_segments.extend(segments)

    print(f"\nCreated {len(all_segments)} labelled EEG segments.")

    return all_segments


def save_epochs(all_segments, output_path: Path, global_segment_id: int):
# Save each segment as fixed-length epochs
    for i, seg in enumerate(all_segments):
        safe_label = seg["label"].replace(" ", "_")

        epochs = create_fixed_length_epochs(
            seg["raw_segment"],
            duration=EPOCH_LENGTH_SEC,
            overlap=EPOCH_OVERLAP_SEC,
        )

        # zero-padded segment index
        segment_id = f"{global_segment_id:05d}"

        out_name = (
            f"segment_{segment_id}_"
            f"{Path(seg['file']).stem}_"
            f"{safe_label}_"
            f"{int(seg['onset_sec'])}_to_{int(seg['end_sec'])}_epo.fif"
        )

        out_path = output_path / out_name

        epochs.save(
            out_path,
            overwrite=True,
            verbose=False,
        )

        global_segment_id += 1

    return global_segment_id

def main():

    process_all_chb_folders()
    
    # parser = argparse.ArgumentParser(
    #     description="Parse CHB-MIT summary text into ML annotation CSV."
    # )

    # parser.add_argument(
    #     "--annotation",
    #     required=True,
    #     type=Path,
    #     help="Path to a CHB-MIT summary .txt file.",
    # )
    # parser.add_argument(
    #     "--edf-dir",
    #     required=True,
    #     type=Path,
    #     help="Path to the directory containing EDF files.",
    # )
    # parser.add_argument(
    #     "--output",
    #     required=True,
    #     type=Path,
    #     help="Path where the output annotation CSV should be saved.",
    # )

    # args = parser.parse_args()
    # df = pd.read_csv(args.annotation)

    # args.output.mkdir(exist_ok=True)

    # create_annotate_filter_eeg_readings(args.annotation, args.output, args.edf_dir, df)

   # epochs = mne.read_epochs(
   #     "sliced_eeg_segments/chb01_03_ictal_2996_to_3036_epo.fif",
   #     preload=True
   # )

    #epochs.plot(
    #    scalings=dict(eeg=100e-6),
    #    n_epochs=3,
    #    block=True
    #)


if __name__ == "__main__":
    main()