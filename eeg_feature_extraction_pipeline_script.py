import mne
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import skew, kurtosis

# ============================================================
# CONFIGURATION
# ============================================================
EPOCH_DIR = Path("experiment_2/sliced_eeg_segments/Train")
OUTPUT_DIR = Path("experiment_2/sliced_eeg_segments/Train/extracted_features")
FINAL_FEATURES = pd.DataFrame()

OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# FEATURE EXTRACTION FUNCTIONS
# ============================================================
def compute_bandpower(psd, freqs, fmin, fmax):
    """
    Compute average power within a frequency band.
    """
    idx = np.logical_and(freqs >= fmin, freqs <= fmax)

    if np.sum(idx) == 0:
        return 0.0

    return np.mean(psd[idx])



def extract_epoch_features(epoch_data, sfreq):
    """
    Extract features from ONE epoch.

    Parameters
    ----------
    epoch_data : ndarray
        Shape = (n_channels, n_times)

    sfreq : float
        Sampling frequency.

    Returns
    -------
    dict
        Dictionary of extracted features.
    """

    feature_dict = {}

    n_channels = epoch_data.shape[0]

    for ch_idx in range(n_channels):
        signal = epoch_data[ch_idx]

        # ----------------------------------------------------
        # Time-domain features
        # ----------------------------------------------------
        feature_dict[f"ch_{ch_idx}_mean"] = np.mean(signal)
        feature_dict[f"ch_{ch_idx}_std"] = np.std(signal)
        feature_dict[f"ch_{ch_idx}_variance"] = np.var(signal)
        feature_dict[f"ch_{ch_idx}_rms"] = np.sqrt(np.mean(signal ** 2))
        feature_dict[f"ch_{ch_idx}_skewness"] = skew(signal)
        feature_dict[f"ch_{ch_idx}_kurtosis"] = kurtosis(signal)
        feature_dict[f"ch_{ch_idx}_peak_to_peak"] = np.ptp(signal)

        # ----------------------------------------------------
        # Frequency-domain features
        # ----------------------------------------------------
        freqs = np.fft.rfftfreq(len(signal), d=1 / sfreq)
        fft_vals = np.abs(np.fft.rfft(signal))

        psd = (fft_vals ** 2) / len(signal)

        # EEG Bands
        feature_dict[f"ch_{ch_idx}_delta_power"] = compute_bandpower(psd, freqs, 0.5, 4)
        feature_dict[f"ch_{ch_idx}_theta_power"] = compute_bandpower(psd, freqs, 4, 8)
        feature_dict[f"ch_{ch_idx}_alpha_power"] = compute_bandpower(psd, freqs, 8, 13)
        feature_dict[f"ch_{ch_idx}_beta_power"] = compute_bandpower(psd, freqs, 13, 30)
        feature_dict[f"ch_{ch_idx}_gamma_power"] = compute_bandpower(psd, freqs, 30, 40)

    return feature_dict


# ============================================================
# MAIN FEATURE EXTRACTION PIPELINE
# ============================================================
def extract_features_from_epoch_file(epoch_file_path):
    """
    Extract features from a single epoch FIF file.
    """

    print(f"\nProcessing: {epoch_file_path.name}")

    epochs = mne.read_epochs(
        epoch_file_path,
        preload=True,
        verbose=False,
    )

    data = epochs.get_data()

    # Shape:
    # (n_epochs, n_channels, n_times)
    print(f"Data shape: {data.shape}")

    sfreq = epochs.info["sfreq"]

    rows = []

    for epoch_idx, epoch_data in enumerate(data):
        feature_dict = extract_epoch_features(epoch_data, sfreq)

        # ----------------------------------------------------
        # Metadata
        # ----------------------------------------------------
        feature_dict["source_file"] = epoch_file_path.name
        feature_dict["epoch_index"] = epoch_idx

        # Try to infer label from filename
        filename_lower = epoch_file_path.name.lower()

        if "preictal" in filename_lower:
            feature_dict["label"] = "preictal"
        elif "interictal" in filename_lower:
            feature_dict["label"] = "interictal"
        elif "ictal" in filename_lower:
            feature_dict["label"] = "ictal"
        else:
            feature_dict["label"] = "unknown"

        rows.append(feature_dict)

    df = pd.DataFrame(rows)

    # --------------------------------------------------------
    # Ensure stable column ordering
    # --------------------------------------------------------
    metadata_columns = [
        "source_file",
        "epoch_index",
        "label",
    ]

    feature_columns = sorted(
        [col for col in df.columns if col not in metadata_columns]
    )

    ordered_columns = metadata_columns + feature_columns

    df = df[ordered_columns]

    return df

def extract_features():

    epoch_files = sorted(EPOCH_DIR.glob("*_epo.fif"))

    if not epoch_files:
        print("No epoch FIF files found.")
        return

    all_feature_dfs = []

    for epoch_file in epoch_files:
        df = extract_features_from_epoch_file(epoch_file)

        # ----------------------------------------------------
        # Save per-segment feature CSV
        # ----------------------------------------------------
        output_name = epoch_file.stem.replace("_epo", "_features") + ".csv"

        output_path = OUTPUT_DIR / output_name

        df.to_csv(output_path, index=False)

        print(f"Saved features to: {output_path}")

        all_feature_dfs.append(df)

    # --------------------------------------------------------
    # Combine ALL features into one master dataset
    # --------------------------------------------------------
    combined_df = pd.concat(all_feature_dfs, ignore_index=True)

    # Add global sequential epoch index
    combined_df.insert(
        0,
        "global_epoch_index",
        range(len(combined_df))
    )

    final_features = select_features(combined_df)

    combined_output_path = OUTPUT_DIR / "combined_feature_dataset.csv"

    combined_df.to_csv(combined_output_path, index=False)

    print("\n================================================")
    print(f"Combined dataset saved to: {combined_output_path}")
    print(f"Final dataset shape: {combined_df.shape}")
    print("================================================")

def select_features():

    KEEP_KEYWORDS = [
    "std",
    "variance",
    "rms",
    "peak_to_peak",
    "delta_power",
    "theta_power",
    "alpha_power",
    "beta_power",
    ]

    df = pd.read_csv(OUTPUT_DIR / "combined_feature_dataset.csv")

    metadata_cols = [
        "source_file",
        "epoch_index",
        "label",
    ]
    
    selected_columns = metadata_cols.copy()

    for col in df.columns:
        if any(keyword in col for keyword in KEEP_KEYWORDS):
            selected_columns.append(col)

    df = df[selected_columns]
    
    output_path = OUTPUT_DIR / "combined_selected_features.csv"

    df.to_csv(output_path, index=False)


def filtering_sampling():

    df = pd.read_csv(OUTPUT_DIR / "combined_selected_features_edited.csv")

    df = df.drop(columns=["source_file", "epoch_index"])

    # --------------------------------------------------------
    # Remove ictal
    # --------------------------------------------------------
    #df = df[df["label"] != "ictal"]

    # --------------------------------------------------------
    # Separate classes
    # --------------------------------------------------------
    preictal_df = df[df["label"] == "preictal"]
    interictal_df = df[df["label"] == "interictal"]

    # --------------------------------------------------------
    # Match interictal count to preictal count
    # --------------------------------------------------------
    n_preictal = len(preictal_df)

    interictal_sampled = interictal_df.sample(
        n=n_preictal,
        random_state=42
    )

    # --------------------------------------------------------
    # Combine balanced dataset
    # --------------------------------------------------------
    balanced_df = pd.concat(
        [preictal_df, interictal_sampled],
        ignore_index=True
    )

    # --------------------------------------------------------
    # Shuffle rows
    # --------------------------------------------------------
    balanced_df = balanced_df.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Save output
    # --------------------------------------------------------
    output_path = OUTPUT_DIR / "balanced_preictal_interictal.csv"

    balanced_df.to_csv(output_path, index=False)

    print("\nBalanced dataset created.")
    print(balanced_df["label"].value_counts())

def main():

    extract_features()
    select_features()
    filtering_sampling()



if __name__ == "__main__":
    main()
