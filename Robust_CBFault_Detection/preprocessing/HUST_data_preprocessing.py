import os
import argparse
import numpy as np
import pandas as pd
import librosa
import torch
import torchvision.transforms as tr
from pathlib import Path

# ==========================================
# 1. Configuration & Hyperparameters
# ==========================================
SAMPLING_RATE = 51200.0  # Sampling rate for HUST dataset (51.2kHz)

# Segmentation Parameters (To exactly yield 79 segments from 512,000 rows)
CLIP_SECONDS = 0.25  # 0.25 seconds per segment (12,800 points)
HOP_SECONDS = 0.125  # 0.125 seconds overlap step (6,400 points)

SEGMENT_LENGTH = int(SAMPLING_RATE * CLIP_SECONDS)
SEGMENT_HOP = int(SAMPLING_RATE * HOP_SECONDS)

# STFT Parameters (Kept identical to PU dataset for fair evaluation)
N_FFT = 2048  # STFT window size
HOP_LENGTH = N_FFT // 2  # 50% overlap for temporal continuity

TARGET_SIZE = (64, 64)  # Target spatial dimension for 2D-CAE input


# ==========================================
# 2. Preprocessing Pipeline
# ==========================================
def process_spectrograms(csv_root, npz_root):
    # Resize transform to match the target size (64x64)
    resize_transform = tr.Resize(TARGET_SIZE, antialias=True)

    os.makedirs(npz_root, exist_ok=True)

    # Get all CSV files in the directory tree
    csv_files = []
    for root, _, files in os.walk(csv_root):
        for fn in files:
            if fn.lower().endswith(".csv"):
                csv_files.append(os.path.join(root, fn))

    print(f"Total CSV files found: {len(csv_files)}")

    total_npz = 0
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)

        # Handle column naming variations
        if 'vibration_signal' in df.columns:
            vibration_data = df['vibration_signal'].values
        else:
            vibration_data = df.iloc[:, 0].values

        if len(vibration_data) == 0:
            print(f"Warning: Empty signal skipped for {csv_path}")
            continue

        # 2.1 Segmentation: Sliding window with exact overlap to produce 79 segments
        segments = []
        for start_idx in range(0, len(vibration_data) - SEGMENT_LENGTH + 1, SEGMENT_HOP):
            segments.append(vibration_data[start_idx: start_idx + SEGMENT_LENGTH])

        stem = Path(csv_path).stem  # e.g., B500

        # Extract relative path to maintain folder structure
        rel_path = os.path.relpath(os.path.dirname(csv_path), csv_root)
        save_dir = os.path.join(npz_root, rel_path, stem)
        os.makedirs(save_dir, exist_ok=True)

        for idx, segment in enumerate(segments):
            # 2.2 Short-Time Fourier Transform (STFT)
            stft = librosa.stft(segment, n_fft=N_FFT, hop_length=HOP_LENGTH)
            mag = np.abs(stft)

            # 2.3 Convert to Tensor and resize to 64x64
            mag_tensor = torch.tensor(mag, dtype=torch.float32).unsqueeze(0)
            resized_mag_tensor = resize_transform(mag_tensor)

            # 2.4 Z-Score Normalization
            mean = resized_mag_tensor.mean()
            std = resized_mag_tensor.std() + 1e-6
            normalize = tr.Normalize(mean=[mean], std=[std])
            norm_mag_tensor = normalize(resized_mag_tensor).squeeze(0)

            # 2.5 Save as compressed .npz format
            norm_mag_array = norm_mag_tensor.numpy()
            save_path = os.path.join(save_dir, f"{stem}_seg{idx:03d}.npz")
            np.savez_compressed(save_path, spectrogram=norm_mag_array)
            total_npz += 1

        print(f"Processed {stem}: Generated {len(segments)} segments")

    print(f"\nHUST data preprocessing completed successfully. Total .npz files: {total_npz}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='HUST Dataset Preprocessing')
    parser.add_argument('--raw_dir', type=str, required=True,
                        help='Path to raw HUST csv directory (e.g. data/HUST/csv)')
    parser.add_argument('--npz_dir', type=str, required=True,
                        help='Path to save npz output (e.g. data/HUST/npz)')
    args = parser.parse_args()

    process_spectrograms(args.raw_dir, args.npz_dir)