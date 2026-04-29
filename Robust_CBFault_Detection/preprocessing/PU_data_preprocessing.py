import os
import argparse
import numpy as np
import pandas as pd
import librosa
import torch
import torchvision.transforms as tr

# ==========================================
# 1. Configuration & Hyperparameters
# ==========================================
SAMPLING_RATE = 64000  # Sampling rate for PU dataset (64kHz)
SEGMENT_LENGTH = 64000  # Divide signal into 1-second segments

N_FFT = 2048  # STFT window size
HOP_LENGTH = N_FFT // 2  # 50% overlap for temporal continuity

TARGET_SIZE = (64, 64)  # Target spatial dimension for 2D-CAE input


# ==========================================
# 2. Preprocessing Pipeline
# ==========================================
def process_spectrograms(raw_dir, npz_dir):
    # Resize transform to match the target size (64x64)
    resize_transform = tr.Resize(TARGET_SIZE, antialias=True)

    for subfolder in sorted(os.listdir(raw_dir)):
        sub_raw_path = os.path.join(raw_dir, subfolder)
        sub_npz_path = os.path.join(npz_dir, subfolder)

        if not os.path.isdir(sub_raw_path):
            continue

        os.makedirs(sub_npz_path, exist_ok=True)
        print(f"Processing folder: {subfolder}")

        for filename in os.listdir(sub_raw_path):
            if not filename.endswith('.csv'):
                continue

            csv_path = os.path.join(sub_raw_path, filename)
            df = pd.read_csv(csv_path)

            if 'vibration_signal' not in df.columns:
                print(f"Warning: 'vibration_signal' not found in {filename}")
                continue

            vibration_data = df['vibration_signal'].values

            # 2.1 Segmentation: Split raw signal into 1-second segments
            num_segments = len(vibration_data) // SEGMENT_LENGTH
            segments = np.array_split(vibration_data[:num_segments * SEGMENT_LENGTH], num_segments)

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
                base_filename = os.path.splitext(filename)[0]
                save_path = os.path.join(sub_npz_path, f"{base_filename}_seg{idx:03d}.npz")
                np.savez_compressed(save_path, spectrogram=norm_mag_array)

    print("PU data preprocessing completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='PU Dataset Preprocessing')
    parser.add_argument('--raw_dir', type=str, required=True,
                        help='Path to raw PU csv directory (e.g. data/PU/csv)')
    parser.add_argument('--npz_dir', type=str, required=True,
                        help='Path to save npz output (e.g. data/PU/npz)')
    args = parser.parse_args()

    process_spectrograms(args.raw_dir, args.npz_dir)