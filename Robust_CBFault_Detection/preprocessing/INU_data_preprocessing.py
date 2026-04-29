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
SAMPLING_RATE = 8192  # Sampling rate for INU in-house dataset (8,192 Hz)
SEGMENT_LENGTH = 8192  # Divide signal into 1-second segments

# STFT Parameters (Matched exactly with the manuscript)
N_FFT = 128  # STFT window size (128)
HOP_LENGTH = 64  # 50% overlap (64)

TARGET_SIZE = (64, 64)  # Target spatial dimension for 2D-CAE input


# ==========================================
# 2. Preprocessing Pipeline
# ==========================================
def process_spectrograms(raw_dir, npz_dir):
    """
    INU 데이터셋을 위한 전처리 파이프라인.
    하위 폴더 구조(Condition/RPM/CSV)를 자동으로 감지하여 변환합니다.
    """
    # Resize transform to match the target size (64x64)
    resize_transform = tr.Resize(TARGET_SIZE, antialias=True)

    if not os.path.exists(raw_dir):
        print(f"Error: Base directory not found: {raw_dir}")
        return

    # Automatically detect all condition folders (N, SO, WO, WB, WI, SI, SB, etc.)
    conditions = [d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))]
    print(f"Found conditions: {conditions}")

    total_npz = 0
    for condition in conditions:
        print(f"\nProcessing condition: {condition}...")
        condition_raw_dir = os.path.join(raw_dir, condition)
        condition_npz_dir = os.path.join(npz_dir, condition)

        # 각 조건 폴더 내의 하위 RPM 폴더(300, 400 등) 순회
        for subfolder in sorted(os.listdir(condition_raw_dir)):
            sub_raw_path = os.path.join(condition_raw_dir, subfolder)
            sub_npz_path = os.path.join(condition_npz_dir, subfolder)

            if not os.path.isdir(sub_raw_path):
                continue

            os.makedirs(sub_npz_path, exist_ok=True)

            for filename in os.listdir(sub_raw_path):
                if not filename.endswith(".csv"):
                    continue

                csv_path = os.path.join(sub_raw_path, filename)
                df = pd.read_csv(csv_path)

                # 진동 신호 컬럼 확인
                if 'vibration' not in df.columns:
                    print(f"Warning: 'vibration' column missing in {filename}")
                    continue

                vibration_data = df['vibration'].values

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
                    total_npz += 1

    print(f"\nINU data preprocessing completed successfully. Total .npz files: {total_npz}")


if __name__ == "__main__":
    # PU, HUST와 동일하게 argparse 도입
    parser = argparse.ArgumentParser(description='INU In-house Dataset Preprocessing')

    # 기본값으로 이전 경로를 설정하여 편의성을 유지함
    parser.add_argument('--raw_dir', type=str,
                        default=r"C:/Users/kwj/PycharmProjects/bearing_project/2025bearing_setting/raw_data/6207",
                        help='Path to raw INU csv directory')
    parser.add_argument('--npz_dir', type=str,
                        default=r"C:/Users/kwj/PycharmProjects/bearing_project/2025bearing_setting/spectrogram/npz/6207",
                        help='Path to save npz output')

    args = parser.parse_args()

    process_spectrograms(args.raw_dir, args.npz_dir)