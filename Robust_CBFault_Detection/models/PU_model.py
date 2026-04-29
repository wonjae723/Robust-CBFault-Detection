import os
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt

# ==========================================
# 1. Configuration & Hyperparameters
# ==========================================
SAMPLE_SHAPE = (64, 64)
BATCH_SIZE = 64
N_RUNS = 10
LATENT_DIM = 10
N_CLUSTERS = 30
N_EPOCHS = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SUB_FOLDERS = ['K001', 'K002', 'K003', 'K004', 'K005', 'K006']


# ==========================================
# 2. Utility Functions
# ==========================================
def get_bootstrap_threshold(distances, alpha=0.05, n_bootstraps=1000):
    """Calculate statistical threshold using bootstrap resampling."""
    percentile_val = (1.0 - alpha) * 100
    bootstrapped_thresholds = []
    n_samples = len(distances)

    for _ in range(n_bootstraps):
        sample = np.random.choice(distances, size=n_samples, replace=True)
        thresh = np.percentile(sample, percentile_val)
        bootstrapped_thresholds.append(thresh)

    return np.mean(bootstrapped_thresholds)


def load_pu_data(base_dir):
    """Load and split PU benchmark dataset."""
    train_data, test_data, true_labels = [], [], []

    # 2.1 Load Normal Data (70% Train, 30% Test)
    normal_dir = os.path.join(base_dir, "N")
    for sub_folder in SUB_FOLDERS:
        folder_path = os.path.join(normal_dir, sub_folder)
        if not os.path.isdir(folder_path):
            continue

        files = sorted([f for f in os.listdir(folder_path) if f.endswith('.npz')])
        samples = [
            np.abs(np.load(os.path.join(folder_path, f))['spectrogram'])
            for f in files
            if np.load(os.path.join(folder_path, f))['spectrogram'].shape == SAMPLE_SHAPE
        ]

        if not samples:
            continue

        random.shuffle(samples)
        split = int(len(samples) * 0.7)
        train_data.extend(samples[:split])
        test_data.extend(samples[split:])
        true_labels.extend([0] * (len(samples) - split))

    # 2.2 Load Abnormal Data (100% Test)
    for condition in os.listdir(base_dir):
        if condition == "N":
            continue
        folder_path = os.path.join(base_dir, condition)
        if not os.path.isdir(folder_path):
            continue

        files = sorted([f for f in os.listdir(folder_path) if f.endswith('.npz')])
        for f in files:
            stft = np.load(os.path.join(folder_path, f))['spectrogram']
            if stft.shape == SAMPLE_SHAPE:
                test_data.append(np.abs(stft))
                true_labels.append(1)

    return (
        torch.tensor(np.array(train_data), dtype=torch.float32).unsqueeze(1),
        torch.tensor(np.array(test_data), dtype=torch.float32).unsqueeze(1),
        np.array(true_labels)
    )


# ==========================================
# 3. Model Architecture (2D-CAE)
# ==========================================
class Conv2dAutoencoder(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        # Encoder (Matches Manuscript Table 5 exactly)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1), nn.LeakyReLU(0.01), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1), nn.LeakyReLU(0.01), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1), nn.LeakyReLU(0.01), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 8 * 8, latent_dim)
        )
        # Decoder (Matches Manuscript Table 5 exactly)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * 8 * 8), nn.Unflatten(1, (64, 8, 8)),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1), nn.LeakyReLU(0.01),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1), nn.LeakyReLU(0.01),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1), nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return z, out


# ==========================================
# 4. Main Execution Pipeline
# ==========================================
def main():
    parser = argparse.ArgumentParser(description='PU Dataset Fault Detection')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to PU npz directory (e.g. data/PU/npz)')
    args = parser.parse_args()

    results = {
        'auc': [],
        'thresh_05': [], 'far_05': [], 'tpr_05': [],
        'thresh_01': [], 'far_01': [], 'tpr_01': []
    }

    for run in range(N_RUNS):
        print(f"\n>>> Run {run + 1}/{N_RUNS}")

        random.seed(42 + run)
        np.random.seed(42 + run)
        torch.manual_seed(42 + run)

        x_train, x_test, y_test = load_pu_data(args.data_dir)

        if len(x_train) == 0:
            print("Error: No training data found. Check --data_dir.")
            return

        train_loader = DataLoader(TensorDataset(x_train), batch_size=BATCH_SIZE, shuffle=True)
        test_loader = DataLoader(TensorDataset(x_test), batch_size=BATCH_SIZE, shuffle=False)

        model = Conv2dAutoencoder().to(DEVICE)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)

        # 4.1 Training 2D-CAE
        model.train()
        for epoch in range(N_EPOCHS):
            total_loss = 0
            for batch in train_loader:
                inputs = batch[0].to(DEVICE)
                optimizer.zero_grad()
                latent, outputs = model(inputs)
                loss = criterion(outputs, inputs)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            scheduler.step()

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"[{epoch + 1:3d}/{N_EPOCHS}] Loss: {total_loss / len(train_loader):.6f}", end='\r')
        print()

        # 4.2 Latent Extraction & KMeans Clustering
        model.eval()
        with torch.no_grad():
            train_latents = np.vstack([model(batch[0].to(DEVICE))[0].cpu().numpy() for batch in train_loader])
            test_latents = np.vstack([model(batch[0].to(DEVICE))[0].cpu().numpy() for batch in test_loader])

        kmeans = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=42)
        kmeans.fit(train_latents)

        # 4.3 Novelty Scoring (MDD) & Bootstrap Threshold
        train_scores = cdist(train_latents, kmeans.cluster_centers_).min(axis=1)
        test_scores = cdist(test_latents, kmeans.cluster_centers_).min(axis=1)

        threshold_05 = get_bootstrap_threshold(train_scores, alpha=0.05)
        threshold_01 = get_bootstrap_threshold(train_scores, alpha=0.01)

        # 4.4 Evaluation Metrics
        auc = roc_auc_score(y_test, test_scores)
        results['auc'].append(auc)

        normal_idx, anom_idx = (y_test == 0), (y_test == 1)

        results['thresh_05'].append(threshold_05)
        results['far_05'].append(np.mean((test_scores > threshold_05)[normal_idx]))
        results['tpr_05'].append(np.mean((test_scores > threshold_05)[anom_idx]))

        results['thresh_01'].append(threshold_01)
        results['far_01'].append(np.mean((test_scores > threshold_01)[normal_idx]))
        results['tpr_01'].append(np.mean((test_scores > threshold_01)[anom_idx]))

        print(f"Result - AUC: {auc:.4f} | FAR (0.05): {results['far_05'][-1]:.4f} | TPR: {results['tpr_05'][-1]:.4f}")

        # 4.5 Visualization (Only on the last run)
        if run == N_RUNS - 1:
            print("\nGenerating Novelty Score Distribution Plot...")
            plt.rcParams.update(
                {'font.family': 'serif', 'axes.labelsize': 14, 'axes.titlesize': 16, 'legend.fontsize': 12})
            fig, ax = plt.subplots(figsize=(12, 6))

            norm_scores, abnorm_scores = test_scores[normal_idx], test_scores[anom_idx]
            x_norm = np.arange(len(norm_scores))
            x_abnorm = np.arange(len(norm_scores), len(norm_scores) + len(abnorm_scores))

            ax.scatter(x_norm, norm_scores, color='steelblue', label='Normal', alpha=0.8, s=15, edgecolors='none')
            ax.scatter(x_abnorm, abnorm_scores, color='firebrick', label='Abnormal', alpha=0.8, s=15, edgecolors='none')
            ax.axhline(y=threshold_05, color='black', linestyle='-', linewidth=2.0,
                       label=r'Threshold ($\alpha=0.05$)')

            ax.set_xlabel("Sample Index")
            ax.set_ylabel("Novelty Score (MDD)")
            ax.set_title("Novelty Score Distribution of Test Samples (PU Dataset)")
            ax.set_ylim(0, max(np.max(test_scores), threshold_05) * 1.1)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.legend(loc='upper left', frameon=False)
            plt.tight_layout()
            plt.show()

    # 4.6 Final Summary Report
    print("\n" + "=" * 55)
    print(f"Final Average Performance (Paderborn Dataset - {N_RUNS} Runs)")
    print("=" * 55)
    print(f"Average AUROC: {np.mean(results['auc']):.4f} ± {np.std(results['auc']):.4f}")

    print(f"\n[Significance Level 0.05]")
    print(f" - Avg Threshold: {np.mean(results['thresh_05']):.4f} ± {np.std(results['thresh_05']):.4f}")
    print(f" - Avg FAR      : {np.mean(results['far_05']):.4f} ± {np.std(results['far_05']):.4f}")
    print(f" - Avg TPR      : {np.mean(results['tpr_05']):.4f} ± {np.std(results['tpr_05']):.4f}")

    print(f"\n[Significance Level 0.01]")
    print(f" - Avg Threshold: {np.mean(results['thresh_01']):.4f} ± {np.std(results['thresh_01']):.4f}")
    print(f" - Avg FAR      : {np.mean(results['far_01']):.4f} ± {np.std(results['far_01']):.4f}")
    print(f" - Avg TPR      : {np.mean(results['tpr_01']):.4f} ± {np.std(results['tpr_01']):.4f}")
    print("=" * 55)


if __name__ == "__main__":
    main()