import os
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt

# ==========================================
# 1. Configuration & Hyperparameters
# ==========================================
SUB_FOLDERS = ['500', '502', '504']

SAMPLE_SHAPE = (64, 64)
BATCH_SIZE = 64
N_RUNS = 10
LATENT_DIM = 10
N_CLUSTERS = 30
N_EPOCHS = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 2. Model Architecture (2D-CAE)
# ==========================================
class Conv2dAutoencoder(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super(Conv2dAutoencoder, self).__init__()
        # Encoder: Extract spatial features from spectrograms
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.01),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.01),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.01),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten()
        )
        self.fc_encoder = nn.Linear(64 * 8 * 8, latent_dim)

        # Decoder: Reconstruct spectrograms from latent features
        self.fc_decoder = nn.Linear(latent_dim, 64 * 8 * 8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.01),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.01),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        latent = self.fc_encoder(self.encoder(x))
        reconstructed = self.decoder(self.fc_decoder(latent).view(-1, 64, 8, 8))
        return latent, reconstructed  # latent first (bug fix)


# ==========================================
# 3. Data Loading Utility for HUST Dataset
# ==========================================
def load_hust_data(base_dir):
    train_data, test_data, true_labels = [], [], []

    # Load Normal Data (70% for Training, 30% for Testing)
    for folder_suffix in SUB_FOLDERS:
        normal_path = os.path.join(base_dir, f"N{folder_suffix}", f"N{folder_suffix}")
        if not os.path.exists(normal_path):
            continue

        files = [f for f in os.listdir(normal_path) if f.endswith('.npz')]
        random.shuffle(files)

        split_idx = int(len(files) * 0.7)
        for f in files[:split_idx]:
            train_data.append(np.load(os.path.join(normal_path, f))['spectrogram'].reshape(1, 64, 64))
        for f in files[split_idx:]:
            test_data.append(np.load(os.path.join(normal_path, f))['spectrogram'].reshape(1, 64, 64))
            true_labels.append(0)  # 0: Normal

    # Load Fault Data (100% for Testing)
    fault_types = ['B', 'I', 'O']  # Ball, Inner, Outer race faults
    for f_type in fault_types:
        for folder_suffix in SUB_FOLDERS:
            fault_path = os.path.join(base_dir, f"{f_type}{folder_suffix}", f"{f_type}{folder_suffix}")
            if not os.path.exists(fault_path):
                continue

            for f in os.listdir(fault_path):
                if f.endswith('.npz'):
                    test_data.append(np.load(os.path.join(fault_path, f))['spectrogram'].reshape(1, 64, 64))
                    true_labels.append(1)  # 1: Fault

    return (
        torch.tensor(np.array(train_data), dtype=torch.float32),
        torch.tensor(np.array(test_data), dtype=torch.float32),
        np.array(true_labels)
    )


# ==========================================
# 4. Training and Evaluation Pipeline
# ==========================================
def main():
    parser = argparse.ArgumentParser(description='HUST Dataset Fault Detection')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to HUST npz directory (e.g. data/HUST/npz)')
    args = parser.parse_args()

    final_results = {'auc': [], 'far_05': [], 'tpr_05': []}

    for run in range(N_RUNS):
        print(f"\n>>> Run {run + 1}/{N_RUNS}")

        random.seed(42 + run)
        np.random.seed(42 + run)
        torch.manual_seed(42 + run)

        x_train, x_test, y_test = load_hust_data(args.data_dir)

        train_loader = DataLoader(TensorDataset(x_train), batch_size=BATCH_SIZE, shuffle=True)
        model = Conv2dAutoencoder().to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        # 4.1 Training Phase (Feature Learning)
        model.train()
        for epoch in range(N_EPOCHS):
            for batch in train_loader:
                inputs = batch[0].to(DEVICE)
                optimizer.zero_grad()
                _, outputs = model(inputs)  # latent first, outputs second
                loss = criterion(outputs, inputs)
                loss.backward()
                optimizer.step()

        # 4.2 Latent Feature Extraction
        model.eval()
        with torch.no_grad():
            train_latents, _ = model(x_train.to(DEVICE))
            test_latents, _ = model(x_test.to(DEVICE))
        train_latents = train_latents.cpu().numpy()
        test_latents = test_latents.cpu().numpy()

        # 4.3 Multimodal Clustering (k-means)
        kmeans = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=42)
        kmeans.fit(train_latents)

        # 4.4 MDD (Multimodal Distribution Distance) Scoring
        train_scores = np.min(cdist(train_latents, kmeans.cluster_centers_, 'euclidean'), axis=1)
        test_scores = np.min(cdist(test_latents, kmeans.cluster_centers_, 'euclidean'), axis=1)

        # 4.5 Evaluation: AUROC and Bootstrap-based Threshold
        auc = roc_auc_score(y_test, test_scores)

        # Statistical threshold via Bootstrapping (Alpha = 0.05)
        boot_thresholds = [
            np.percentile(np.random.choice(train_scores, len(train_scores), replace=True), 95)
            for _ in range(1000)
        ]
        threshold = np.mean(boot_thresholds)

        far = np.mean(test_scores[y_test == 0] > threshold)
        tpr = np.mean(test_scores[y_test == 1] > threshold)

        final_results['auc'].append(auc)
        final_results['far_05'].append(far)
        final_results['tpr_05'].append(tpr)

        print(f"Run Result - AUC: {auc:.4f}, FAR: {far:.4f}, TPR: {tpr:.4f}")

    # Final Summary Report
    print("\n" + "=" * 50)
    print("Final Average Performance (HUST Dataset)")
    print("=" * 50)
    print(f"Average AUROC: {np.mean(final_results['auc']):.4f} ± {np.std(final_results['auc']):.4f}")
    print(f"Average FAR (Target 0.05): {np.mean(final_results['far_05']):.4f}")
    print(f"Average TPR: {np.mean(final_results['tpr_05']):.4f}")


if __name__ == "__main__":
    main()