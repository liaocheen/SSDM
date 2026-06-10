import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, SpectralClustering
from sklearn.metrics import pairwise_distances
from scipy.optimize import linear_sum_assignment
import motmetrics as mm
import logging
from logging.handlers import RotatingFileHandler
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set(style="whitegrid")


class Config:
    INPUT_COL_MAPPING = {
        'latitude': ['latitude', 'lat', '纬度'],
        'longitude': ['longitude', 'lon', '经度'],
        'velocity': ['velocity', 'speed', 'v', '速度'],
        'altitude': ['altitude', 'h', '高度'],
        'heading': ['heading', 'hd', '航向角', '航向']
    }
    GT_ID_COL = 'point_index'
    FRAME_COL = 'frame_index'
    PRED_ID_COL = 'predicted_track_id'

    INPUT_COLS = list(INPUT_COL_MAPPING.keys())
    INPUT_DIM = len(INPUT_COLS)

    LATENT_DIM = 16
    HIDDEN_DIM = 64

    EPOCHS = 200
    LR = 1e-3
    LR_DECAY_RATE = 0.95
    LR_DECAY_STEP = 50
    RECONSTRUCTION_WEIGHT = 1.0
    SELF_EXPRESSION_WEIGHT = 0.5
    SPARSE_REG_WEIGHT = 0.01
    EARLY_STOP_PATIENCE = 20

    N_CLUSTERS = None

    DISTANCE_THRESH = 3.0
    GATE_THRESH = 5.0
    MAX_AGE = 30
    MIN_SURVIVAL_FRAMES = 5
    SAME_FRAME_PENALTY = 10.0
    TOP_K_NEIGHBORS = 20
    DBSCAN_MIN_SAMPLES = 3
    DBSCAN_EPS_MODE = 'kneedle'
    DBSCAN_EPS_FACTOR = 2.5
    DBSCAN_QUANTILE = 90

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    WARMUP_FRAMES = 50
    MAX_TRACKS_VIS = 50
    SAVE_DIR = f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    LOG_LEVEL = logging.INFO
    LOG_FILE_SIZE = 10 * 1024 * 1024
    LOG_FILE_BACKUP = 5
    BATCH_SIZE_INFERENCE = 1024


cfg = Config()


def init_logger():
    os.makedirs(cfg.SAVE_DIR, exist_ok=True)
    log_file = os.path.join(cfg.SAVE_DIR, "track_log.log")
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s')
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console.setLevel(cfg.LOG_LEVEL)
    file_handler = RotatingFileHandler(log_file, maxBytes=cfg.LOG_FILE_SIZE,
                                       backupCount=cfg.LOG_FILE_BACKUP, encoding='utf-8')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)
    logger = logging.getLogger("MOT-Tracker")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(console)
    logger.addHandler(file_handler)
    logger.propagate = False
    logger.info(f"日志系统初始化，日志文件: {log_file}")
    logger.info(f"使用设备: {cfg.DEVICE}")
    return logger


logger = init_logger()


def save_config():
    path = os.path.join(cfg.SAVE_DIR, "config.txt")
    with open(path, 'w', encoding='utf-8') as f:
        for k, v in cfg.__dict__.items():
            f.write(f"{k}: {v}\n")


def save_metrics(summary):
    path = os.path.join(cfg.SAVE_DIR, "evaluation_metrics.csv")
    summary.to_csv(path, encoding='utf-8-sig')
    logger.info(
        f"MOTA={summary['mota'].values[0]:.4f}, IDF1={summary['idf1'].values[0]:.4f}, IDSW={summary['num_switches'].values[0]}")


def save_track_results(df):
    path = os.path.join(cfg.SAVE_DIR, "track_results.csv")
    df.to_csv(path, index=False, encoding='utf-8-sig')


def load_and_preprocess_data(csv_path):
    logger.info(f"加载数据: {csv_path}")
    df = pd.read_csv(csv_path)
    df_cols = set(df.columns.str.lower())
    matched = {}
    missing = []
    for std, names in cfg.INPUT_COL_MAPPING.items():
        found = None
        for n in names:
            if n.lower() in df_cols:
                found = [c for c in df.columns if c.lower() == n.lower()][0]
                break
        if found:
            matched[std] = found
        else:
            missing.append(std)
    if missing:
        raise KeyError(f"缺少列: {missing}")
    df = df.rename(columns={v: k for k, v in matched.items()})
    for col in cfg.INPUT_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    for col in cfg.INPUT_COLS:
        mu, sigma = df[col].mean(), df[col].std()
        df = df[(df[col] >= mu - 3 * sigma) & (df[col] <= mu + 3 * sigma)]
    df[cfg.INPUT_COLS] = df[cfg.INPUT_COLS].interpolate(method='linear')
    df = df.dropna(subset=cfg.INPUT_COLS + [cfg.FRAME_COL])
    scaler = StandardScaler()
    df[cfg.INPUT_COLS] = scaler.fit_transform(df[cfg.INPUT_COLS])
    np.save(os.path.join(cfg.SAVE_DIR, "scaler_mean.npy"), scaler.mean_)
    np.save(os.path.join(cfg.SAVE_DIR, "scaler_scale.npy"), scaler.scale_)
    return df

def visualize_gt_vs_pred_points(df, title='GT vs Prediction'):
    save_path = os.path.join(cfg.SAVE_DIR, "gt_vs_pred_points.png")
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    FONT_SIZES = {'suptitle': 28, 'title': 24, 'label': 22, 'legend_title': 20, 'legend_text': 18}
    sns.scatterplot(data=df, x='longitude', y='latitude', hue=cfg.GT_ID_COL,
                    palette='tab20', ax=axes[0], s=50, legend='full', edgecolor='none')
    axes[0].set_title('Ground Truth', fontsize=FONT_SIZES['title'])
    axes[0].set_xlabel('Longitude', fontsize=FONT_SIZES['label'])
    axes[0].set_ylabel('Latitude', fontsize=FONT_SIZES['label'])
    legend0 = axes[0].get_legend()
    legend0.set_title(cfg.GT_ID_COL, prop={'size': FONT_SIZES['legend_title']})
    for text in legend0.get_texts():
        text.set_fontsize(FONT_SIZES['legend_text'])
    sns.scatterplot(data=df, x='longitude', y='latitude', hue=cfg.PRED_ID_COL,
                    palette='tab20', ax=axes[1], s=50, legend='full', edgecolor='none')
    axes[1].set_title('Predicted', fontsize=FONT_SIZES['title'])
    axes[1].set_xlabel('Longitude', fontsize=FONT_SIZES['label'])
    axes[1].set_ylabel('Latitude', fontsize=FONT_SIZES['label'])
    legend1 = axes[1].get_legend()
    legend1.set_title(cfg.PRED_ID_COL, prop={'size': FONT_SIZES['legend_title']})
    for text in legend1.get_texts():
        text.set_fontsize(FONT_SIZES['legend_text'])
    fig.suptitle(title, fontsize=FONT_SIZES['suptitle'])
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def visualize_tracks_lines(df, id_col=cfg.PRED_ID_COL, title=None):
    if title is None:
        title = f"Trajectories by {id_col}"
    save_path = os.path.join(cfg.SAVE_DIR, f"trajectories_{id_col}.png")
    plt.figure(figsize=(12, 9))
    unique_ids = pd.Series(df[id_col].unique()).dropna().astype(int)
    plot_ids = unique_ids[:cfg.MAX_TRACKS_VIS]
    palette = sns.color_palette("tab20", n_colors=len(plot_ids))
    for i, tid in enumerate(plot_ids):
        sub = df[df[id_col] == tid].sort_values(cfg.FRAME_COL)
        if sub.shape[0] < 2: continue
        plt.plot(sub['longitude'].values, sub['latitude'].values,
                 marker='o', markersize=5, linewidth=2, label=str(tid), alpha=0.8)
    plt.title(title, fontsize=20)
    plt.xlabel('Longitude', fontsize=18)
    plt.ylabel('Latitude', fontsize=18)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.legend(title=id_col, fontsize=14, title_fontsize=16, bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def visualize_loss_curve(losses: Dict[str, List[float]], title='Training Loss Curve'):
    save_path = os.path.join(cfg.SAVE_DIR, "loss_curve.png")
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(losses['Total Loss']) + 1), losses['Total Loss'], linewidth=3, label='Total Loss')
    plt.plot(range(1, len(losses['Reconstruction Loss']) + 1), losses['Reconstruction Loss'], linewidth=3,
             label='Reconstruction Loss')
    plt.plot(range(1, len(losses['Self-Expression Loss']) + 1), losses['Self-Expression Loss'], linewidth=3,
             label='Self-Expression Loss')
    plt.plot(range(1, len(losses['Sparse Loss']) + 1), losses['Sparse Loss'], linewidth=3,
             label='Sparse Regularization Loss')
    plt.xlabel('Epoch', fontsize=18)
    plt.ylabel('Loss', fontsize=18)
    plt.title(title, fontsize=20)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.legend(fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def visualize_latent_tsne(z_all, labels, epoch):
    from sklearn.manifold import TSNE
    save_path = os.path.join(cfg.SAVE_DIR, f"latent_tsne_epoch_{epoch}.png")
    tsne = TSNE(n_components=2, random_state=42)
    z_tsne = tsne.fit_transform(z_all)
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(z_tsne[:, 0], z_tsne[:, 1], c=labels, cmap='tab20', s=50, alpha=0.8)
    plt.title(f"Latent Features t-SNE (Epoch {epoch})", fontsize=20)
    plt.xlabel("t-SNE Dimension 1", fontsize=16)
    plt.ylabel("t-SNE Dimension 2", fontsize=16)
    plt.colorbar(scatter, label="Cluster ID")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

class KalmanFilterTracker:
    def __init__(self, dim_z=cfg.LATENT_DIM, dt=1.0):
        self.dim_z = dim_z
        self.dim_x = 2 * dim_z
        self.x = np.zeros((self.dim_x, 1))
        self.F = np.eye(self.dim_x)
        for i in range(dim_z):
            self.F[i, dim_z + i] = dt
        self.H = np.hstack((np.eye(dim_z), np.zeros((dim_z, dim_z))))
        self.Q = np.eye(self.dim_x) * 0.01
        self.R = np.eye(dim_z) * 0.1
        self.P = np.eye(self.dim_x) * 1.0

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:self.dim_z].flatten()

    def update(self, z):
        z = z.reshape(-1, 1)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(self.dim_x)
        self.P = (I - K @ self.H) @ self.P

class DeepSubspaceClusteringNet(nn.Module):
    """样本级自表达矩阵C的深度子空间聚类网络"""

    def __init__(self, n_samples, input_dim=cfg.INPUT_DIM, latent_dim=cfg.LATENT_DIM, hidden_dim=cfg.HIDDEN_DIM):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, input_dim)
        )
        self.C = nn.Parameter(torch.zeros(n_samples, n_samples))
        self.register_buffer('diag_mask', 1 - torch.eye(n_samples))

    def forward(self, x):
        z = self.encoder(x)
        z_self = torch.mm(self.C * self.diag_mask, z)
        recon = self.decoder(z)
        return recon, z, z_self


def total_loss_fn(recon, x, z, z_self, C):
    loss_recon = nn.MSELoss()(recon, x)
    loss_self = nn.MSELoss()(z_self, z)
    loss_sparse = C.abs().sum() / C.size(0)
    total = cfg.RECONSTRUCTION_WEIGHT * loss_recon + cfg.SELF_EXPRESSION_WEIGHT * loss_self + cfg.SPARSE_REG_WEIGHT * loss_sparse
    return total, {'total': total.item(), 'recon': loss_recon.item(),
                   'self_expression': loss_self.item(), 'sparse': loss_sparse.item()}


def estimate_dbscan_eps(X, min_samples=cfg.DBSCAN_MIN_SAMPLES, plot=False):
    from sklearn.neighbors import NearestNeighbors
    X = np.where(np.isfinite(X), X, np.nan)
    valid = ~np.isnan(X).any(axis=1)
    X_valid = X[valid]
    if len(X_valid) < min_samples: return 1.0
    neigh = NearestNeighbors(n_neighbors=min_samples)
    neigh.fit(X_valid)
    distances, _ = neigh.kneighbors(X_valid)
    kth_dists = np.sort(distances[:, -1])
    if plot:
        plt.figure(figsize=(6, 4))
        plt.plot(kth_dists, color='#ff7f0e')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(cfg.SAVE_DIR, "k_distance_curve.png"), dpi=300)
        plt.close()
    kth_dists = kth_dists[np.isfinite(kth_dists)]
    if len(kth_dists) == 0:
        eps = 1.0
    elif cfg.DBSCAN_EPS_MODE == "mean":
        eps = np.mean(kth_dists) * cfg.DBSCAN_EPS_FACTOR
    elif cfg.DBSCAN_EPS_MODE == "quantile":
        eps = np.percentile(kth_dists, cfg.DBSCAN_QUANTILE)
    elif cfg.DBSCAN_EPS_MODE == "kneedle":
        try:
            from kneed import KneeLocator
            kneedle = KneeLocator(range(len(kth_dists)), kth_dists, S=1.0, curve="convex", direction="increasing")
            eps = kth_dists[kneedle.knee] if kneedle.knee is not None else np.percentile(kth_dists, 50)
        except ImportError:
            eps = np.percentile(kth_dists, 50)
    else:
        raise ValueError(f"不支持的eps模式: {cfg.DBSCAN_EPS_MODE}")
    logger.info(f"DBSCAN eps估计: {eps:.4f}")
    return eps


def train_dsc_model(X):
    n = X.shape[0]
    X_tensor = torch.tensor(X, dtype=torch.float32).to(cfg.DEVICE)
    model = DeepSubspaceClusteringNet(n).to(cfg.DEVICE)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    optimizer = optim.Adam(model.parameters(), lr=cfg.LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=cfg.LR_DECAY_STEP, gamma=cfg.LR_DECAY_RATE)

    loss_history = []
    best_loss = float('inf')
    patience = 0
    for epoch in range(1, cfg.EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        if isinstance(model, nn.DataParallel):
            recon, z, z_self = model(X_tensor)
            C = model.module.C
        else:
            recon, z, z_self = model(X_tensor)
            C = model.C
        loss, loss_dict = total_loss_fn(recon, X_tensor, z, z_self, C)
        loss.backward()
        optimizer.step()
        scheduler.step()
        loss_history.append(loss_dict)

        if loss_dict['total'] < best_loss:
            best_loss = loss_dict['total']
            patience = 0
            torch.save(model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(),
                       os.path.join(cfg.SAVE_DIR, "best_dsc_model.pth"))
        else:
            patience += 1
            if patience >= cfg.EARLY_STOP_PATIENCE:
                logger.info(f"早停，最佳损失{best_loss:.6f}")
                break

        if epoch % 10 == 0:
            logger.info(
                f"Epoch {epoch:3d}/{cfg.EPOCHS} | total {loss_dict['total']:.6f} | recon {loss_dict['recon']:.6f} | self {loss_dict['self_expression']:.6f} | sparse {loss_dict['sparse']:.6f}")

    state = torch.load(os.path.join(cfg.SAVE_DIR, "best_dsc_model.pth"))
    if isinstance(model, nn.DataParallel):
        model.module.load_state_dict(state)
    else:
        model.load_state_dict(state)

    model.eval()
    with torch.no_grad():
        if isinstance(model, nn.DataParallel):
            C_final = model.module.C.detach().cpu().numpy()
            _, z_final, _ = model(X_tensor)
            z_final = z_final.cpu().numpy()
        else:
            C_final = model.C.detach().cpu().numpy()
            _, z_final, _ = model(X_tensor)
            z_final = z_final.cpu().numpy()

    A = (np.abs(C_final) + np.abs(C_final).T) / 2
    if cfg.N_CLUSTERS:
        n_clusters = cfg.N_CLUSTERS
    else:
        eps = estimate_dbscan_eps(z_final)
        tmp_labels = DBSCAN(eps=eps, min_samples=cfg.DBSCAN_MIN_SAMPLES).fit_predict(z_final)
        n_clusters = len(set(tmp_labels)) - (1 if -1 in tmp_labels else 0)
        n_clusters = max(2, n_clusters)

    sc = SpectralClustering(n_clusters=n_clusters, affinity='precomputed', assign_labels='kmeans', random_state=42)
    labels = sc.fit_predict(A)

    visualize_loss_curve({
        'Total Loss': [l['total'] for l in loss_history],
        'Reconstruction Loss': [l['recon'] for l in loss_history],
        'Self-Expression Loss': [l['self_expression'] for l in loss_history],
        'Sparse Loss': [l['sparse'] for l in loss_history]
    })
    visualize_latent_tsne(z_final, labels, epoch=cfg.EPOCHS)

    return model, labels, loss_history


def get_latent_features_batched(model, X, batch_size=cfg.BATCH_SIZE_INFERENCE):
    model.eval()
    z_list = []
    encoder = model.module.encoder if hasattr(model, 'module') else model.encoder
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = X[i:i + batch_size]
            X_tensor = torch.tensor(batch, dtype=torch.float32).to(cfg.DEVICE)
            z = encoder(X_tensor).cpu().numpy()
            z_list.append(z)
    return np.concatenate(z_list, axis=0)


def adjusted_distance_matrix(z_all: np.ndarray, frame_ids: np.ndarray,
                             penalty: float = 10.0) -> np.ndarray:

    dist = pairwise_distances(z_all, metric='euclidean')

    same_frame_mask = (frame_ids[:, None] == frame_ids[None, :])
    dist[same_frame_mask] = np.inf

    MAX_DIST = np.nanmax(dist[dist < np.inf]) * 10
    if np.isnan(MAX_DIST):
        MAX_DIST = 1e10
    for i in range(dist.shape[0]):
        finite_dists = dist[i][np.isfinite(dist[i])]
        if len(finite_dists) == 0:
            continue
        k = min(20, len(finite_dists))  # 使用配置中的 TOP_K_NEIGHBORS 或固定值
        threshold = np.partition(finite_dists, k - 1)[k - 1] if k > 0 else 0
        mask = dist[i] > threshold
        dist[i, mask] = MAX_DIST

    return dist


def run_warmup(warmup_df: pd.DataFrame) -> Tuple[DeepSubspaceClusteringNet, pd.DataFrame]:
    logger.info("开始离线预热（样本级C网络 + DBSCAN聚类）...")
    start_time = time.time()

    X_warmup = warmup_df[cfg.INPUT_COLS].values.astype(np.float32)
    frame_ids_warmup = warmup_df[cfg.FRAME_COL].values

    model, _, _ = train_dsc_model(X_warmup)

    Z_warmup = get_latent_features_batched(model, X_warmup)
    dist_matrix = adjusted_distance_matrix(Z_warmup, frame_ids_warmup)

    eps = estimate_dbscan_eps(dist_matrix)

    dbscan = DBSCAN(eps=eps, min_samples=cfg.DBSCAN_MIN_SAMPLES, metric='precomputed')
    labels = dbscan.fit_predict(dist_matrix)

    label_map = {}
    new_id = 0
    for old_label in sorted(set(labels) - {-1}):
        label_map[old_label] = new_id
        new_id += 1
    warmup_df[cfg.PRED_ID_COL] = [label_map.get(l, -1) for l in labels]

    logger.info(f"离线预热完成，初始化轨迹数：{new_id}，耗时：{time.time() - start_time:.2f}s")
    return model, warmup_df

class RealTimeTracker:
    def __init__(self, model):
        self.model = model
        self.encoder = model.module.encoder if hasattr(model, 'module') else model.encoder
        self.tracks: Dict[int, Dict] = {}
        self.micro_clusters: Dict[int, Tuple[int, np.ndarray, np.ndarray, int]] = {}
        self.next_track_id = 0

    def _get_latent(self, X):
        self.encoder.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32).to(cfg.DEVICE)
            return self.encoder(X_tensor).cpu().numpy()

    def update(self, frame_df, frame_idx):
        start = time.time()
        features = frame_df[cfg.INPUT_COLS].values.astype(np.float32)
        assigned_ids = [-1] * len(frame_df)

        # 清理过期轨迹
        expired = [tid for tid, t in self.tracks.items() if frame_idx - t['last_seen'] > cfg.MAX_AGE]
        for tid in expired:
            del self.tracks[tid]
            self.micro_clusters.pop(tid, None)

        if len(features) == 0:
            frame_df[cfg.PRED_ID_COL] = assigned_ids
            return frame_df

        Z_new = self._get_latent(features)

        if not self.tracks:
            for i, z in enumerate(Z_new):
                tid = self.next_track_id
                self.next_track_id += 1
                kf = KalmanFilterTracker()
                kf.update(z)
                self.tracks[tid] = {
                    'z': z, 'kf': kf, 'last_seen': frame_idx,
                    'Fj': {frame_idx}, 'is_temp': True, 'survival_frames': 1
                }
                self.micro_clusters[tid] = (1, z, z ** 2, frame_idx)
                assigned_ids[i] = tid
            frame_df[cfg.PRED_ID_COL] = assigned_ids
            return frame_df

        track_ids = list(self.tracks.keys())
        Z_pred = []
        cluster_centers = []
        for tid in track_ids:
            z_pred = self.tracks[tid]['kf'].predict()
            Z_pred.append(z_pred)
            Nj, LSj, _, _ = self.micro_clusters[tid]
            cluster_centers.append(LSj / Nj)
        Z_pred = np.array(Z_pred)
        cluster_centers = np.array(cluster_centers)

        cost_raw = np.linalg.norm(cluster_centers[:, None, :] - Z_new[None, :, :], axis=-1)

        INF_REPLACE = 1e9
        invalid_mask = np.zeros_like(cost_raw, dtype=bool)
        for i, tid in enumerate(track_ids):
            if frame_idx in self.tracks[tid]['Fj']:
                invalid_mask[i, :] = True
        invalid_mask |= (cost_raw > cfg.GATE_THRESH)

        cost_finite = cost_raw.copy()
        cost_finite[invalid_mask] = INF_REPLACE

        row_ind, col_ind = linear_sum_assignment(cost_finite)

        assigned_tracks = set()
        assigned_points = set()
        for r, c in zip(row_ind, col_ind):
            if invalid_mask[r, c] or cost_raw[r, c] > cfg.DISTANCE_THRESH:
                continue
            kf_dist = np.linalg.norm(Z_pred[r] - Z_new[c])
            if kf_dist > cfg.GATE_THRESH:
                continue

            tid = track_ids[r]
            z_new = Z_new[c]
            self.tracks[tid]['z'] = z_new
            self.tracks[tid]['kf'].update(z_new)
            self.tracks[tid]['last_seen'] = frame_idx
            self.tracks[tid]['Fj'].add(frame_idx)

            if self.tracks[tid]['is_temp']:
                self.tracks[tid]['survival_frames'] += 1
                if self.tracks[tid]['survival_frames'] >= cfg.MIN_SURVIVAL_FRAMES:
                    self.tracks[tid]['is_temp'] = False
                    del self.tracks[tid]['survival_frames']

            Nj, LSj, SSj, _ = self.micro_clusters[tid]
            new_Nj = Nj + 1
            new_LSj = LSj + z_new
            new_SSj = SSj + z_new ** 2
            self.micro_clusters[tid] = (new_Nj, new_LSj, new_SSj, frame_idx)
            assigned_ids[c] = tid
            assigned_tracks.add(tid)
            assigned_points.add(c)

        for i in range(len(Z_new)):
            if i not in assigned_points:
                z = Z_new[i]
                tid = self.next_track_id
                self.next_track_id += 1
                kf = KalmanFilterTracker()
                kf.update(z)
                self.tracks[tid] = {
                    'z': z, 'kf': kf, 'last_seen': frame_idx,
                    'Fj': {frame_idx}, 'is_temp': True, 'survival_frames': 1
                }
                self.micro_clusters[tid] = (1, z, z ** 2, frame_idx)
                assigned_ids[i] = tid

        invalid_temps = [tid for tid, t in self.tracks.items() if t['is_temp'] and t['last_seen'] != frame_idx]
        for tid in invalid_temps:
            del self.tracks[tid]
            del self.micro_clusters[tid]
            assigned_ids = [-1 if x == tid else x for x in assigned_ids]

        frame_df[cfg.PRED_ID_COL] = assigned_ids
        logger.debug(f"帧{frame_idx}完成，耗时{time.time() - start:.4f}s")
        return frame_df


def run_online_optimized(df, model, warmup_df):
    logger.info("开始在线跟踪阶段...")
    online_df = df[df[cfg.FRAME_COL] >= cfg.WARMUP_FRAMES].copy()
    if online_df.empty:
        return [], 0.0, 0.0

    X_online = online_df[cfg.INPUT_COLS].values.astype(np.float32)
    Z_online = get_latent_features_batched(model, X_online)
    online_df['latent_features'] = list(Z_online)

    tracker = RealTimeTracker(model)

    # 加载预热轨迹
    for tid in warmup_df[cfg.PRED_ID_COL].unique():
        if tid == -1: continue
        track_data = warmup_df[warmup_df[cfg.PRED_ID_COL] == tid]
        x_list = track_data[cfg.INPUT_COLS].values.astype(np.float32)
        z_list = get_latent_features_batched(model, x_list)
        frame_list = track_data[cfg.FRAME_COL].values
        Nj = len(z_list)
        LSj = np.sum(z_list, axis=0)
        SSj = np.sum(z_list ** 2, axis=0)
        Tj = frame_list.max()
        kf = KalmanFilterTracker()
        kf.update(z_list[-1])
        tracker.tracks[tid] = {
            'z': z_list[-1], 'kf': kf, 'last_seen': Tj,
            'Fj': set(frame_list), 'is_temp': False, 'survival_frames': 0
        }
        tracker.micro_clusters[tid] = (Nj, LSj, SSj, Tj)
        tracker.next_track_id = max(tracker.next_track_id, tid + 1)

    tracked_frames = []
    total = len(online_df[cfg.FRAME_COL].unique())
    t0 = time.perf_counter()
    for idx, frame_idx in enumerate(sorted(online_df[cfg.FRAME_COL].unique())):
        frame_df = online_df[online_df[cfg.FRAME_COL] == frame_idx].copy()
        Z_frame = np.array(frame_df['latent_features'].tolist())
        assigned_ids = [-1] * len(frame_df)
        start = time.time()

        expired = [tid for tid, t in tracker.tracks.items() if frame_idx - t['last_seen'] > cfg.MAX_AGE]
        for tid in expired:
            del tracker.tracks[tid]
            tracker.micro_clusters.pop(tid, None)

        if len(Z_frame) == 0:
            frame_df[cfg.PRED_ID_COL] = assigned_ids
        elif not tracker.tracks:
            for i, z in enumerate(Z_frame):
                tid = tracker.next_track_id
                tracker.next_track_id += 1
                kf = KalmanFilterTracker()
                kf.update(z)
                tracker.tracks[tid] = {
                    'z': z, 'kf': kf, 'last_seen': frame_idx,
                    'Fj': {frame_idx}, 'is_temp': True, 'survival_frames': 1
                }
                tracker.micro_clusters[tid] = (1, z, z ** 2, frame_idx)
                assigned_ids[i] = tid
        else:
            track_ids = list(tracker.tracks.keys())
            Z_pred = []
            centers = []
            for tid in track_ids:
                Z_pred.append(tracker.tracks[tid]['kf'].predict())
                Nj, LSj, _, _ = tracker.micro_clusters[tid]
                centers.append(LSj / Nj)
            Z_pred = np.array(Z_pred)
            centers = np.array(centers)

            cost_raw = np.linalg.norm(centers[:, None, :] - Z_frame[None, :, :], axis=-1)
            INF_REPLACE = 1e9
            invalid_mask = np.zeros_like(cost_raw, dtype=bool)
            for i, tid in enumerate(track_ids):
                if frame_idx in tracker.tracks[tid]['Fj']:
                    invalid_mask[i, :] = True
            invalid_mask |= (cost_raw > cfg.GATE_THRESH)

            cost_finite = cost_raw.copy()
            cost_finite[invalid_mask] = INF_REPLACE
            row_ind, col_ind = linear_sum_assignment(cost_finite)

            assigned_tracks = set()
            assigned_points = set()
            for r, c in zip(row_ind, col_ind):
                if invalid_mask[r, c] or cost_raw[r, c] > cfg.DISTANCE_THRESH:
                    continue
                kf_dist = np.linalg.norm(Z_pred[r] - Z_frame[c])
                if kf_dist > cfg.GATE_THRESH:
                    continue
                tid = track_ids[r]
                z_new = Z_frame[c]
                tracker.tracks[tid]['z'] = z_new
                tracker.tracks[tid]['kf'].update(z_new)
                tracker.tracks[tid]['last_seen'] = frame_idx
                tracker.tracks[tid]['Fj'].add(frame_idx)
                if tracker.tracks[tid]['is_temp']:
                    tracker.tracks[tid]['survival_frames'] += 1
                    if tracker.tracks[tid]['survival_frames'] >= cfg.MIN_SURVIVAL_FRAMES:
                        tracker.tracks[tid]['is_temp'] = False
                        del tracker.tracks[tid]['survival_frames']
                Nj, LSj, SSj, _ = tracker.micro_clusters[tid]
                new_Nj = Nj + 1
                new_LSj = LSj + z_new
                new_SSj = SSj + z_new ** 2
                tracker.micro_clusters[tid] = (new_Nj, new_LSj, new_SSj, frame_idx)
                assigned_ids[c] = tid
                assigned_tracks.add(tid)
                assigned_points.add(c)

            for i in range(len(Z_frame)):
                if i not in assigned_points:
                    z = Z_frame[i]
                    tid = tracker.next_track_id
                    tracker.next_track_id += 1
                    kf = KalmanFilterTracker()
                    kf.update(z)
                    tracker.tracks[tid] = {
                        'z': z, 'kf': kf, 'last_seen': frame_idx,
                        'Fj': {frame_idx}, 'is_temp': True, 'survival_frames': 1
                    }
                    tracker.micro_clusters[tid] = (1, z, z ** 2, frame_idx)
                    assigned_ids[i] = tid

            invalid_temps = [tid for tid, t in tracker.tracks.items() if t['is_temp'] and t['last_seen'] != frame_idx]
            for tid in invalid_temps:
                del tracker.tracks[tid]
                del tracker.micro_clusters[tid]
                assigned_ids = [-1 if x == tid else x for x in assigned_ids]

        frame_df[cfg.PRED_ID_COL] = assigned_ids
        tracked_frames.append(frame_df)
        if (idx + 1) % 50 == 0:
            logger.info(f"在线进度 {idx + 1}/{total}, 轨迹数 {len(tracker.tracks)}")

    elapsed = time.perf_counter() - t0
    fps = len(tracked_frames) / elapsed if elapsed > 0 else float('inf')
    logger.info(f"在线完成: {len(tracked_frames)}帧, FPS={fps:.2f}")
    return tracked_frames, fps, elapsed


# -------------------- 评估 --------------------
def evaluate_mot(df):
    acc = mm.MOTAccumulator(auto_id=True)
    for frame in sorted(df[cfg.FRAME_COL].unique()):
        frame_df = df[df[cfg.FRAME_COL] == frame]
        gt_ids = frame_df[cfg.GT_ID_COL].astype(int).values
        pred_ids = frame_df[cfg.PRED_ID_COL].astype(int).values
        valid = (gt_ids != -1) & (pred_ids != -1)
        if not valid.any(): continue
        gt_ids = gt_ids[valid]
        pred_ids = pred_ids[valid]
        gt_coords = frame_df[['latitude', 'longitude']].values[valid]
        pred_coords = frame_df[['latitude', 'longitude']].values[valid]
        dist = pairwise_distances(gt_coords, pred_coords)
        acc.update(gt_ids, pred_ids, dist)
    mh = mm.metrics.create()
    try:
        summary = mh.compute(acc, metrics=['idf1', 'idp', 'idr', 'mota', 'motp', 'num_switches',
                                           'num_false_positives', 'num_misses'], name='summary')
        logger.info(f"评估结果:\n{summary.round(4)}")
        return summary
    except Exception as e:
        logger.error(f"评估失败: {e}")
        return None


# -------------------- 主流程 --------------------
def main_realtime(csv_path):
    os.makedirs(cfg.SAVE_DIR, exist_ok=True)
    save_config()

    logger.info("=" * 50)
    logger.info(f"开始任务, 路径: {csv_path}")
    df = load_and_preprocess_data(csv_path)
    warmup_df = df[df[cfg.FRAME_COL] < cfg.WARMUP_FRAMES].copy()
    if len(warmup_df) < 2: raise RuntimeError("预热数据不足")

    # 离线预热
    model, warmup_df = run_warmup(warmup_df)

    # 在线跟踪
    tracked_frames, fps_online, time_online = run_online_optimized(df, model, warmup_df)
    print(f"\n===== 在线性能 =====")
    print(f"帧数: {len(tracked_frames)}, 耗时: {time_online:.2f}s, FPS: {fps_online:.2f}")

    all_df = pd.concat([warmup_df] + tracked_frames, ignore_index=True)
    all_df = all_df[all_df[cfg.PRED_ID_COL] != -1].copy()
    save_track_results(all_df)

    summary = evaluate_mot(all_df)
    if summary is not None: save_metrics(summary)

    visualize_tracks_lines(all_df, id_col=cfg.PRED_ID_COL)
    visualize_gt_vs_pred_points(all_df)
    visualize_tracks_lines(all_df, id_col=cfg.GT_ID_COL, title=f"Trajectories by {cfg.GT_ID_COL} (GT)")

    logger.info(f"任务完成，结果保存在 {cfg.SAVE_DIR}")
    return all_df, summary


if __name__ == "__main__":
    csv_path = "unified/pre/202307051558-1600_PR_TR_无人机01_2808.csv"  # 修改为实际路径
    if not os.path.exists(csv_path):
        logging.error(f"文件不存在: {csv_path}")
        exit(1)
    try:
        import kneed

        logger.info("已安装kneedle，将使用拐点法估计DBSCAN eps")
    except ImportError:
        logger.warning("未安装kneedle，将使用分位数模式估计DBSCAN eps")
    all_df, summary = main_realtime(csv_path)