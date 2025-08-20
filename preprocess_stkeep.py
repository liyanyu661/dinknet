import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from typing import Optional, Tuple
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ==== Autoencoder for 50-D latent ====
class AE(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int = 50):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(),
            nn.Linear(512, 128), nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, 512), nn.ReLU(),
            nn.Linear(512, in_dim), nn.ReLU()
        )
    def forward(self, x):
        z = self.encoder(x)
        x_rec = self.decoder(z)
        return x_rec, z

@torch.no_grad()
def encode_batch(model: AE, X: torch.Tensor, batch_size: int = 4096, device: str = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)
    Z = []
    for i in range(0, X.shape[0], batch_size):
        xb = X[i:i+batch_size].to(device)
        _, zb = model(xb)
        Z.append(zb.cpu())
    return torch.cat(Z, dim=0).numpy()

def train_autoencoder(X: np.ndarray, latent_dim: int = 50, lr: float = 1e-3, epochs: int = 50,
                      batch_size: int = 512, weight_decay: float = 1e-5, seed: int = 0,
                      early_stop_patience: int = 8) -> np.ndarray:
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AE(X.shape[1], latent_dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    ds = TensorDataset(torch.from_numpy(X.astype(np.float32)))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    best_loss = float('inf')
    patience = 0
    for ep in range(epochs):
        model.train()
        running = 0.0
        for (xb,) in dl:
            xb = xb.to(device)
            opt.zero_grad()
            xr, _ = model(xb)
            loss = loss_fn(xr, xb)
            loss.backward()
            opt.step()
            running += loss.item() * xb.size(0)
        epoch_loss = running / len(ds)
        if epoch_loss < best_loss - 1e-5:
            best_loss = epoch_loss
            patience = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if patience >= early_stop_patience:
            break
    model.load_state_dict(best_state)

    X_tensor = torch.from_numpy(X.astype(np.float32))
    Z = encode_batch(model, X_tensor, batch_size=4096, device=device)
    return Z

# ==== stKeep-like preprocessing ====

def stkeep_preprocess(adata, n_top_genes: int = 3000, latent_dim: int = 50,
                      do_knn_smooth: bool = False, smooth_k: int = 3, random_state: int = 0):
    """
    stKeep-style preprocessing with auto-detect for already-log-transformed data.
    - selects top n_top_genes by Seurat v3 (requires scikit-misc)
    - produces 50-D autoencoder latent in adata.obsm['X_stkeep50']
    """

    # ---- detect whether adata.X already log-transformed ----
    import numpy as _np
    X = adata.X
    # get some representative values in a robust way (works for sparse or dense)
    try:
        if hasattr(X, "data"):  # sparse
            sample_vals = _np.asarray(X.data)
        else:
            sample_vals = _np.asarray(X).ravel()
    except Exception:
        sample_vals = _np.asarray(X.todense()).ravel() if hasattr(X, "todense") else _np.asarray(X).ravel()

    # use 99th percentile heuristic: if 99% quantile is small (e.g. < 50), likely already log1p
    q99 = _np.nanpercentile(sample_vals, 99)
    if q99 < 50:
        print("[stkeep_preprocess] Warning: adata.X seems already log-transformed (99pct={:.3f}). Skipping normalize_total + log1p.".format(q99))
        # Do not re-normalize / re-log transform
    else:
        # standard pipeline
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    # ---- HVG selection (Seurat v3/vst) ----
    # Note: sc.pp.highly_variable_genes(..., flavor='seurat_v3') requires scikit-misc (skmisc)
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=n_top_genes)
    adata = adata[:, adata.var["highly_variable"]].copy()

    # Optional KNN smoothing (for visualization/SVGs)
    if do_knn_smooth:
        from sklearn.neighbors import NearestNeighbors
        X_sub = adata.X.A if hasattr(adata.X, 'A') else adata.X
        nbrs = NearestNeighbors(n_neighbors=min(smooth_k, X_sub.shape[0]-1)).fit(X_sub)
        _, idx = nbrs.kneighbors(X_sub)
        X_s = _np.stack([X_sub[i_idx].mean(axis=0) for i_idx in idx], axis=0)
        adata.layers['knn_smooth'] = X_s

    # 50-D autoencoder latent
    X_in = adata.X.A if hasattr(adata.X, 'A') else adata.X
    Z = train_autoencoder(X_in, latent_dim=latent_dim, seed=random_state)
    adata.obsm['X_stkeep50'] = Z
    return adata
# ==== Metrics ====

def clustering_metrics(emb: np.ndarray, labels: np.ndarray, extra_labels: Optional[np.ndarray] = None):
    out = {}
    if len(np.unique(labels)) > 1:
        out['silhouette'] = float(silhouette_score(emb, labels, metric='euclidean'))
        out['calinski_harabasz'] = float(calinski_harabasz_score(emb, labels))
        out['davies_bouldin'] = float(davies_bouldin_score(emb, labels))
    if extra_labels is not None:
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
        out['ARI'] = float(adjusted_rand_score(extra_labels, labels))
        out['NMI'] = float(normalized_mutual_info_score(extra_labels, labels))
    return out