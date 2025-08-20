import numpy as np
from sklearn.neighbors import NearestNeighbors

# 空间 KNN（k=6）用于构图；输出 PyG 的 edge_index 与 DGL 可用的 src/dst

def spatial_knn_edges(coords: np.ndarray, k: int = 6):
    nbrs = NearestNeighbors(n_neighbors=min(k+1, coords.shape[0])).fit(coords)
    d, idx = nbrs.kneighbors(coords)
    # 去掉自身（第一个）
    src = np.repeat(np.arange(coords.shape[0]), k)
    dst = idx[:, 1:].reshape(-1)
    edge_index = np.stack([src, dst], axis=0)
    return edge_index.astype(np.int64)