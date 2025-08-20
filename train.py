#!/usr/bin/env python3
import os
import json
import warnings
import gc
import argparse
from tqdm import tqdm

warnings.filterwarnings("ignore")

# project imports
from utils import *
from model import DinkNet, DinkNet_dgl

# scientific imports
import scanpy as sc
import pandas as pd
import numpy as np
import torch
import dgl

# our preprocessing & graph utils (place these files in project)
from preprocess_stkeep import stkeep_preprocess, train_autoencoder
from graph_utils import spatial_knn_edges

# other
import matplotlib.pyplot as plt

def _find_h5ad(dataset_dir):
    """Return first .h5ad in dataset_dir or None."""
    for f in os.listdir(dataset_dir):
        if f.endswith('.h5ad'):
            return os.path.join(dataset_dir, f)
    return None

def _read_parquet_spatial(spatial_dir):
    """Read tissue_positions.parquet and return coords (aligned order unknown) and optionally barcodes."""
    p = os.path.join(spatial_dir, 'tissue_positions.parquet')
    if not os.path.exists(p):
        return None, None
    try:
        df = pd.read_parquet(p)
    except Exception:
        # try pyarrow missing -> raise guidance
        raise RuntimeError("Failed to read parquet. Install 'pyarrow' (`pip install pyarrow`).")
    # common pxl columns
    if 'pxl_col_in_fullres' in df.columns and 'pxl_row_in_fullres' in df.columns:
        coords = df[['pxl_col_in_fullres', 'pxl_row_in_fullres']].values
    else:
        # try generic numeric pair
        numeric_cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
        if len(numeric_cols) >= 2:
            coords = df[numeric_cols[-2:]].values
        else:
            return None, None
    barcodes = None
    if 'barcode' in df.columns:
        barcodes = df['barcode'].astype(str).tolist()
    return coords, barcodes

def _read_scalefactors(spatial_dir):
    """Try to read scalefactors json and return hires scale or None."""
    for name in ['scalefactors_json.json', 'scalefactors.json']:
        p = os.path.join(spatial_dir, name)
        if os.path.exists(p):
            try:
                with open(p, 'r') as f:
                    j = json.load(f)
                # common key
                if isinstance(j, dict):
                    return j.get('tissue_hires_scalef') or j.get('spot_scalef') or None
            except Exception:
                return None
    return None

def prepare_st_data(dataset_dir, annoFile=None, n_top_genes=3000, latent_dim=50, spatial_k=6, random_state=0):
    """
    Robust loader for Visium / Visium-HD:
    - Prefer .h5ad if exists (fast)
    - Else try scanpy.read_visium()
    - Else fallback to reading filtered_feature_bc_matrix.h5 and spatial parquet/csv
    Returns:
      features (torch.FloatTensor shape (1, N, d)),
      g (dgl.DGLGraph),
      spatial_coords (np.ndarray Nx2),
      labels (torch.LongTensor or None),
      n (int), k (int estimated), d (int)
    """
    print("[prepare_st_data] dataset_dir:", dataset_dir)
    # 1) prefer h5ad (you have colon_8um_preprocessed.h5ad)
    h5ad_path = _find_h5ad(dataset_dir)
    if h5ad_path:
        print(f"[prepare_st_data] found h5ad {h5ad_path}, loading (fast path).")
        adata = sc.read_h5ad(h5ad_path)
        # ensure spatial exists: if not, try tissue_positions.parquet
        if 'spatial' not in adata.obsm or adata.obsm['spatial'] is None:
            spatial_dir = os.path.join(dataset_dir, 'spatial')
            if os.path.isdir(spatial_dir):
                coords, barcodes = _read_parquet_spatial(spatial_dir)
                if coords is not None:
                    # align by barcode if possible
                    if barcodes is not None:
                        bc2idx = {b: i for i, b in enumerate(barcodes)}
                        aligned = []
                        for bc in adata.obs_names.astype(str):
                            if bc in bc2idx:
                                aligned.append(coords[bc2idx[bc]])
                            elif (bc + '-1') in bc2idx:
                                aligned.append(coords[bc2idx[bc + '-1']])
                            else:
                                aligned.append([np.nan, np.nan])
                        adata.obsm['spatial'] = np.array(aligned)
                    else:
                        # fallback: set as coords but may not align
                        adata.obsm['spatial'] = coords
        # if not preprocessed with 'X_stkeep50', run stkeep_preprocess (light)
        if 'X_stkeep50' not in adata.obsm:
            print("[prepare_st_data] running stkeep_preprocess on loaded h5ad (will be faster than raw h5 path).")
            adata = stkeep_preprocess(adata, n_top_genes=n_top_genes, latent_dim=latent_dim,
                                      do_knn_smooth=False, random_state=random_state)
        # assemble outputs
        feat_np = np.asarray(adata.obsm['X_stkeep50'])
        N, d = feat_np.shape
        features = torch.FloatTensor(feat_np).unsqueeze(0)  # (1, N, d)
        spatial_coords = np.asarray(adata.obsm['spatial']) if 'spatial' in adata.obsm else None
        labels = None
        k = None
        if annoFile is not None:
            annot_path = os.path.join(dataset_dir, annoFile)
            if os.path.exists(annot_path):
                annota_clu = pd.read_csv(annot_path, header=0, index_col=0)
                if set(adata.obs_names).issuperset(set(annota_clu.index)):
                    adata.obs['Annotation'] = annota_clu.loc[adata.obs_names].values[:, 0].tolist()
                    labels = adata.obs['Annotation'].astype('category').cat.codes.values
                    k = int(labels.max()) + 1
                    labels = torch.LongTensor(labels)
        # estimate k if needed
        if k is None:
            try:
                tmp = sc.AnnData(feat_np)
                sc.pp.neighbors(tmp, n_neighbors=10)
                sc.tl.leiden(tmp, resolution=1.0)
                k = len(np.unique(tmp.obs['leiden'].values))
            except Exception:
                k = 8
        # build DGL graph
        if spatial_coords is None:
            raise RuntimeError("Spatial coordinates missing in h5ad path.")
        edge_index = spatial_knn_edges(spatial_coords, k=spatial_k)
        src, dst = edge_index
        g = dgl.graph((src, dst), num_nodes=N)
        g.ndata['feat'] = features.squeeze(0)
        g = dgl.to_bidirected(g)
        g = g.remove_self_loop().add_self_loop()
        g.create_formats_()
        return features, g, spatial_coords, labels, N, k, d

    # 2) try scanpy.read_visium(dataset_dir)
    try:
        print("[prepare_st_data] trying scanpy.read_visium() ...")
        adata = sc.read_visium(dataset_dir)
        print("[prepare_st_data] read_visium succeeded.")
        # adata.obs may contain pxl cols or adata.obsm['spatial'] already
        if {'pxl_row_in_fullres', 'pxl_col_in_fullres'}.issubset(adata.obs.columns):
            adata.obsm['spatial'] = adata.obs[['pxl_col_in_fullres', 'pxl_row_in_fullres']].values
        # continue to stkeep preprocess and build
        adata = stkeep_preprocess(adata, n_top_genes=n_top_genes, latent_dim=latent_dim,
                                  do_knn_smooth=False, random_state=random_state)
        feat_np = np.asarray(adata.obsm['X_stkeep50'])
        N, d = feat_np.shape
        features = torch.FloatTensor(feat_np).unsqueeze(0)
        spatial_coords = np.asarray(adata.obsm['spatial'])
        labels = None
        k = None
        if annoFile is not None:
            annot_path = os.path.join(dataset_dir, annoFile)
            if os.path.exists(annot_path):
                annota_clu = pd.read_csv(annot_path, header=0, index_col=0)
                if set(adata.obs_names).issuperset(set(annota_clu.index)):
                    adata.obs['Annotation'] = annota_clu.loc[adata.obs_names].values[:, 0].tolist()
                    labels = adata.obs['Annotation'].astype('category').cat.codes.values
                    k = int(labels.max()) + 1
                    labels = torch.LongTensor(labels)
        if k is None:
            try:
                tmp = sc.AnnData(feat_np)
                sc.pp.neighbors(tmp, n_neighbors=10)
                sc.tl.leiden(tmp, resolution=1.0)
                k = len(np.unique(tmp.obs['leiden'].values))
            except Exception:
                k = 8
        edge_index = spatial_knn_edges(spatial_coords, k=spatial_k)
        src, dst = edge_index
        g = dgl.graph((src, dst), num_nodes=N)
        g.ndata['feat'] = features.squeeze(0)
        g = dgl.to_bidirected(g)
        g = g.remove_self_loop().add_self_loop()
        g.create_formats_()
        return features, g, spatial_coords, labels, N, k, d
    except Exception as e:
        print("[prepare_st_data] read_visium failed:", e)

    # 3) fallback: read counts from .h5 (safe path to avoid OOM)
    # locate h5 file
    h5_candidates = ['filtered_feature_bc_matrix.h5', 'raw_feature_bc_matrix.h5']
    h5_path = None
    for cand in h5_candidates:
        p = os.path.join(dataset_dir, cand)
        if os.path.exists(p):
            h5_path = p
            break
    if h5_path is None:
        # search dataset_dir for .h5
        for f in os.listdir(dataset_dir):
            if f.endswith('.h5'):
                h5_path = os.path.join(dataset_dir, f)
                break
    if h5_path is None:
        raise RuntimeError(f"No counts h5 found under {dataset_dir}. Please provide Space Ranger output or h5ad.")

    print(f"[prepare_st_data] reading counts from {h5_path} using read_10x_h5 (safe HVG-first path).")
    # read_10x_h5 returns sparse X (good)
    adata = sc.read_10x_h5(h5_path)
    adata.var_names_make_unique()

    # do light filters on sparse matrix (cheap)
    sc.pp.filter_cells(adata, min_genes=100)
    sc.pp.filter_genes(adata, min_cells=3)

    # compute HVGs on sparse data (no densify)
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, flavor='seurat_v3')
    print(f"[prepare_st_data] kept {adata.var['highly_variable'].sum()} HVGs (<= {n_top_genes}).")

    # subset to HVGs (produces small matrix) then densify only this small matrix
    adata = adata[:, adata.var['highly_variable']].copy()
    # densify safely
    X_small = adata.X.toarray() if hasattr(adata.X, 'toarray') else np.asarray(adata.X)
    # free up original heavy objects
    gc.collect()

    # run AE on small dense matrix to get 50D latent
    print("[prepare_st_data] running autoencoder on HVG-subset (this can take time).")
    Z = train_autoencoder(X_small, latent_dim=latent_dim, seed=random_state)
    adata.obsm['X_stkeep50'] = Z

    # Read spatial coords from parquet or csv if available
    spatial_dir = os.path.join(dataset_dir, 'spatial')
    spatial_coords = None
    if os.path.isdir(spatial_dir):
        # prefer parquet
        try:
            coords, barcodes = _read_parquet_spatial(spatial_dir)
            if coords is not None:
                # align coords to adata.obs_names if barcodes exist
                if barcodes is not None:
                    bc2idx = {b: i for i, b in enumerate(barcodes)}
                    aligned = []
                    for bc in adata.obs_names.astype(str):
                        if bc in bc2idx:
                            aligned.append(coords[bc2idx[bc]])
                        elif (bc + '-1') in bc2idx:
                            aligned.append(coords[bc2idx[bc + '-1']])
                        else:
                            aligned.append([np.nan, np.nan])
                    spatial_coords = np.array(aligned)
                else:
                    spatial_coords = coords
        except Exception as e:
            print("[prepare_st_data] parsing parquet failed:", e)
        # if still None, try searching csv files
        if spatial_coords is None:
            # fuzzy find any csv in spatial folder
            for root, _, files in os.walk(spatial_dir):
                for f in files:
                    if f.endswith('.csv') or f.endswith('.csv.gz'):
                        try:
                            csvp = os.path.join(root, f)
                            df = pd.read_csv(csvp, compression='infer', header=0)
                            # try to detect pxl cols
                            if 'pxl_col_in_fullres' in df.columns and 'pxl_row_in_fullres' in df.columns:
                                coords = df[['pxl_col_in_fullres', 'pxl_row_in_fullres']].values
                                if 'barcode' in df.columns:
                                    bc2idx = {b: i for i, b in enumerate(df['barcode'].astype(str).tolist())}
                                    aligned = []
                                    for bc in adata.obs_names.astype(str):
                                        if bc in bc2idx:
                                            aligned.append(coords[bc2idx[bc]])
                                        elif (bc + '-1') in bc2idx:
                                            aligned.append(coords[bc2idx[bc + '-1']])
                                        else:
                                            aligned.append([np.nan, np.nan])
                                    spatial_coords = np.array(aligned)
                                else:
                                    spatial_coords = coords
                                break
                        except Exception:
                            continue

    # try apply scale factor if present
    if spatial_coords is not None:
        sf = _read_scalefactors(spatial_dir)
        if sf is not None:
            try:
                spatial_coords = spatial_coords * float(sf)
                print("[prepare_st_data] applied hires scale factor from scalefactors json.")
            except Exception:
                pass

    # assemble outputs
    feat_np = np.asarray(adata.obsm['X_stkeep50'])
    N, d = feat_np.shape
    features = torch.FloatTensor(feat_np).unsqueeze(0)
    labels = None
    k = None
    if annoFile is not None:
        annot_path = os.path.join(dataset_dir, annoFile)
        if os.path.exists(annot_path):
            annota_clu = pd.read_csv(annot_path, header=0, index_col=0)
            if set(adata.obs_names).issuperset(set(annota_clu.index)):
                adata.obs['Annotation'] = annota_clu.loc[adata.obs_names].values[:, 0].tolist()
                labels = adata.obs['Annotation'].astype('category').cat.codes.values
                k = int(labels.max()) + 1
                labels = torch.LongTensor(labels)
    if k is None:
        try:
            tmp = sc.AnnData(feat_np)
            sc.pp.neighbors(tmp, n_neighbors=10)
            sc.tl.leiden(tmp, resolution=1.0)
            k = len(np.unique(tmp.obs['leiden'].values))
        except Exception:
            k = 8

    if spatial_coords is None:
        raise RuntimeError("Could not find spatial coordinates in any known file under dataset_dir/spatial")

    edge_index = spatial_knn_edges(spatial_coords, k=spatial_k)
    src, dst = edge_index
    g = dgl.graph((src, dst), num_nodes=N)
    g.ndata['feat'] = features.squeeze(0)
    g = dgl.to_bidirected(g)
    g = g.remove_self_loop().add_self_loop()
    g.create_formats_()

    # cleanup
    del adata, X_small, feat_np
    gc.collect()

    return features, g, spatial_coords, labels, N, k, d


def train(args=None):
    setup_seed(args.seed)

    # ---- data loading ----
    if args.dataset in ["mousebrain"]:
        features, g, spatial_coords, labels, n, k_auto, d = prepare_st_data(
            dataset_dir=args.dataset_dir,
            annoFile=getattr(args, 'annoFile', None),
            n_top_genes=3000,
            latent_dim=50,
            spatial_k=getattr(args, 'spatial_k', 6),
            random_state=args.seed
        )

        n_cluster = args.n_cluster if getattr(args, 'n_cluster', None) is not None else k_auto
        print(f"[train] using n_cluster = {n_cluster}")

        model = DinkNet_dgl(g_global=g, n_in=d, n_h=args.hid_units, n_cluster=n_cluster,
                           tradeoff=args.tradeoff, encoder_layers=args.encoder_layer,
                           activation=args.activate, projector_layers=args.projector_layer,
                           dropout_rate=args.dropout_rate)

        sampler = dgl.dataloading.MultiLayerFullNeighborSampler(args.encoder_layer)
        train_loader = dgl.dataloading.DataLoader(
            g, torch.tensor(range(n)), sampler,
            batch_size=args.batch_size if args.batch_size > 0 else n, shuffle=True, drop_last=False, num_workers=0)
        test_loader = dgl.dataloading.DataLoader(
            g, torch.tensor(range(n)), sampler,
            batch_size=args.batch_size if args.batch_size > 0 else n, shuffle=False, drop_last=False, num_workers=0)

        x = features  # (1, N, d)
        y = labels.numpy() if labels is not None else None
        adj = g
    else:
        # keep other branches using utils
        if args.dataset in ['ogbn_arxiv']:
            x, adj, y, n, k, d, train_loader, test_loader = load_data_ogb(args)
            if isinstance(x, torch.Tensor) and x.dim() == 2:
                x = x.unsqueeze(0)
        else:
            x, adj, y, n, k, d = load_data(args)
            if isinstance(x, torch.Tensor) and x.dim() == 2:
                x = x.unsqueeze(0)
        model = DinkNet(n_in=d, n_h=args.hid_units, n_cluster=k, tradeoff=args.tradeoff, activation=args.activate)

    # ---- device handling ----
    device = torch.device(args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[train] using device = {device}")

    if args.batch_train and args.batch_test:
        model = model.to(device)
    else:
        model = model.to(device)
        try:
            g = g.to(device)
        except Exception:
            pass
        if isinstance(x, torch.Tensor):
            x = x.to(device)

    # try load pretrained weights
    model_path = "./models/DinkNet_{}.pt".format(args.dataset)
    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            print("[train] Loaded pre-trained model:", model_path)
        except Exception as e:
            print("[train] Warning: failed to load pre-trained weights:", e)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_acc = 0

    if args.wandb:
        if not os.path.exists("./wandb/"):
            os.makedirs("./wandb")
        wandb.init(config=args,
                   project="ICML23_DinkNet",
                   name="baseline_{}".format(args.dataset),
                   dir="./wandb/",
                   job_type="training",
                   reinit=True)

    # ---- training loop ----
    for epoch in tqdm(range(args.epochs)):
        model.train()
        if args.batch_train:
            for input_nodes, _, blocks in train_loader:
                optimizer.zero_grad()
                idx = blocks[0].srcdata['_ID']
                if isinstance(x, torch.Tensor) and x.dim() == 3:
                    x_batch = x[:, idx, :].to(device)
                else:
                    x_batch = torch.FloatTensor(x[idx]).unsqueeze(0).to(device)
                for i in range(len(blocks)):
                    blocks[i] = blocks[i].to(device)
                loss, sample_center_distance = model.cal_loss(x_batch, blocks, batch_train=True)
                loss.backward()
                optimizer.step()
        else:
            optimizer.zero_grad()
            try:
                loss, sample_center_distance = model.cal_loss(x, g, batch_train=False)
            except TypeError:
                loss, sample_center_distance = model.cal_loss(x, adj, batch_train=False)
            loss.backward()
            optimizer.step()

        if (epoch + 1) % args.eval_inter == 0:
            model.eval()
            if args.batch_test:
                y_hat = test_batch(args, test_loader, x, model)
            else:
                try:
                    y_hat = model.clustering(x, g, batch_train=False)
                except TypeError:
                    y_hat = model.clustering(x, adj, batch_train=False)

            if y is not None:
                acc, nmi, ari, f1 = evaluation(y, y_hat)
                if best_acc < acc:
                    best_acc = acc
                    torch.save(model.state_dict(), "./models/DinkNet_" + args.dataset + "_final.pt")
                tqdm.write("epoch {:03d} ｜ acc:{:.2f} ｜ nmi:{:.2f} ｜ ari:{:.2f} ｜ f1:{:.2f}".format(epoch, acc, nmi, ari, f1))
                if args.wandb:
                    wandb.log({"epoch": epoch, "loss": float(loss), "acc": acc, "nmi": nmi, "ari": ari, "f1": f1})
            else:
                tqdm.write("epoch {:03d} ｜ loss:{:.5f}".format(epoch, float(loss)))
                if args.wandb:
                    wandb.log({"epoch": epoch, "loss": float(loss)})

    # final model load
    final_model_path = "./models/DinkNet_" + args.dataset + "_final.pt"
    if os.path.exists(final_model_path):
        model.load_state_dict(torch.load(final_model_path, map_location=device))
        print("[train] Loaded final model:", final_model_path)

    model.eval()
    if args.batch_test:
        y_hat = test_batch(args, test_loader, x, model)
    else:
        try:
            y_hat = model.clustering(x, g, batch_train=False)
        except TypeError:
            y_hat = model.clustering(x, adj, batch_train=False)

    # get embedding: prefer embed(), fallback to x (50D)
    try:
        emb = model.embed(x, g, batch_train=False).detach().cpu().numpy()
    except Exception:
        if isinstance(x, torch.Tensor):
            emb = x.squeeze(0).detach().cpu().numpy()
        else:
            emb = np.asarray(x)

    out_dir = getattr(args, 'out_dir', './results')
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, 'embedding_dinknet.npy'), emb)
    np.savetxt(os.path.join(out_dir, 'clusters.csv'), np.array(y_hat), delimiter=',', fmt='%d')

    # UMAP plot
    try:
        adata_plot = sc.AnnData(emb)
        sc.pp.neighbors(adata_plot, n_neighbors=15)
        sc.tl.umap(adata_plot, min_dist=0.3)
        adata_plot.obs['dinknet_cluster'] = np.array(y_hat).astype(str)
        sc.pl.umap(adata_plot, color=['dinknet_cluster'], save=f"_dinknet.png", show=False)
    except Exception as e:
        print("[train] UMAP plotting failed:", e)

    # spatial plot
    try:
        if spatial_coords is not None:
            fig, ax = plt.subplots(figsize=(6,6))
            labs = np.array(y_hat).astype(int)
            xy = np.asarray(spatial_coords)
            ax.scatter(xy[:,0], xy[:,1], c=labs, s=2)
            ax.set_aspect('equal')
            plt.savefig(os.path.join(out_dir, 'spatial_clusters.png'), dpi=300)
            plt.close(fig)
    except Exception as e:
        print("[train] Spatial plot failed:", e)

    if y is not None:
        acc, nmi, ari, f1 = evaluation(y, y_hat)
        tqdm.write("test      ｜ acc:{:.2f} ｜ nmi:{:.2f} ｜ ari:{:.2f} ｜ f1:{:.2f}".format(acc, nmi, ari, f1))
        if args.wandb:
            wandb.log({"epoch": args.epochs, "loss": float(loss), "acc": acc, "nmi": nmi, "ari": ari, "f1": f1})
    else:
        tqdm.write("[train] test finished. Labels not provided; saved embeddings and clustering results.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser("DinkNet")
    # data
    parser.add_argument("--seed", type=int, default=2025, help="random seed")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="training device")
    parser.add_argument("--dataset", type=str, default="citeseer", help="dataset name")
    parser.add_argument("--dataset_dir", type=str, default="./data", help="dataset root path")
    parser.add_argument("--annoFile", type=str, default=None, help="optional annotation csv file in dataset_dir")
    parser.add_argument("--out_dir", type=str, default="./results", help="output directory")
    parser.add_argument("--n_cluster", type=int, default=None, help="number of clusters (if None auto-estimated)")
    parser.add_argument("--spatial_k", type=int, default=6, help="spatial k for spatial knn")
    # model
    parser.add_argument("--tradeoff", type=float, default=1e-10, help="tradeoff parameter")
    parser.add_argument("--activate", type=str, default="prelu", help="activation function")
    parser.add_argument("--hid_units", type=int, default=1536, help="number of hidden units")
    parser.add_argument("--encoder_layer", type=int, default=1, help="number of encoder layers")
    parser.add_argument("--projector_layer", type=int, default=1, help="number of projector layers")
    # training
    parser.add_argument("--lr", type=float, default=1e-2, help="learning rate")
    parser.add_argument("--wandb", action='store_true', default=False, help="enable wandb")
    parser.add_argument("--epochs", type=int, default=200, help="number of epochs")
    parser.add_argument("--batch_train", action='store_true', default=False, help="batch train")
    parser.add_argument("--batch_test", action='store_true', default=False, help="batch test")
    parser.add_argument("--batch_size", type=int, default=256, help="batch size")
    parser.add_argument("--dropout_rate", type=float, default=0.2, help="dropout rate")
    parser.add_argument("--eval_inter", type=int, default=10, help="interval of evaluation")
    args = parser.parse_args()
    train(args=args)
