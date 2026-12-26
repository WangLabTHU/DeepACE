'''
数据集过滤, 可视化展示数据集

/home/hyu/Digital_Platform/manuals/fig2c_virtual_screen.py
'''

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import random
random.seed(42)

import os, sys
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from pyfaidx import Fasta
from collections import Counter

from scipy.spatial import distance
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr, pearsonr, rankdata

from sklearn.metrics.pairwise import pairwise_distances
from sklearn.covariance import EmpiricalCovariance
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import SpectralClustering
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

from scipy.stats import gaussian_kde
from scipy.ndimage import binary_fill_holes, binary_closing
from sklearn.decomposition import PCA
from umap import UMAP
from matplotlib.colors import TwoSlopeNorm
import joblib

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

ROOT = "."
OUTPUT_DIR = "./Supps/S15_filter_umap"

BW_METHOD = 0.25      # neighbourhood width of the local mean
MASK_FRAC = 0.001     # same support mask as the original figures

# (dataset, cell, motif, colour-bar label)
DATASETS = [
    ("MPRA", "HepG2", None, "local mean ΔlogFC"),
    ("MPRA", "K562", None, "local mean ΔlogFC"),
    ("MPRA", "SKNSH", None, "local mean ΔlogFC"),
    ("epigenetics", "HepG2", "ELF1_1_aim", "local mean log2 activity"),
    ("epigenetics", "HepG2", "HNF1A_1_aim", "local mean log2 activity"),
    ("epigenetics", "HepG2", "HNF4A_1_aim", "local mean log2 activity"),
]


def local_kernel_mean(X, Y, xy, values, covariance, chunk=4000):
    """Kernel-weighted mean of `values` at every point of the X/Y grid.

    `covariance` is gaussian_kde.covariance (already includes BW_METHOD).
    Point weights are uniform: using the label weights here would bias the
    local mean upward.
    """
    xy = np.asarray(xy, dtype=float)
    values = np.asarray(values, dtype=float)
    inv_cov = np.linalg.inv(covariance)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    out = np.empty(len(pts))
    for start in range(0, len(pts), chunk):
        diff = pts[start:start + chunk, None, :] - xy[None, :, :]
        expo = -0.5 * np.einsum('nij,jk,nik->ni', diff, inv_cov, diff)
        kern = np.exp(expo)
        den = kern.sum(axis=1)
        num = (kern * values).sum(axis=1)
        out[start:start + chunk] = np.divide(
            num, den, out=np.full_like(num, np.nan), where=den > 0)
    return out.reshape(X.shape)


def load_data(cell, motif=None, mode="total"):
    """Same loading / PCA(50) as refs/S15_filter_umap.py."""
    if dataset == "MPRA":
        primary_data = np.load(
            f"{ROOT}/Preds/D06_mpra/valids_MPRA_AdaLead_{cell}/uni_pred.npy")
        labels_df = pd.read_csv(f"{ROOT}/Datas/D06_mpra/valids.csv")
        labels_df = labels_df[labels_df["origin"] == "AdaLead"].nlargest(
            500, f"{cell}_prediction")
        labels = labels_df[f"{cell}_l2fc"].to_numpy()
    elif dataset == "epigenetics":
        primary_data = np.load(
            f"{ROOT}/Preds/D04_deeptfbu/valids_Epigenetics_{motif}/uni_pred.npy")
        labels_df = pd.read_excel(f"{ROOT}/Datas/D04_deeptfbu/3TF_MPRA.xlsx")
        labels_df = labels_df[labels_df['sequence_name'].str.contains(motif, na=False)]
        labels = labels_df["measured enhancer activity"].to_numpy()
        labels = np.log2(labels)
    else:
        raise ValueError("Invalid dataset input!")

    pseudo_data = np.load(f"{ROOT}/Preds/D10_random/random_sample_1/uni_pred.npy")
    combined_data = (np.vstack((primary_data, pseudo_data))
                     if len(pseudo_data) > 0 else primary_data)
    uni_selected = PCA(n_components=50, random_state=42).fit_transform(combined_data)
    primary_data = (uni_selected[:-len(pseudo_data)]
                    if len(pseudo_data) > 0 else uni_selected)
    pseudo_data = (uni_selected[-len(pseudo_data):]
                   if len(pseudo_data) > 0 else np.array([]))
    return primary_data, pseudo_data, labels


def preprocess_data(primary_data, pseudo_data, labels):
    """Same scaling / 20-60-20 split as refs/S15_filter_umap.py."""
    combined_data = (np.vstack((primary_data, pseudo_data))
                     if len(pseudo_data) > 0 else primary_data)
    scaled_data = StandardScaler().fit_transform(combined_data)
    scaled_primary = (scaled_data[:-len(pseudo_data)]
                      if len(pseudo_data) > 0 else scaled_data)
    scaled_pseudo = (scaled_data[-len(pseudo_data):]
                     if len(pseudo_data) > 0 else np.array([]))

    n_total = len(labels)
    n_top = int(n_total * 0.2)
    indices = np.argsort(labels)
    neg_data = scaled_primary[indices[:n_top]]
    pos_data = scaled_primary[indices[-n_top:]]
    mid_data = scaled_primary[indices[n_top:-n_top]]
    sorted_labels = np.concatenate([labels[indices[:n_top]],
                                    labels[indices[-n_top:]],
                                    labels[indices[n_top:-n_top]]])

    sample_data = (np.vstack((neg_data, pos_data, mid_data, scaled_pseudo))
                   if len(pseudo_data) > 0
                   else np.vstack((neg_data, pos_data, mid_data)))
    sample_labels = (['Negative'] * len(neg_data) + ['Positive'] * len(pos_data)
                     + ['Mid'] * len(mid_data) + ['Pseudo'] * len(scaled_pseudo))
    return sample_data, sample_labels, sorted_labels


def plot_umap(sample_data, sample_labels, sorted_labels, plot_tag, output_dir=None,
              cbar_label="local mean expression"):
    os.makedirs(output_dir, exist_ok=True)
    pseudo_mask = np.array(sample_labels) == 'Pseudo'
    umap = UMAP(n_components=2, random_state=42)
    embedding = umap.fit_transform(sample_data)
    df_plot = pd.DataFrame({
        'Dim1': embedding[:, 0],
        'Dim2': embedding[:, 1],
        'Group': sample_labels
    })
    pseudo_mask_df = df_plot['Group'] == 'Pseudo'
    real_mask = ~pseudo_mask_df
    df_plot.loc[real_mask, 'Expression'] = sorted_labels
    df_plot.loc[pseudo_mask_df, 'Expression'] = np.nan
    plt.figure(figsize=(8, 6))
    xy = df_plot.loc[real_mask, ['Dim1', 'Dim2']].values.T
    weights = df_plot.loc[real_mask, 'Expression'].values
    expr_raw = df_plot.loc[real_mask, 'Expression'].values
    expr_median = np.median(expr_raw)
    expr_mean = np.mean(expr_raw)
    weights = weights - weights.min() + 1e-6
    if len(weights) > 5:
        kde = gaussian_kde(xy, weights=weights, bw_method=BW_METHOD)
        xgrid = np.linspace(df_plot['Dim1'].min(), df_plot['Dim1'].max(), 400)
        ygrid = np.linspace(df_plot['Dim2'].min(), df_plot['Dim2'].max(), 400)
        X, Y = np.meshgrid(xgrid, ygrid)
        Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
        # ---- the change: local mean of the label instead of rescaled density
        valid = Z >= MASK_FRAC * Z.max()
        valid = binary_fill_holes(valid)
        valid = binary_closing(valid, structure=np.ones((5, 5)))
        Z_mean = local_kernel_mean(X, Y, xy.T, expr_raw, kde.covariance)
        Z_mean = np.ma.masked_where(~valid, Z_mean)
        # S15 labels are mostly positive: a 0-centred split wastes the blue half.
        # Centre the diverging map on the field's median instead, so both halves
        # are used (blue = below this dataset's typical region, red = above).
        ix = np.clip(np.searchsorted(xgrid, xy[0]) - 1, 0, len(xgrid) - 1)
        iy = np.clip(np.searchsorted(ygrid, xy[1]) - 1, 0, len(ygrid) - 1)
        vmin, vmax = float(Z_mean.min()), float(Z_mean.max())
        if vmax - vmin < 1e-12:
            vmin, vmax = vmin - 1e-6, vmax + 1e-6
        vcenter = float(np.ma.median(Z_mean[iy, ix]))
        vcenter = float(np.clip(vcenter, vmin + 1e-9, vmax - 1e-9))
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
        contour_real = plt.contourf(X, Y, Z_mean, levels=30, cmap='RdBu_r',
                                    alpha=0.85, norm=norm)
    plt.scatter(
        df_plot.loc[pseudo_mask_df, 'Dim1'],
        df_plot.loc[pseudo_mask_df, 'Dim2'],
        color='k', s=2, alpha=0.9, edgecolor="None", label='Pseudo'
    )
    cbar = plt.colorbar(contour_real, shrink=0.85)
    cbar.ax.tick_params(labelsize=11)
    cbar.set_label(cbar_label, fontsize=10)
    plt.title(f"UMAP (fit on Pseudo, contour real) - {plot_tag}", fontsize=12)
    plt.xlabel('UMAP Dim1', fontsize=14)
    plt.ylabel('UMAP Dim2', fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(loc='lower left', fontsize=9, frameon=True, framealpha=0.85,
               edgecolor='#d5dbe4')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/proj_umap_{plot_tag}.pdf",
                dpi=400, bbox_inches='tight')
    plt.savefig(f"{output_dir}/proj_umap_{plot_tag}.png",
                dpi=400, bbox_inches='tight')
    plt.close()


''' UMAP Analysis '''

pseudo_source = "random"
mode = "pca50"

for dataset in ["MPRA", "epigenetics"]:
    if dataset == "MPRA":
        cells = ["HepG2", "K562", "SKNSH"]
    elif dataset == "epigenetics":
        cells = ["HepG2", "HepG2", "HepG2"]
        motifs = ["ELF1_1_aim", "HNF1A_1_aim", "HNF4A_1_aim"]
    else:
        raise ValueError("Invalid dataset input!")
    for i, cell in enumerate(cells):
        motif = motifs[i] if dataset == "epigenetics" else None
        plot_tag = "epigenetics_" + motif.split("_")[0] if dataset == "epigenetics" else "mpra_" + cell
        print(f"Start Processing, dataset = {dataset}, cell type / motif = {plot_tag}, processing mode = {mode}, pseudo source = {pseudo_source}")
        primary_data, pseudo_data, labels = load_data(cell, motif, mode)
        sample_data, sample_labels, sorted_labels = preprocess_data(primary_data, pseudo_data, labels)
        cbar_label = ("local mean log2 activity" if dataset == "epigenetics"
                      else "local mean ΔlogFC")
        plot_umap(sample_data, sample_labels, sorted_labels, plot_tag,
                  output_dir=OUTPUT_DIR, cbar_label=cbar_label)
