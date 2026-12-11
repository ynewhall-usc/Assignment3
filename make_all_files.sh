#!/bin/bash

TARGET_DIR="/scratch2/ynewhall/Assignment_3_trgn599/new_run_same_images_from_paper"
mkdir -p "$TARGET_DIR"

cat << 'EOF' > "$TARGET_DIR/setup_xenium_paper_run.py"
#!/usr/bin/env python3
"""
Creates all subsequent files and prepares the exact Figure 1b / 2a dataset
(10x Xenium FFPE Human Breast Cancer Rep1, pseudo-Visium binned & 600x600 cropped)
inside `/scratch2/ynewhall/Assignment_3_trgn599/new_run_same_images_from_paper`.
"""

import argparse
import shutil
import stat
import subprocess
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

WORK_DIR = Path("/scratch2/ynewhall/Assignment_3_trgn599/new_run_same_images_from_paper")
ISTAR_ROOT = Path("/scratch2/ynewhall/Assignment_3_trgn599/istar")
RAW_DIR = WORK_DIR / "raw_xenium"
DATA_DIR = WORK_DIR / "data_xenium_fast"
PLOTS_DIR = WORK_DIR / "comparison_plots"

# Official 10x Genomics Xenium FFPE Human Breast Cancer Rep1 (Figure 1b & Figure 2a)
XENIUM_OUTS_URL = (
    "https://cf.10xgenomics.com/samples/xenium/1.0.1/"
    "Xenium_FFPE_Human_Breast_Cancer_Rep1/Xenium_FFPE_Human_Breast_Cancer_Rep1_outs.zip"
)
XENIUM_HE_URL = (
    "https://cf.10xgenomics.com/samples/xenium/1.0.1/"
    "Xenium_FFPE_Human_Breast_Cancer_Rep1/Xenium_FFPE_Human_Breast_Cancer_Rep1_he_image.ome.tif"
)
XENIUM_ALIGN_URL = (
    "https://cf.10xgenomics.com/samples/xenium/1.0.1/"
    "Xenium_FFPE_Human_Breast_Cancer_Rep1/Xenium_FFPE_Human_Breast_Cancer_Rep1_he_imagealignment.csv"
)

PAPER_GENES = ["ERBB2", "ESR1", "PGR", "MS4A1"]
CROP_SIZE = 600
TARGET_TOTAL_GENES = 100


def write_executable(path: Path, content: str) -> None:
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def generate_subsequent_files() -> None:
    """Generates all downstream bash, sbatch, and plotting scripts inside WORK_DIR."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Fast iStar execution script (calls scripts in ISTAR_ROOT on DATA_DIR)
    run_fast_sh = f"""#!/usr/bin/env bash
set -euo pipefail

prefix="{DATA_DIR}/"
cd "{ISTAR_ROOT}"

python3 rescale.py "$prefix" --image --locs --radius
python3 preprocess.py "$prefix" --image
python3 extract_features.py "$prefix" --device="cuda"
python3 impute.py "$prefix" --epochs=100 --device="cuda" --n-states=5
python3 cluster.py "{DATA_DIR}/embeddings-gene.pickle" "$prefix" --filter-size=8 --min-cluster-size=20 --n-clusters=10
python3 -c 'import pickle, numpy as np; from pathlib import Path; from PIL import Image; d = Path("{DATA_DIR}"); arr = np.asarray(pickle.load(open(next((d / "cnts-super").glob("*.pickle")), "rb"))); Image.fromarray(np.full(arr.shape[:2], 255, dtype=np.uint8), mode="L").save(d / "mask-small.png")'
python3 plot_imputed.py "$prefix"
python3 plot_spots.py "$prefix"
python3 "{WORK_DIR}/plot_paper_comparison.py"
"""
    write_executable(WORK_DIR / "run_fast_xenium.sh", run_fast_sh)

    # 2. CPU-only Slurm job (Stage 1: Download, pseudo-Visium binning, 600x600 crop)
    cpu_sbatch = f"""#!/usr/bin/env bash
#SBATCH --job-name=xenium_cpu_prep
#SBATCH --output={WORK_DIR}/cpu_prep_%j.out
#SBATCH --error={WORK_DIR}/cpu_prep_%j.err
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00

set -euo pipefail
export PATH="/home1/ynewhall/.conda/envs/istar/bin:$PATH"

cd "{WORK_DIR}"
python3 -u setup_xenium_paper_run.py
"""
    write_executable(WORK_DIR / "submit_cpu_prep.sbatch", cpu_sbatch)

    # 3. 1-GPU Slurm job (Stage 2: HIPT features, 5-fold imputation, clustering, plotting)
    gpu_sbatch = f"""#!/usr/bin/env bash
#SBATCH --job-name=xenium_gpu_istar
#SBATCH --output={WORK_DIR}/gpu_istar_%j.out
#SBATCH --error={WORK_DIR}/gpu_istar_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00

set -euo pipefail
export PATH="/home1/ynewhall/.conda/envs/istar/bin:$PATH"

cd "{WORK_DIR}"
./run_fast_xenium.sh
"""
    write_executable(WORK_DIR / "submit_gpu_run.sbatch", gpu_sbatch)

    # 4. Figure 1b & Figure 2a side-by-side comparison plotter
    plot_script = f"""#!/usr/bin/env python3
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

WORK_DIR = Path("{WORK_DIR}")
DATA_DIR = WORK_DIR / "data_xenium_fast"
RAW_DIR = WORK_DIR / "raw_xenium"
OUT_DIR = WORK_DIR / "comparison_plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Save full Xenium slide with red bounding box showing exact 600x600 crop
full_he = RAW_DIR / "full_he.jpg"
crop_meta = DATA_DIR / "crop_box.txt"
if full_he.exists() and crop_meta.exists():
    x0, y0, x1, y1 = map(int, crop_meta.read_text().strip().split(","))
    img = Image.open(full_he).convert("RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([x0, y0, x1, y1], outline="red", width=12)
    img.save(OUT_DIR / "xenium_full_slide_red_crop_box.png")

# 2. Generate Figure 1b multi-gene grid (ERBB2, ESR1, PGR, MS4A1)
genes = ["ERBB2", "ESR1", "PGR", "MS4A1"]
fig, axes = plt.subplots(len(genes), 3, figsize=(13, 4.2 * len(genes)), dpi=300)
he_crop = Image.open(DATA_DIR / "he-raw.jpg")

for row_idx, g in enumerate(genes):
    spot_p = DATA_DIR / "spots" / f"{{g}}.png"
    imp_p = DATA_DIR / "cnts-super-plots" / f"{{g}}.png"
    axes[row_idx, 0].imshow(he_crop)
    axes[row_idx, 0].set_title(f"H&E Crop ({{g}})" if row_idx == 0 else "H&E Crop", fontweight="bold")
    axes[row_idx, 0].axis("off")

    if spot_p.exists():
        axes[row_idx, 1].imshow(Image.open(spot_p))
    axes[row_idx, 1].set_title(f"{{g}} Pseudo-Visium Spots (Fig. 1b Col 1)", fontweight="bold")
    axes[row_idx, 1].axis("off")

    if imp_p.exists():
        axes[row_idx, 2].imshow(Image.open(imp_p))
    axes[row_idx, 2].set_title(f"{{g}} iStar Super-Resolution (Fig. 1b Col 3)", fontweight="bold")
    axes[row_idx, 2].axis("off")

plt.tight_layout()
fig.savefig(OUT_DIR / "figure_1b_xenium_reproduction.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 3. Generate Figure 2a segmentation comparison
cluster_imgs = sorted((DATA_DIR / "clusters-gene").glob("*.png")) or ([DATA_DIR / "labels.png"] if (DATA_DIR / "labels.png").exists() else sorted((DATA_DIR / "masks").glob("*.png")))
if cluster_imgs:
    c_path = DATA_DIR / "clusters-gene" / "10.png"
    if not c_path.exists():
        c_path = cluster_imgs[0]
    fig2, ax2 = plt.subplots(1, 2, figsize=(11, 5.2), dpi=300)
    ax2[0].imshow(he_crop)
    ax2[0].set_title("H&E Histology Crop (Xenium Rep1)", fontweight="bold")
    ax2[0].axis("off")
    ax2[1].imshow(Image.open(c_path))
    ax2[1].set_title("iStar Tissue Segmentation (Fig. 2a)", fontweight="bold")
    ax2[1].axis("off")
    plt.tight_layout()
    fig2.savefig(OUT_DIR / "figure_2a_xenium_segmentation.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)

print(f"All Figure 1b / 2a comparison plots saved to {{OUT_DIR}}")
"""
    write_executable(WORK_DIR / "plot_paper_comparison.py", plot_script)
    print(f"[OK] Generated downstream scripts in {WORK_DIR}")


def download_if_missing(url: str, dest: Path, min_bytes: int = 1024) -> None:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[SKIP] Already downloaded: {dest.name} ({dest.stat().st_size} bytes)")
        return
    print(f"[DOWNLOAD] {url} -> {dest}")
    subprocess.run(
        ["curl", "-fL", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", str(dest), url],
        check=True,
    )


def prepare_xenium_dataset() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Check if istar repo already has pre-processed Xenium data
    existing_xenium = None
    for candidate in [
        ISTAR_ROOT / "data" / "xenium_breast",
        ISTAR_ROOT / "data" / "breast_xenium",
        ISTAR_ROOT / "data" / "Xenium_FFPE_Human_Breast_Cancer_Rep1",
    ]:
        if (candidate / "he-raw.jpg").exists() and (candidate / "cnts.tsv").exists():
            existing_xenium = candidate
            break

    if existing_xenium is not None:
        print(f"[INFO] Found pre-aligned Xenium dataset at {existing_xenium}")
        he_full = Image.open(existing_xenium / "he-raw.jpg").convert("RGB")
        he_full.save(RAW_DIR / "full_he.jpg", quality=95)
        cnts_df = pd.read_csv(existing_xenium / "cnts.tsv", sep="\t", index_col=0)
        locs_file = existing_xenium / ("locs-raw.tsv" if (existing_xenium / "locs-raw.tsv").exists() else "locs.tsv")
        locs_df = pd.read_csv(locs_file, sep="\t", index_col=0)
        px_size = float((existing_xenium / "pixel-size-raw.txt").read_text().strip())
        radius_px = float((existing_xenium / "radius-raw.txt").read_text().strip())
    else:
        outs_zip = RAW_DIR / "Xenium_FFPE_Human_Breast_Cancer_Rep1_outs.zip"
        he_ome = RAW_DIR / "Xenium_FFPE_Human_Breast_Cancer_Rep1_he_image.ome.tif"
        align_csv = RAW_DIR / "Xenium_FFPE_Human_Breast_Cancer_Rep1_he_imagealignment.csv"

        download_if_missing(XENIUM_OUTS_URL, outs_zip, min_bytes=10_000_000)
        download_if_missing(XENIUM_HE_URL, he_ome, min_bytes=10_000_000)
        download_if_missing(XENIUM_ALIGN_URL, align_csv, min_bytes=20)

        tx_parquet = RAW_DIR / "transcripts.parquet"
        if not tx_parquet.exists():
            print("[EXTRACT] Extracting transcripts.parquet from Xenium outs zip...")
            with zipfile.ZipFile(outs_zip, "r") as zf:
                matches = [m for m in zf.namelist() if m.endswith("transcripts.parquet")]
                if not matches:
                    raise FileNotFoundError("transcripts.parquet not found inside outs zip")
                with zf.open(matches[0]) as src, open(tx_parquet, "wb") as dst:
                    shutil.copyfileobj(src, dst)

        import tifffile
        print("[IMAGE] Loading H&E OME-TIFF and affine alignment matrix...")
        with tifffile.TiffFile(he_ome) as tif:
            series = tif.series[0]
            level_idx = min(2, len(series.levels) - 1)
            downsample = 2 ** level_idx
            img_arr = series.levels[level_idx].asarray()
            if img_arr.ndim == 3 and img_arr.shape[0] in (3, 4):
                img_arr = np.moveaxis(img_arr[:3], 0, -1)
            he_full = Image.fromarray(img_arr.astype(np.uint8)).convert("RGB")
            he_full.save(RAW_DIR / "full_he.jpg", quality=95)

        M_he_to_um = np.loadtxt(align_csv, delimiter=",")
        M_um_to_he = np.linalg.inv(M_he_to_um)

        px_size = 0.2125 * downsample
        radius_px = (55.0 / 2.0) / px_size

        print("[BINNING] Binning Xenium transcripts into pseudo-Visium spots (100 um pitch, 55 um diameter)...")
        tx = pd.read_parquet(tx_parquet, columns=["x_location", "y_location", "feature_name", "qv"])
        tx["feature_name"] = tx["feature_name"].apply(lambda x: x.decode("utf-8") if isinstance(x, bytes) else str(x))
        tx = tx[(tx["qv"] >= 20) & (~tx["feature_name"].str.startswith(("NegControl", "BLANK", "antisense")))]

        coords_um = np.column_stack([tx["x_location"].to_numpy(), tx["y_location"].to_numpy(), np.ones(len(tx))])
        coords_px = (coords_um @ M_um_to_he.T)[:, :2] / downsample
        tx["px_x"] = coords_px[:, 0]
        tx["px_y"] = coords_px[:, 1]

        pitch_px = 100.0 / px_size
        row_step = pitch_px * np.sqrt(3) / 2.0
        xs = np.arange(radius_px, he_full.width - radius_px, pitch_px)
        ys = np.arange(radius_px, he_full.height - radius_px, row_step)

        spots = []
        for r_idx, y in enumerate(ys):
            x_offset = (pitch_px / 2.0) if (r_idx % 2 == 1) else 0.0
            for x in xs + x_offset:
                if x < he_full.width - radius_px:
                    spots.append((f"spot_{len(spots)}", x, y))
        locs_df = pd.DataFrame(spots, columns=["spot", "x", "y"]).set_index("spot")

        from scipy.spatial import cKDTree
        tree = cKDTree(locs_df[["x", "y"]].to_numpy())
        dists, idxs = tree.query(tx[["px_x", "px_y"]].to_numpy(), k=1, distance_upper_bound=radius_px)
        valid = np.isfinite(dists)
        tx_valid = tx.iloc[valid].copy()
        tx_valid["spot"] = locs_df.index[idxs[valid]]

        cnts_df = (
            tx_valid.groupby(["spot", "feature_name"])
            .size()
            .unstack(fill_value=0)
            .reindex(locs_df.index, fill_value=0)
        )
        non_empty = cnts_df.sum(axis=1) >= 20
        locs_df = locs_df.loc[non_empty]
        cnts_df = cnts_df.loc[non_empty]

    # Crop 600x600 region centered on the dense ERBB2+ tumor core
    w, h = he_full.size
    if "ERBB2" in cnts_df.columns and cnts_df["ERBB2"].sum() > 0:
        weights = np.maximum(cnts_df["ERBB2"].to_numpy(), 0)
        cx = int(np.average(locs_df["x"], weights=weights))
        cy = int(np.average(locs_df["y"], weights=weights))
    else:
        cx = int(np.median(locs_df["x"]))
        cy = int(np.median(locs_df["y"]))

    x0 = max(0, min(w - CROP_SIZE, cx - CROP_SIZE // 2))
    y0 = max(0, min(h - CROP_SIZE, cy - CROP_SIZE // 2))
    x1, y1 = x0 + CROP_SIZE, y0 + CROP_SIZE

    he_crop = he_full.crop((x0, y0, x1, y1))
    he_crop.save(DATA_DIR / "he-raw.jpg", quality=95)
    (DATA_DIR / "crop_box.txt").write_text(f"{x0},{y0},{x1},{y1}\n")

    in_box = (
        (locs_df["x"] >= x0 + radius_px)
        & (locs_df["x"] < x1 - radius_px)
        & (locs_df["y"] >= y0 + radius_px)
        & (locs_df["y"] < y1 - radius_px)
    )
    locs_sub = locs_df.loc[in_box].copy()
    locs_sub["x"] -= x0
    locs_sub["y"] -= y0
    cnts_sub = cnts_df.loc[locs_sub.index].copy()

    forced = [g for g in PAPER_GENES if g in cnts_sub.columns]
    variances = cnts_sub.var(axis=0).sort_values(ascending=False)
    remaining = [g for g in variances.index if g not in forced][: max(0, TARGET_TOTAL_GENES - len(forced))]
    selected_genes = forced + remaining
    cnts_sub = cnts_sub[selected_genes]

    locs_sub.to_csv(DATA_DIR / "locs-raw.tsv", sep="\t")
    cnts_sub.to_csv(DATA_DIR / "cnts.tsv", sep="\t")
    (DATA_DIR / "gene-names.txt").write_text("\n".join(selected_genes) + "\n")
    (DATA_DIR / "pixel-size-raw.txt").write_text(f"{px_size:.6f}\n")
    (DATA_DIR / "pixel-size.txt").write_text("0.5\n")
    (DATA_DIR / "radius-raw.txt").write_text(f"{radius_px:.6f}\n")

    print(
        f"[DONE] Prepared {DATA_DIR}: crop=({x0},{y0})-({x1},{y1}), "
        f"spots={len(locs_sub)}, genes={len(selected_genes)} (includes {forced})"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate-scripts-only", action="store_true")
    args = parser.parse_args()

    generate_subsequent_files()
    if not args.generate_scripts_only:
        prepare_xenium_dataset()


if __name__ == "__main__":
    main()
EOF
chmod +x "$TARGET_DIR/setup_xenium_paper_run.py"

cat << 'EOF' > "$TARGET_DIR/submit_pipeline.sh"
#!/usr/bin/env bash
set -euo pipefail

DIR="/scratch2/ynewhall/Assignment_3_trgn599/new_run_same_images_from_paper"
cd "$DIR"

# 1. Generate all subsequent files
/home1/ynewhall/.conda/envs/istar/bin/python setup_xenium_paper_run.py --generate-scripts-only

# 2. Submit Stage 1: CPU-only download, pseudo-Visium binning & 600x600 crop
CPU_JOB_ID=$(sbatch --parsable submit_cpu_prep.sbatch)
echo "Submitted Stage 1 (CPU prep): Job ID $CPU_JOB_ID"

# 3. Submit Stage 2: 1-GPU iStar training, clustering & Figure 1b/2a plotting
GPU_JOB_ID=$(sbatch --parsable --dependency=afterok:${CPU_JOB_ID} submit_gpu_run.sbatch)
echo "Submitted Stage 2 (1-GPU iStar): Job ID $GPU_JOB_ID (waiting on $CPU_JOB_ID)"
echo "Monitor with: squeue -u $USER"
EOF
chmod +x "$TARGET_DIR/submit_pipeline.sh"

echo "Created $TARGET_DIR/setup_xenium_paper_run.py and $TARGET_DIR/submit_pipeline.sh"