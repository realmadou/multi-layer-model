#!/usr/bin/env bash
# scripts/download_data.sh
# ─────────────────────────────────────────────────────────────────────────────
# Download the PTB-XL ECG Dataset from PhysioNet.
#
# Citation:
#   Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., & Schaeffter, T.
#   PTB-XL, a large publicly available electrocardiography dataset.
#   Scientific Data 7, 154 (2020). https://doi.org/10.1038/s41597-020-0495-6
#
# The full dataset is ~1.8 GB. The 100 Hz version (~550 MB) is sufficient
# for this project.
# ─────────────────────────────────────────────────────────────────────────────

set -e

VERSION="1.0.3"
BASE_URL="https://physionet.org/files/ptb-xl/${VERSION}"
DATA_DIR="./data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-${VERSION}"

echo "──────────────────────────────────────────────────────────────────────"
echo "  Downloading PTB-XL v${VERSION} from PhysioNet"
echo "  Destination: ${DATA_DIR}"
echo "──────────────────────────────────────────────────────────────────────"

mkdir -p "${DATA_DIR}"

# Metadata files
for FILE in ptbxl_database.csv scp_statements.csv; do
    echo "  → ${FILE}"
    wget -q -nc "${BASE_URL}/${FILE}" -O "${DATA_DIR}/${FILE}"
done

# 100 Hz records (records100/) – recommended for faster training
echo "  → records100/ (100 Hz ECG records, ~550 MB) …"
wget -q -r -np -nH --cut-dirs=4 \
     -A "*.hea,*.dat" \
     "${BASE_URL}/records100/" \
     -P "${DATA_DIR}/"

echo ""
echo "✓ Download complete.  Dataset located at:"
echo "  ${DATA_DIR}"
echo ""
echo "  Update configs/config.yaml  →  dataset.path  if you moved the data."
