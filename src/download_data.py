"""Download the nine original Olist CSVs into data/raw.

Primary source: the public Kaggle dataset (needs a Kaggle account and API token).
Fallback source: Olist's own public GitHub repository, which hosts the same
nine CSV files and needs no credentials.

Usage:
    python src/download_data.py            # GitHub mirror
    python src/download_data.py --kaggle   # Kaggle API (requires ~/.kaggle/kaggle.json)

Existing files are skipped unless --force is given. Raw data is never modified.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

GITHUB_BASE = "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets"
KAGGLE_SLUG = "olistbr/brazilian-ecommerce"

FILES = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_products_dataset.csv",
    "olist_geolocation_dataset.csv",
    "product_category_name_translation.csv",
]


def download_github(force: bool) -> None:
    for name in FILES:
        dest = RAW / name
        if dest.exists() and not force:
            print(f"skip  {name} (exists)")
            continue
        url = f"{GITHUB_BASE}/{name}"
        print(f"get   {name}")
        tmp = dest.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, tmp)
        except Exception as exc:  # noqa: BLE001 - report and continue
            tmp.unlink(missing_ok=True)
            print(f"FAIL  {name}: {exc}", file=sys.stderr)
            raise
        tmp.replace(dest)
        print(f"ok    {name} ({dest.stat().st_size / 1024**2:.1f} MB)")


def download_kaggle(force: bool) -> None:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        raise SystemExit(
            "Install the Kaggle client first: pip install kaggle\n"
            "Then put your token at ~/.kaggle/kaggle.json."
        )
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(KAGGLE_SLUG, path=str(RAW), unzip=True, force=force)
    print(f"Downloaded to {RAW}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle", action="store_true", help="use the Kaggle API")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    if args.kaggle:
        download_kaggle(args.force)
    else:
        download_github(args.force)

    present = [f for f in FILES if (RAW / f).exists()]
    print(f"\n{len(present)}/{len(FILES)} files present in data/raw/")


if __name__ == "__main__":
    main()
