import os
import argparse
import requests
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor
from functools import partial


# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------

SUBSETS = {
    "comm": {
        "base_url": "https://ftp.ncbi.nlm.nih.gov/pub/pmc/deprecated/oa_bulk/oa_comm/xml/",
        "download_dir": "./pmc_oa_comm_xml_2026",
    },
    "noncomm": {
        "base_url": "https://ftp.ncbi.nlm.nih.gov/pub/pmc/deprecated/oa_bulk/oa_noncomm/xml/",
        "download_dir": "./pmc_oa_noncomm_xml_2026",
    },
    "other": {
        "base_url": "https://ftp.ncbi.nlm.nih.gov/pub/pmc/deprecated/oa_bulk/oa_other/xml/",
        "download_dir": "./pmc_oa_other_xml_2026",
    },
    "baseline": {
        "base_url": "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/",
        "download_dir": "./pubmed_baseline_xml_extracted_2026",
    },
    "updatefiles": {
        "base_url": "https://ftp.ncbi.nlm.nih.gov/pubmed/updatefiles/",
        "download_dir": "./pubmed_updatefiles_xml_2026",
    },
}

MAX_WORKERS = 4


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download PMC/PubMed bulk data."
    )

    parser.add_argument(
        "subsets",
        nargs="+",
        choices=SUBSETS.keys(),
        help=(
            "Subset(s) to download. "
            "Choices: comm, noncomm, other, baseline, updatefiles"
        ),
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
        help=f"Number of parallel downloads per subset (default: {MAX_WORKERS})",
    )

    return parser.parse_args()


def list_files(base_url):
    """
    Parse FTP directory HTML listing and extract .tar.gz / .gz files.
    """
    resp = requests.get(base_url, timeout=60)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")

    files = []

    for link in soup.find_all("a"):
        href = link.get("href")

        if href and (href.endswith(".tar.gz") or href.endswith(".gz")):
            files.append(base_url + href)

    return files


def download_file(url, download_dir):
    """
    Download one file with resume support.
    """

    local_path = os.path.join(download_dir, os.path.basename(url))
    temp_path = local_path + ".part"

    # Already downloaded
    if os.path.exists(local_path):
        print(f"Already exists, skipping: {local_path}")
        return

    headers = {}

    if os.path.exists(temp_path):
        downloaded = os.path.getsize(temp_path)
        headers["Range"] = f"bytes={downloaded}-"
    else:
        downloaded = 0

    with requests.get(
        url,
        stream=True,
        headers=headers,
        timeout=60,
    ) as r:

        r.raise_for_status()

        # If resume was requested but server ignored Range,
        # restart rather than append duplicate data.
        if downloaded > 0 and r.status_code == 200:
            print(f"Server did not honor Range request. Restarting: {url}")
            downloaded = 0
            mode = "wb"
        else:
            mode = "ab" if downloaded > 0 else "wb"

        with open(temp_path, mode) as f:

            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    os.replace(temp_path, local_path)

    print(f"Finished: {local_path}")


def download_subset(subset, workers):
    """
    Download all files for one subset.
    """

    config = SUBSETS[subset]

    base_url = config["base_url"]
    download_dir = config["download_dir"]

    os.makedirs(download_dir, exist_ok=True)

    print()
    print("=" * 70)
    print(f"Subset      : {subset}")
    print(f"Source      : {base_url}")
    print(f"Destination : {download_dir}")
    print("=" * 70)

    files = list_files(base_url)

    print(f"Found {len(files)} files to download.")

    worker = partial(
        download_file,
        download_dir=download_dir,
    )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        executor.map(worker, files)


def main():
    args = parse_args()

    for subset in args.subsets:
        download_subset(
            subset=subset,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()