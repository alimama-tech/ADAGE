#!/usr/bin/env python3
"""Download and prepare the AuctionNet AIGB-track datasets.

Usage:
    python task/auctionnet/prepare_data.py --dataset dense
    python task/auctionnet/prepare_data.py --dataset sparse

Uses only the Python standard library. Archives are retained for reuse.
"""
import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_URL = "https://alimama-bidding-competition.oss-cn-beijing.aliyuncs.com/share"
COPY_BUFFER = 8 * 1024 * 1024


def archive_urls(dataset):
    """Return the four traffic and three trajectory archive URLs."""
    if dataset == "dense":
        base = DATA_URL
        prefix = "autoBidding_aigb_track_data"
        trajectories = ["trajectory_data", "trajectory_data_extended_1", "trajectory_data_extended_2"]
    elif dataset == "sparse":
        base = DATA_URL + "/final"
        prefix = "autoBidding_aigb_track_final_data"
        trajectories = [f"trajectory_data_{i}" for i in range(1, 4)]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return (
        [("traffic", f"{base}/{prefix}_period_{periods}.zip")
         for periods in ("7-8", "9-10", "11-12", "13")]
        + [("trajectory", f"{base}/{prefix}_{part}.zip") for part in trajectories]
    )


def download_archive(url, destination, offline=False):
    if destination.exists():
        if not zipfile.is_zipfile(destination):
            raise ValueError(f"Invalid ZIP archive: {destination}; remove it and run again")
        print(f"Using archive: {destination.name}", flush=True)
        return
    if offline:
        raise FileNotFoundError(f"Archive not found in offline mode: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading: {destination.name}", flush=True)
    # A failed download leaves the previous completed archive untouched.
    with tempfile.TemporaryDirectory(prefix="download-", dir=destination.parent) as temporary:
        partial = Path(temporary) / destination.name
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, COPY_BUFFER)
            expected_size = response.headers.get("Content-Length")
        if expected_size is not None and partial.stat().st_size != int(expected_size):
            raise ValueError(f"Incomplete download: {destination.name}")
        if not zipfile.is_zipfile(partial):
            raise ValueError(f"Downloaded file is not a ZIP archive: {destination.name}")
        partial.replace(destination)


def csv_members(archive):
    """Flatten CSV member names without extracting archive paths."""
    members = []
    names = set()
    for member in archive.infolist():
        name = PurePosixPath(member.filename.replace("\\", "/"))
        if (member.is_dir() or "__MACOSX" in name.parts
                or name.name.startswith("._") or name.suffix.lower() != ".csv"):
            continue
        if name.name in names:
            raise ValueError(f"Duplicate CSV filename in {archive.filename}: {name.name}")
        names.add(name.name)
        members.append((member, name.name))
    if not members:
        raise ValueError(f"No CSV files in archive: {archive.filename}")
    return members


def extract_archives(archives, destination, expected_count, expected_names=None):
    """Extract the selected archives into one flat directory."""
    inventory = []
    names = set()
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            for member, name in csv_members(archive):
                if name in names:
                    raise ValueError(f"CSV filename appears in multiple archives: {name}")
                names.add(name)
                inventory.append((path, member.filename, name))
    if len(names) != expected_count or (expected_names is not None and names != expected_names):
        raise ValueError(f"Expected {expected_count} source CSVs in {destination.name}; found {sorted(names)}")
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="extract-", dir=destination) as temporary:
        for path, member_name, name in inventory:
            temporary_path = Path(temporary) / name
            with zipfile.ZipFile(path) as archive, archive.open(member_name) as source:
                with temporary_path.open("wb") as output:
                    shutil.copyfileobj(source, output, COPY_BUFFER)
            temporary_path.replace(destination / name)
            print(f"Extracted: {destination / name}", flush=True)
    return sorted(destination / name for name in names)


def concat_csvs(sources, destination):
    """Concatenate sorted CSVs with one header, preserving all row bytes."""
    sources = sorted(Path(source) for source in sources)
    if not sources or destination in sources:
        raise ValueError("Provide source CSVs separate from the merged output")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="merge-", dir=destination.parent) as temporary:
        partial = Path(temporary) / destination.name
        with partial.open("wb") as output:
            header = None
            for path in sources:
                with path.open("rb") as source:
                    current = source.readline()
                    if not current or not current.endswith(b"\n"):
                        raise ValueError(f"Missing CSV header or line ending: {path}")
                    if header is None:
                        header = current
                        output.write(header)
                    elif current.rstrip(b"\r\n") != header.rstrip(b"\r\n"):
                        raise ValueError(f"CSV headers differ: {path}")
                    # Prevent joining the last record of one file to the next.
                    source.seek(-1, 2)
                    if source.read(1) != b"\n":
                        raise ValueError(f"CSV does not end with a newline: {path}")
                    source.seek(len(current))
                    shutil.copyfileobj(source, output, COPY_BUFFER)
        partial.replace(destination)
    print(f"Created: {destination} ({len(sources)} source CSVs)", flush=True)


def prepare_data(dataset, data_dir, archives_dir=None, offline=False):
    data_dir = Path(data_dir).resolve()
    archives_dir = Path(archives_dir).resolve() if archives_dir else data_dir / ".downloads"
    archives = {"traffic": [], "trajectory": []}
    for kind, url in archive_urls(dataset):
        path = archives_dir / url.rsplit("/", 1)[-1]
        download_archive(url, path, offline=offline)
        archives[kind].append(path)

    traffic = extract_archives(
        archives["traffic"], data_dir / "traffic", expected_count=7,
        expected_names={f"period-{i}.csv" for i in range(7, 14)},
    )
    trajectories = extract_archives(archives["trajectory"], data_dir / "trajectory", expected_count=3)
    concat_csvs(trajectories, data_dir / "trajectory/trajectory_data_all.csv")
    concat_csvs(traffic, data_dir / "traffic/period-x.csv")
    print(f"\nPrepared {dataset} data. Config paths:\n"
          f'data_path: "{(data_dir / "trajectory/trajectory_data_all.csv").as_posix()}"\n'
          f'eval_data_path: "{(data_dir / "traffic/period-x.csv").as_posix()}"')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("dense", "sparse"), default="dense", help="Reward setting (default: dense)")
    parser.add_argument("--data-dir", type=Path, help="Output directory (default: auctionnet_env/data or data_sparse)")
    parser.add_argument("--archives-dir", type=Path, help="ZIP archive directory (default: DATA_DIR/.downloads)")
    parser.add_argument("--offline", action="store_true", help="Use existing ZIP archives without downloading")
    args = parser.parse_args()
    data_dir = args.data_dir or REPO_ROOT / "auctionnet_env" / ("data" if args.dataset == "dense" else "data_sparse")
    try:
        prepare_data(args.dataset, data_dir, args.archives_dir, args.offline)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Data preparation failed: {error}\n")


if __name__ == "__main__":
    main()
