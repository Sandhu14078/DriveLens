"""Download the four source tables and verify the exact bytes used by DriveLens."""

import gzip
import hashlib
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/karansarpal/fremtpl2-french-motor-tpl-insurance-claims"
OPENML = "https://data.openml.org/datasets/0004/{0}/dataset_{0}.arff"
FREQUENCY_BYTES = 36_288_567
CSV_HASHES = {
    "freq": "66477b983cc81b23f75590ad72e00ad4cc4b92a956b22b93732adb6070f006fb",
    "sev": "27bdce2d8628e06236afa5d1a174f5885148032f003cb635305e600c2fa922ad",
}
ARFF_HASHES = {
    "freq": "a45363e056e2ea56408b38eeb9d4d04d7f6c6982eb7a14ed5e807c7c71807cdd",
    "sev": "047632016b87e132247124f449a95d6d0e9f8ba05f2fe0947ef76ab8aaa10e0a",
}


def check(content, digest, name):
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {name}. See data/README.md before replacing it.")


def request_bytes(url, bounds=None):
    headers = {}
    if bounds:
        start, end = bounds
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=180) as response:
                data = response.read()
                if bounds and response.status == 206:
                    expected = f"bytes {start}-{end}/{FREQUENCY_BYTES}"
                    if (
                        response.headers.get("Content-Range") != expected
                        or len(data) != end - start + 1
                    ):
                        raise OSError("Incomplete OpenML range")
                return data
        except (HTTPException, OSError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def fetch(url, path):
    print("Downloading", path.name, flush=True)
    if path.name != "freMTPL2freq.arff":
        path.write_bytes(request_bytes(url))
        return

    # Small ranges let a dropped connection retry only the affected part.
    step = 2 * 1024 * 1024
    parts = [(i, min(i + step, FREQUENCY_BYTES) - 1) for i in range(0, FREQUENCY_BYTES, step)]
    first = request_bytes(url, parts[0])
    if len(first) == FREQUENCY_BYTES:  # Some servers always send the entire file.
        path.write_bytes(first)
        return
    with path.open("wb") as output, ThreadPoolExecutor(max_workers=3) as workers:
        output.write(first)
        for block in workers.map(lambda part: request_bytes(url, part), parts[1:]):
            output.write(block)
            print(f"  {output.tell() / FREQUENCY_BYTES:.0%}", flush=True)


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA) as temp:
        stage = Path(temp)
        archive = stage / "freMTPL2.zip"
        pending = []
        for dataset_id, key in enumerate(("freq", "sev"), 41214):
            name = f"freMTPL2{key}"
            csv = RAW / (name + ".csv")
            if csv.exists():
                check(csv.read_bytes(), CSV_HASHES[key], csv.name)
            else:
                if not archive.exists():
                    fetch(KAGGLE, archive)
                with ZipFile(archive) as source:
                    content = source.read(csv.name)
                check(content, CSV_HASHES[key], csv.name)
                tmp = stage / csv.name
                tmp.write_bytes(content)
                pending.append((tmp, csv))

            ref = DATA / (name + ".arff.gz")
            if ref.exists():
                check(gzip.decompress(ref.read_bytes()), ARFF_HASHES[key], ref.name)
            else:
                arff = DATA / (name + ".arff")
                if not arff.exists():
                    arff = stage / arff.name
                    fetch(OPENML.format(dataset_id), arff)
                content = arff.read_bytes()
                check(content, ARFF_HASHES[key], arff.name)
                packed = stage / ref.name
                packed.write_bytes(gzip.compress(content, mtime=0))
                pending.append((packed, ref))
        for src, dest in pending:
            with dest.open("xb") as target, src.open("rb") as source:
                shutil.copyfileobj(source, target)
    print("Verified the two Kaggle CSVs and both OpenML tables.")


if __name__ == "__main__":
    download()
