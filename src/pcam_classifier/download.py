from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
from hashlib import file_digest
from http.client import HTTPException
from pathlib import Path
import shutil
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

import h5py
import numpy as np
from tqdm import tqdm

from .project import DATA_FILES, SPLIT_SIZES


BASE_URL = "https://zenodo.org/records/2546921/files"
CHUNK_SIZE = 1024 * 1024
DOWNLOAD_WORKERS = 16
IMAGE_URLS = {
    "camelyonpatch_level_2_split_train_x.h5.gz": "https://drive.usercontent.google.com/download?id=1Ka0XfEMiwgCYPdTI-vv6eUElOBnKFKQ2&export=download&confirm=t",
    "camelyonpatch_level_2_split_valid_x.h5.gz": "https://drive.usercontent.google.com/download?id=1hgshYGWK8V-eGRy8LToWJJgDU_rXWVJ3&export=download&confirm=t",
    "camelyonpatch_level_2_split_test_x.h5.gz": "https://drive.usercontent.google.com/download?id=1qV65ZqZvWzuIVthK8eVDhIwrbnsJdbg_&export=download&confirm=t",
}


def file_md5(path):
    with path.open("rb") as source:
        return file_digest(source, "md5").hexdigest()


def quarantine_file(path):
    destination = path.with_name(path.name + ".invalid")
    number = 1
    while destination.exists():
        destination = path.with_name(path.name + f".invalid.{number}")
        number += 1
    path.rename(destination)
    return destination


def download_chunk(url, start, end, total, chunk_path):
    size = end - start + 1
    if chunk_path.exists() and chunk_path.stat().st_size == size:
        return size
    for attempt in range(5):
        try:
            separator = "&" if "?" in url else "?"
            request = Request(
                f"{url}{separator}pcam_range={start}-{end}",
                headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity", "Cache-Control": "no-cache"},
            )
            with urlopen(request, timeout=45) as response:
                expected_range = f"bytes {start}-{end}/{total}"
                whole_file = response.status == 200 and start == 0 and size == total
                if not whole_file and (response.status != 206 or response.headers.get("Content-Range") != expected_range):
                    raise OSError(f"Unexpected HTTP range: {response.headers.get('Content-Range')}")
                data = response.read(size + 1)
            if len(data) != size:
                raise OSError(f"Incomplete chunk: received {len(data)}, expected {size}")
            partial = chunk_path.with_suffix(".part")
            partial.write_bytes(data)
            partial.replace(chunk_path)
            return size
        except (OSError, URLError, HTTPException) as error:
            if attempt == 4:
                raise RuntimeError(f"Could not download bytes {start}-{end} from {url}") from error
            sleep(min(2 ** attempt, 10))


def migrate_legacy_chunks(path, cache, total):
    legacy = path.parent / ".parts" / path.name
    if not legacy.exists():
        return
    old_size = 8 * 1024 * 1024
    for old_chunk in legacy.glob("*.chunk"):
        start = int(old_chunk.stem) * old_size
        expected = min(old_size, total - start)
        if old_chunk.stat().st_size != expected:
            continue
        with old_chunk.open("rb") as source:
            position = start
            while block := source.read(CHUNK_SIZE):
                destination = cache / f"{position // CHUNK_SIZE:06d}.chunk"
                if not destination.exists():
                    partial = destination.with_suffix(".part")
                    partial.write_bytes(block)
                    partial.replace(destination)
                position += len(block)


def clear_chunk_cache(cache, directory):
    if not cache.exists():
        return
    if not cache.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Chunk cache is outside the dataset directory")
    for part in cache.iterdir():
        if part.is_file() and part.suffix in {".chunk", ".part"}:
            part.unlink()
    if not any(cache.iterdir()):
        cache.rmdir()
    if cache.parent.exists() and not any(cache.parent.iterdir()):
        cache.parent.rmdir()


def download_file(url, path, expected_size, expected_md5):
    url = IMAGE_URLS.get(path.name, url)
    if path.exists():
        if path.stat().st_size == expected_size and file_md5(path) == expected_md5:
            return path
        quarantine_file(path)
    partial = path.with_name(path.name + ".part")
    if partial.exists():
        if partial.stat().st_size == expected_size and file_md5(partial) == expected_md5:
            partial.replace(path)
            return path
        quarantine_file(partial)
    for generation in range(2):
        cache = path.parent / ".parts" / (path.name + f".chunks-{CHUNK_SIZE}" + (".retry" if generation else ""))
        cache.mkdir(parents=True, exist_ok=True)
        if generation == 0:
            migrate_legacy_chunks(path, cache, expected_size)
        chunks = [
            (start, min(start + CHUNK_SIZE, expected_size) - 1, cache / f"{index:06d}.chunk")
            for index, start in enumerate(range(0, expected_size, CHUNK_SIZE))
        ]
        completed = sum(
            end - start + 1 for start, end, chunk in chunks
            if chunk.exists() and chunk.stat().st_size == end - start + 1
        )
        pending = [
            (start, end, chunk) for start, end, chunk in chunks
            if not chunk.exists() or chunk.stat().st_size != end - start + 1
        ]
        with tqdm(total=expected_size, initial=completed, unit="B", unit_scale=True, desc=path.name, mininterval=2) as progress:
            with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as executor:
                futures = [
                    executor.submit(download_chunk, url, start, end, expected_size, chunk)
                    for start, end, chunk in pending
                ]
                try:
                    for future in as_completed(futures):
                        progress.update(future.result())
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        with partial.open("wb") as destination:
            for start, end, chunk in chunks:
                with chunk.open("rb") as source:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
        if partial.stat().st_size == expected_size and file_md5(partial) == expected_md5:
            partial.replace(path)
            clear_chunk_cache(cache, path.parent)
            clear_chunk_cache(path.parent / ".parts" / path.name, path.parent)
            return path
        quarantine_file(partial)
        quarantine_file(cache)
    raise ValueError(f"Publisher MD5 mismatch after two verified-range downloads: {path.name}")


def organize_data_files(data_dir):
    data_dir = Path(data_dir)
    directories = {}
    for split, files in DATA_FILES.items():
        directory = data_dir / ("validation" if split == "valid" else split)
        directory.mkdir(parents=True, exist_ok=True)
        directories[split] = directory
        for kind in files:
            suffix = "meta.csv" if kind == "meta" else f"{kind}.h5.gz"
            archive = f"camelyonpatch_level_2_split_{split}_{suffix}"
            extracted = archive.removesuffix(".gz")
            for name in {archive, extracted, archive + ".part", extracted + ".part"}:
                old_path = data_dir / name
                new_path = directory / name
                if old_path.is_file():
                    if new_path.exists():
                        if old_path.stat().st_size == new_path.stat().st_size and file_md5(old_path) == file_md5(new_path):
                            quarantine_file(old_path)
                            continue
                        raise FileExistsError(f"Conflicting files: {old_path} and {new_path}")
                    old_path.rename(new_path)
    return directories


def usable_h5(path, kind, count):
    try:
        with h5py.File(path, "r") as handle:
            expected = (count, 96, 96, 3) if kind == "x" else (count, 1, 1, 1)
            return handle[kind].shape == expected and handle[kind][0].size > 0 and handle[kind][-1].size > 0
    except (OSError, KeyError, IndexError):
        return False



def prepare_data_file(directory, split, kind):
    details = DATA_FILES[split][kind]
    suffix = "meta.csv" if kind == "meta" else f"{kind}.h5.gz"
    filename = f"camelyonpatch_level_2_split_{split}_{suffix}"
    archive = download_file(
        f"{BASE_URL}/{filename}?download=1",
        directory / filename, details["size"], details["md5"],
    )
    output = archive
    if kind != "meta":
        output = archive.with_suffix("")
        if not usable_h5(output, kind, SPLIT_SIZES[split]):
            if output.exists():
                quarantine_file(output)
            partial = output.with_name(output.name + ".extracting")
            with gzip.open(archive, "rb") as source, partial.open("wb") as destination:
                with tqdm(unit="B", unit_scale=True, desc=f"Extract {split}/{kind}", mininterval=2) as progress:
                    while block := source.read(CHUNK_SIZE):
                        destination.write(block)
                        progress.update(len(block))
            if not usable_h5(partial, kind, SPLIT_SIZES[split]):
                raise ValueError(f"Unexpected HDF5 structure: {partial.name}")
            partial.replace(output)
    return output


def download_pcam(data_dir):
    directories = organize_data_files(data_dir)
    result = {split: {} for split in DATA_FILES}
    for kind in ("meta", "y"):
        for split in DATA_FILES:
            result[split][kind] = prepare_data_file(directories[split], split, kind)
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(prepare_data_file, directories[split], split, "x"): split
            for split in DATA_FILES
        }
        try:
            for future in as_completed(futures):
                result[futures[future]]["x"] = future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return result


def verify_pcam(data_files):
    summary = []
    slides = {}
    for split, files in data_files.items():
        count = SPLIT_SIZES[split]
        with h5py.File(files["x"], "r") as images, h5py.File(files["y"], "r") as labels:
            if images["x"].shape != (count, 96, 96, 3) or images["x"].dtype != np.dtype("uint8"):
                raise ValueError(f"Unexpected images in {split}")
            if labels["y"].shape != (count, 1, 1, 1):
                raise ValueError(f"Unexpected labels in {split}")
            targets = labels["y"][:].reshape(-1)
            if set(np.unique(targets)) != {0, 1}:
                raise ValueError(f"Non-binary labels in {split}")
            for start in tqdm(range(0, count, 4096), desc=f"Read {split} images", mininterval=2):
                images["x"][start:start + 4096]
        slides[split] = set()
        rows = 0
        with files["meta"].open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                slides[split].add(row["wsi"])
                rows += 1
        if rows != count:
            raise ValueError(f"Metadata row count mismatch in {split}")
        summary.append({
            "split": "validation" if split == "valid" else split,
            "images": count, "image_shape": (96, 96, 3),
            "negative": int((targets == 0).sum()), "positive": int((targets == 1).sum()),
            "metadata_rows": rows, "source_slides": len(slides[split]),
        })
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if slides[left] & slides[right]:
            raise ValueError(f"Source-slide overlap between {left} and {right}")
    return summary
