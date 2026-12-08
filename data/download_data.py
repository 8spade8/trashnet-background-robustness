"""Fetch and verify the publisher's pinned TrashNet archive."""
import hashlib
from pathlib import Path, PurePosixPath
import shutil
from urllib.request import urlretrieve
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
COMMIT = "6fa2b878c6c1b4304b91109070ce0edf9279bb31"
URL = f"https://raw.githubusercontent.com/garythung/trashnet/{COMMIT}/data/dataset-resized.zip"
CHECKSUM = "0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2"
CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
EXPECTED_IMAGES = 2527


def download() -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    archive = RAW / "dataset-resized.zip"
    if not archive.exists():
        temporary = archive.with_suffix(".download")
        urlretrieve(URL, temporary)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != CHECKSUM:
            temporary.unlink()
            raise RuntimeError("TrashNet download did not match the pinned checksum")
        temporary.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != CHECKSUM:
        raise RuntimeError(f"Checksum mismatch: {archive}")
    with ZipFile(archive) as bundle:
        members = []
        for item in bundle.infolist():
            path = PurePosixPath(item.filename)
            if len(path.parts) != 3 or path.parts[0] != "dataset-resized":
                continue
            if path.parent.name in CLASSES and path.suffix.lower() == ".jpg":
                if not path.stem.isalnum():
                    raise RuntimeError(f"Unexpected image name: {path}")
                members.append((item, RAW / Path(*path.parts)))
        if len(members) != EXPECTED_IMAGES or len({path for _, path in members}) != len(members):
            raise RuntimeError("Unexpected archive image inventory")
        for item, target in members:
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(item) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
    return RAW / "dataset-resized"


if __name__ == "__main__":
    print(download())
