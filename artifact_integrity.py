from hashlib import sha256
from os.path import relpath
from pathlib import Path


def file_fingerprint(path) -> tuple[int, str]:
    digest = sha256()
    size = 0
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def manifest_file_reference(path, manifest_path) -> str:
    absolute = Path(path).resolve()
    directory = Path(manifest_path).resolve().parent
    try:
        return Path(relpath(absolute, directory)).as_posix()
    except ValueError:  # Windows paths on different drives cannot be relative.
        return absolute.as_posix()
