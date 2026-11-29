from contextlib import contextmanager
from hashlib import sha256
from os.path import relpath
from pathlib import Path
from tempfile import NamedTemporaryFile


def same_file_path(first, second) -> bool:
    first, second = Path(first), Path(second)
    if first.resolve() == second.resolve():
        return True
    try:
        return first.samefile(second)
    except FileNotFoundError:
        return False


def file_fingerprint(path) -> tuple[int, str]:
    digest = sha256()
    size = 0
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def read_file_reference(container, reference):
    path = Path(container).parent / reference["path"]
    payload = path.read_bytes()
    if len(payload) != reference["size_bytes"] or sha256(payload).hexdigest() != reference["sha256"]:
        raise ValueError(f"archive fingerprint does not match: {path}")
    return path, payload


def manifest_file_reference(path, manifest_path) -> str:
    absolute = Path(path).resolve()
    directory = Path(manifest_path).resolve().parent
    try:
        return Path(relpath(absolute, directory)).as_posix()
    except ValueError:  # Windows paths on different drives cannot be relative.
        return absolute.as_posix()


def write_text_atomically(path, content: str, *, newline="\n") -> None:
    data = content.replace("\n", newline).encode("utf-8")
    with atomic_output(path) as handle:
        handle.write(data)


@contextmanager
def atomic_output(path):
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="wb", dir=target.parent, prefix=".freecell-", suffix=".partial", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            yield handle
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
