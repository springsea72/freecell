import json
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile


def iter_jsonl(path, *, expected_sha256=None):
    with open_jsonl(path, expected_sha256=expected_sha256) as lines:
        for line_number, line in enumerate(lines, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at line {line_number}: {exc}") from exc
            yield row


@contextmanager
def open_jsonl(path, *, expected_sha256=None):
    path = Path(path)
    if expected_sha256 is None:
        lines = path.open("r", encoding="utf-8")
    else:
        lines = _checked_utf8_lines(path, expected_sha256)
    with closing(lines):
        yield lines


def _checked_utf8_lines(path: Path, expected_sha256: str):
    digest = sha256()
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            yield line.decode("utf-8")
    actual_sha256 = digest.hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(f"dataset SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual_sha256}")


def write_jsonl(path, rows, *, checksum=False) -> str | None:
    digest = sha256() if checksum else None
    with _atomic_output(path) as handle:
        for row in rows:
            line = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
            handle.write(line)
            if digest is not None:
                digest.update(line)
    return digest.hexdigest() if digest is not None else None


def write_json(path, data, *, sort_keys=True, newline="\n") -> None:
    content = json.dumps(data, ensure_ascii=False, sort_keys=sort_keys, indent=2) + "\n"
    with _atomic_output(path) as handle:
        handle.write(content.replace("\n", newline).encode("utf-8"))


@contextmanager
def _atomic_output(path):
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="wb", dir=target.parent, prefix=".dataset-", suffix=".partial", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            yield handle
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
