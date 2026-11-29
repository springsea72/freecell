import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile


def iter_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at line {line_number}: {exc}") from exc
            yield row


def write_jsonl(path, rows, *, checksum=False) -> str | None:
    digest = sha256() if checksum else None
    with _atomic_output(path) as handle:
        for row in rows:
            line = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
            handle.write(line)
            if digest is not None:
                digest.update(line)
    return digest.hexdigest() if digest is not None else None


def write_json(path, data) -> None:
    encoded = (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with _atomic_output(path) as handle:
        handle.write(encoded)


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
