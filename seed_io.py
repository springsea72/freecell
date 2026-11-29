from pathlib import Path


def load_seeds(path):
    seeds = []
    seen = set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), start=1):
        field = line.split("#", 1)[0].strip()
        if not field:
            continue
        try:
            seed = int(field)
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: expected an integer seed") from exc
        if seed in seen:
            raise ValueError(f"{path}:{number}: duplicate seed {seed}")
        seeds.append(seed)
        seen.add(seed)
    if not seeds:
        raise ValueError(f"{path}: no seeds found")
    return seeds
