from pathlib import Path


def seeds_from_args(args) -> list[int]:
    seed = getattr(args, "seed", None)
    if seed is not None:
        return [seed]
    seeds = getattr(args, "seeds", None)
    if seeds is not None:
        return list(seeds)
    if getattr(args, "seed_file", None) is not None:
        return load_seeds(args.seed_file)
    return list(range(args.seed_start, args.seed_start + args.seed_count))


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
