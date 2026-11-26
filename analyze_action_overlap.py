import argparse
import json
import sys
from pathlib import Path

from comparison_dataset_builder import build_comparison_samples, load_samples
from dataset_builder import observed_actions_by_state, sample_state_key
from trace_io import move_from_dict


def summarize_overlap(first, second, pairs):
    first_actions = observed_actions_by_state(first)
    second_actions = observed_actions_by_state(second)
    shared = first_actions.keys() & second_actions.keys()
    differences = {key for key in shared if len(first_actions[key] | second_actions[key]) > 1}
    contradicted = set()
    rejected_known_actions = 0
    for pair in pairs:
        key = sample_state_key(pair)
        rejected = move_from_dict(pair["rejected_action"])
        if rejected in first_actions.get(key, ()) or rejected in second_actions.get(key, ()):
            rejected_known_actions += 1
            contradicted.add(key)
    return {
        "samples": {"first": len(first), "second": len(second)},
        "common_seeds": len({key[0] for key in first_actions} & {key[0] for key in second_actions}),
        "unique_exact_states": len(first_actions.keys() | second_actions.keys()),
        "shared_exact_states": len(shared),
        "shared_states_with_different_actions": len(differences),
        "seeds_with_disagreements": len({key[0] for key in differences}),
        "comparison_pairs": len(pairs),
        "rejected_known_winning_actions": rejected_known_actions,
        "contradiction_states": len(contradicted),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure winning-action overlap between two FreeCell datasets.")
    parser.add_argument("--first", required=True)
    parser.add_argument("--second", required=True)
    parser.add_argument("--output", type=Path, help="Optional JSON output path.")
    args = parser.parse_args(argv)
    try:
        first = load_samples(args.first)
        second = load_samples(args.second)
        pairs, _ = build_comparison_samples(first + second, negative_strategy="heuristic_bad", seed=123)
        summary = summarize_overlap(first, second, pairs)
        rendered = json.dumps(summary, indent=2) + "\n"
        if args.output is not None:
            args.output.write_text(rendered, encoding="utf-8")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"analysis failed: {exc}", file=sys.stderr)
        return 1
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
