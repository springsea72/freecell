"""Fit candidate-independent terminal scores without changing the promoted openings."""

import argparse
from collections import Counter
from itertools import product
import json
from math import exp, inf, log1p, nextafter
from pathlib import Path
from statistics import pstdev
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_finalist_panel_supervision as panels
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES
from learned_policy import state_value_scores_from_output
from opening_fusion import score_pending_openings, score_pending_openings_with_readout
from opening_probe_search import score_joint_opening_finalists, score_opening_promotion, search_opening_probes
from policy_features import MOVE_FEATURE_SIZE, state_to_features


partners, peak, promotion = panels.partners, panels.peak, panels.promotion
CONTROL, THREE, EIGHT = promotion.CONTROL, "fit_three", "fit_eight"
SCOPES = (THREE, EIGHT)
METHODS = (CONTROL, *SCOPES, *(f"{scope}_gate" for scope in SCOPES))
CAP, LOCK = panels.CAP, "terminal_readouts.json"
SETTINGS = {"source": panels.SETTINGS, "prediction": "candidate_scored_individually_at_40_and_120",
            "fit": "equal_deal_mean_pairwise_logistic_loss_on_scaled_scores",
            "blend_grid": "0_to_1_in_0.01_steps", "fit_scopes": list(SCOPES),
            "gate": "train_only_retain_all_model_wins_and_add_one_then_score_margin", "selection": "fixed_incumbent_promotions",
            "observation": "after_training_lock_keep_routed_wins_and_add_one", "budget_changes": 0}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="lock_reproduced_before_observation")
    receipt = json.loads(proof.read_bytes())
    prior, _ = read_file_reference(source, report["inputs"]["verified_single_replacement"]["verification"])
    data, archived, lock, _, _ = panels._inputs(prior, target)
    if (report["settings"] != panels.SETTINGS or receipt["matched_folds_reproduced"] != 4
            or receipt["training_replacement_trials_reproduced"] != 3500 or receipt["observation_live_searches_reproduced"] != 847
            or report["reserved_validation_deals"] != data[6] or receipt["reserved_deals_used"] is not False):
        raise ValueError("expected the verified promotion panels and original independent reservation")
    return data, archived, lock, {"verified_training_panels": reference}


def _independent_scores(candidate, runtime):
    _, (value, torch, _), readout = runtime
    early = state_to_features(candidate["snapshots"]["40"]["state"])
    late = state_to_features(candidate["snapshots"]["120"]["state"]) + [0.0] * MOVE_FEATURE_SIZE
    with torch.inference_mode():
        a = torch.nn.functional.linear(value.model.state_encoder(torch.tensor([early], dtype=torch.float32, device=value.device)), *readout).item()
        b = state_value_scores_from_output(value.model(torch.tensor([late], dtype=torch.float32, device=value.device))).item()
    return a, b


def _fit(seeds, rows, scope):
    eligible = {seed: rows[seed]["finalists"] if scope == THREE else rows[seed]["positions"] for seed in seeds}
    values = [rows[seed]["positions"][index] for seed, indices in eligible.items() for index in indices]
    scale = [max(pstdev(value[stage] for value in values), 1e-6) for stage in (0, 1)]
    paired = []
    for seed, indices in eligible.items():
        row = rows[seed]
        win = [row["positions"][index] for index in indices if row["outcomes"][index]["solved"]]
        lose = [row["positions"][index] for index in indices if not row["outcomes"][index]["solved"]]
        if win and lose:
            paired.append([((a[0] - b[0]) / scale[0], (a[1] - b[1]) / scale[1]) for a, b in product(win, lose)])
    if not paired:
        raise ValueError("terminal scoring needs in-deal winning and losing candidates")

    def loss(weight):
        total = 0.0
        for pairs in paired:
            margins = [weight * a + (1 - weight) * b for a, b in pairs]
            total += sum(log1p(exp(-abs(margin))) + max(0.0, -margin) for margin in margins) / len(margins)
        return total / len(paired), abs(weight - 0.5)

    weight = min((step / 100 for step in range(101)), key=loss)
    return {"weight_40": weight, "scale": scale, "pair_deals": len(paired), "pairs": sum(map(len, paired))}


def _scores(readout, pairs):
    weight = readout["weight_40"]
    a, b = readout["scale"]
    return {index: weight * values[0] / a + (1 - weight) * values[1] / b for index, values in pairs.items()}


def _proposal(row, readout):
    scores = _scores(readout, {index: row["positions"][index] for index in row["finalists"]})
    chosen = max(scores, key=lambda index: (scores[index], -row["order"][index]))
    return chosen, scores[chosen] - scores[row["control"]]


def _gate(seeds, rows, readout):
    changes = []
    for seed in seeds:
        row = rows[seed]
        selected, gap = _proposal(row, readout)
        if gap <= 0 or selected == row["control"]:
            continue
        incumbent = row["outcomes"][row["control"]]["solved"]
        result = row["outcomes"][selected]["solved"]
        changes.append((gap, incumbent and not result, result and not incumbent, result and not incumbent and row["route"] == peak.MODEL))
    choices = []
    for margin in {0.0, *(nextafter(gap, inf) for gap, _, _, _ in changes)}:
        moves = [(lost, gained, routed) for gap, lost, gained, routed in changes if gap >= margin]
        added = sum(gained for _, gained, _ in moves)
        if added and not any(lost for lost, _, _ in moves):
            choices.append((-sum(routed for _, _, routed in moves), -added, len(moves), -margin))
    return -min(choices)[-1] if choices else None


def _decisions(row, fits, gates):
    selected, gaps = {CONTROL: row["control"]}, {}
    for name, head in fits.items():
        winner, gap = _proposal(row, head)
        selected[name] = winner
        gaps[name] = gap
        margin = gates[name]
        selected[f"{name}_gate"] = winner if margin is not None and gap > 0 and gap >= margin else row["control"]
    winners = sorted(index for index in row["finalists"] if row["outcomes"][index]["solved"])
    return {"seed": row["seed"], "route": row["route"], "continued_root_solved": row["continued_root_solved"], "gaps": gaps,
            "methods": {method: {"finalists": row["finalists"], "selected": index, "covered": winners,
                                 "outcome": {"solved": row["outcomes"][index]["solved"]}} for method, index in selected.items()}}


def _training_rows(groups, known, routes, runtimes, reference):
    all_rows = {}
    for name, cases in groups.items():
        rows = {}
        cached = {row["seed"]: row for row in reference["folds_out"][name][partners.AFTER]["cases"]}
        for case in cases:
            seed = case["seed"]
            data = cached[seed]["methods"][CONTROL]
            roster = data["finalists"]
            labels = known[name][seed]
            outcomes = {row["index"]: row["outcomes"][CAP] for row in labels}
            root = routes[name][seed]
            if data["outcome"]["solved"] != outcomes[data["selected"]]["solved"]:
                raise ValueError(f"verified terminal outcome is missing on {seed}")
            rows[seed] = {"seed": seed, "finalists": roster, "control": data["selected"], "outcomes": outcomes,
                          "positions": {row["index"]: _independent_scores(row, runtimes[name]) for row in labels},
                          "order": {row["index"]: row["probe_order"] for row in labels}, "route": peak._decision(root, peak.BASELINE)[0],
                          "continued_root_solved": root["root"]["solved"]}
        all_rows[name] = rows
    return all_rows


def _live(choices, runtime, outcomes, readout, margin, *, gated, correction=None):
    _, (value, torch, heads), terminal_readout = runtime
    independent = {}

    def promote(ranked, width):
        selected, _ = score_opening_promotion(ranked, width, lambda nodes: score_pending_openings_with_readout(nodes, value, torch, heads["20"]),
                                               preserve_frozen_leader=True)
        return selected

    def early(pending):
        nodes = [attempt.pending for attempt in pending]
        if readout is not None:
            independent["40"] = [score_pending_openings_with_readout([node], value, torch, terminal_readout)[0] for node in nodes]
            if correction is not None:
                independent["early_nodes"] = nodes
        return score_pending_openings_with_readout(nodes, value, torch, terminal_readout)

    def frozen(stage, nodes):
        if readout is not None and stage == 120:
            independent["120"] = [score_pending_openings([node], value, torch)[0] for node in nodes]
            if correction is not None:
                independent["late_nodes"] = nodes
        return score_pending_openings(nodes, value, torch)

    def combine(positions, earlier, later):
        baseline = score_joint_opening_finalists(positions, earlier, later)
        if readout is None:
            return baseline
        scores = _scores(readout, dict(zip(positions, zip(independent["40"], independent["120"], strict=True), strict=True)))
        if correction is not None:
            for position, delta in zip(positions, correction(independent["early_nodes"], independent["late_nodes"]), strict=True):
                scores[position] += delta
        candidate = max(scores, key=lambda p: (scores[p], -p))
        incumbent = positions[max(range(len(baseline)), key=baseline.__getitem__)]
        gap = scores[candidate] - scores[incumbent]
        if gated and (margin is None or gap <= 0 or gap < margin):
            return baseline
        # `_rank_pending` breaks ties in original shortlist order.
        return [scores[pos] for pos in positions]

    search = search_opening_probes((choice.board for choice in choices), frozen, advance=3, promote_finalists=promote,
                                   finalist_scorer=early, second_probe_nodes=120, finalist_score_at=40, combine_finalist_scores=combine)
    probes = promotion.collection.splits._describe_probes(choices, search)
    selected = probes["selected_index"]
    finalists = [attempt["opening_index"] for attempt in probes["second_attempts"]]
    if (search.phase, search.spent, search.limit, len(finalists)) != ("continuation", FALLBACK_NODES, int(CAP), 3):
        raise ValueError("the independent finalist scorer changed the fixed promotion budget")
    _check_result(search.result, outcomes[selected])
    return {"finalists": finalists, "selected": selected, "outcome": _result_fields(search.result),
            "covered": sorted(index for index in finalists if outcomes[index]["solved"])}


def _check_live(row, record, runtime, fits, gates):
    choices = promotion._choices(row["seed"], runtime)
    for name in METHODS:
        scope = name.removesuffix("_gate")
        result = _live(choices, runtime, row["outcomes"], fits.get(scope), gates.get(scope), gated=name.endswith("_gate"))
        expected = record["methods"][name]
        if any(result[key] != expected[key] for key in ("finalists", "selected", "covered")) or result["outcome"]["solved"] != expected["outcome"]["solved"]:
            raise ValueError(f"the singleton terminal score disagrees with live search on {row['seed']}/{name}")


def _summaries(cohorts):
    return {name: {"cases": rows, "summary": promotion._summary(rows, methods=METHODS)} for name, rows in cohorts.items()}


def _train(groups, folds, runtimes, *, audit):
    rows = {seed: row for group in groups.values() for seed, row in group.items()}
    names = {seed: name for name, group in groups.items() for seed in group}
    held, log = {}, []
    for fold in folds:
        fitting = partners._fit_seeds(fold)[partners.AFTER]
        valid = set(fold["historical_validation"] + fold["new_validation"] + fold["additional_validation"])
        if set(fitting) != rows.keys() - valid or held.keys() & valid:
            raise ValueError("a terminal score crossed the archived deal split")
        fits = {scope: _fit(fitting, rows, scope) for scope in SCOPES}
        gates = {scope: _gate(fitting, rows, fit) for scope, fit in fits.items()}
        for seed in sorted(valid):
            held[seed] = _decisions(rows[seed], fits, gates)
            if audit:
                _check_live(rows[seed], held[seed], runtimes[names[seed]], fits, gates)
        log.append({"fold": fold["fold"], "validation_seeds": sorted(valid), "readouts": fits, "margins": gates})
        print(f"compared independent terminal scores on {len(valid)} held-out deals in fold {fold['fold']}", file=sys.stderr, flush=True)
    if held.keys() != rows.keys():
        raise ValueError("the terminal comparison did not score every held-out deal")
    return rows, _summaries({name: [held[seed] for seed in group] for name, group in groups.items()}), log


def _observe(older, archived, runtimes, fits, gates, *, audit):
    observations = {}
    for name, group in older["observed"].items():
        expected = {row["seed"]: row for row in archived["observed"][name][partners.AFTER]["cases"]}
        rows = []
        for route in group["cases"]:
            seed = route["seed"]
            runtime = runtimes[name]
            choices = promotion._choices(seed, runtime)
            candidates = promotion._capture(seed, choices, runtime, audit=audit, capture_terminal=True)
            outcomes = {row["index"]: row["outcomes"][CAP] for row in candidates}
            methods = {}
            for method in METHODS:
                scope = method.removesuffix("_gate")
                methods[method] = _live(choices, runtime, outcomes, fits.get(scope), gates.get(scope), gated=method.endswith("_gate"))
            peak._same_models({CONTROL: methods[CONTROL]}, expected[seed]["methods"])
            roster = methods[CONTROL]["finalists"]
            if any(result["finalists"] != roster for result in methods.values()):
                raise ValueError(f"terminal scoring changed incumbent promotion on {seed}")
            rows.append(partners._pack(route, {index for index, result in outcomes.items() if result["solved"]}, methods))
        observations[name] = rows
        print(f"replayed genuine terminal scoring on {len(rows)} observed deals in {name}", file=sys.stderr, flush=True)
    return _summaries(observations)


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    data, archived, lock, refs = _inputs(proof, target)
    _, groups, known, _, _, runtimes, reserved, _, _, _, routes, older, _ = data
    folds = lock["folds"]
    rows = _training_rows(groups, known, routes, runtimes, archived)
    by_seed, historical, log = _train(rows, folds, runtimes, audit=audit)
    eligible = []
    for scope in SCOPES:
        name = f"{scope}_gate"
        results = [section["summary"][name] for section in historical.values()]
        if any(row["added_wins"] for row in results) and not any(row["lost_wins"] or row["routed_lost"] for row in results):
            eligible.append(name)
    selected = min(eligible, default=CONTROL, key=lambda name: (-sum(len(group["summary"][name]["routed_added"]) for group in historical.values()),
                                                                -sum(len(group["summary"][name]["added_wins"]) for group in historical.values())))
    seeds = list(by_seed)
    fits = {scope: _fit(seeds, by_seed, scope) for scope in SCOPES}
    gates = {scope: _gate(seeds, by_seed, fit) for scope, fit in fits.items()}
    output.mkdir(parents=True, exist_ok=False)
    weights = output / LOCK
    write_json(weights, {"selected": selected, "eligible": eligible, "readouts": fits, "margins": gates, "folds": log})
    refs["selection"] = _reference(weights, weights.read_bytes(), target)
    print(f"locked {selected} before observing terminal outcomes", file=sys.stderr, flush=True)
    observed = _observe(older, archived, runtimes, fits, gates, audit=audit)
    outcomes = [section["summary"][selected] for section in observed.values()]
    return {"inputs": refs, "settings": SETTINGS, "folds": log, "selected": selected, "eligible": eligible,
            "folds_out": historical, "observed": observed, "reserved_validation_deals": reserved,
            "qualifies_for_fresh_validation": selected != CONTROL and any(row["routed_added"] for row in outcomes)
            and not any(row["routed_lost"] for row in outcomes)}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical terminal comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_training_panels"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        output = Path(directory) / "refit"
        rebuilt = _run(proof, output, audit=True)
        temp = output / comparison.name
        rebuilt["inputs"]["verified_training_panels"] = {key: _reference(*read_file_reference(temp, item), comparison)
                                                          for key, item in rebuilt["inputs"]["verified_training_panels"].items()}
        write_json(temp, rebuilt)
        for name in (comparison.name, LOCK):
            path = comparison.parent / name
            copy = duplicate if name == comparison.name else duplicate.with_name(name)
            if same_file_path(path, copy) or path.read_bytes() != copy.read_bytes() or path.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent live terminal scoring changed {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "lock_reproduced_before_observation": True, "matched_folds_reproduced": len(report["folds"]),
            "training_live_searches": len(METHODS) * sum(len(group["cases"]) for group in report["folds_out"].values()),
            "observation_live_searches": len(METHODS) * sum(len(group["cases"]) for group in report["observed"].values()),
            "reserved_deals_used": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            data = _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"independent finalist comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
