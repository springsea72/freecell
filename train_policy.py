import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import learned_policy
from compare_solver import load_seeds
from dataset_builder import winning_action_indices
from dataset_jsonl import open_jsonl
from matched_training_inputs import SUPERVISION_FILES, load_matched_training_inputs
from policy_features import MOVE_FEATURE_SIZE, SUITS, features_from_sample, features_from_state_and_moves, move_to_features, state_to_features
from solver_value_dataset_builder import BOUNDED_OPENING_VALUE_SOURCE


COMPARISON_TARGETS = ("trace_action_preferred_over_sampled_legal_move",)
VALUE_TARGETS = ("solver_outcome_state_value",)
DEFAULT_WINNING_SET_LOSS_WEIGHT = 1.0
COMPARISON_INPUT_CACHE_BYTES = 32 * 1024 * 1024
SUPERVISION_INPUT_CACHE_BYTES = 32 * 1024 * 1024
VALUE_INPUT_CACHE_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class _PreparedSupervision:
    sample: dict
    state_features: object
    move_features: object
    action_index: int
    targets: tuple[int, ...]


def load_samples(path) -> list[dict]:
    samples = [sample for sample, _, _ in _read_supervision_samples(path)]
    if not samples:
        raise ValueError("dataset contains no samples")
    return samples


def _read_supervision_samples(path, *, expected_sha256=None):
    with open_jsonl(path, expected_sha256=expected_sha256) as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
                features = features_from_sample(sample)
                targets = winning_action_indices(sample)
            except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"invalid sample at line {line_number}: {exc}") from exc
            yield sample, features, targets


def _load_training_supervision(path, device, torch, *, expected_sha256=None):
    samples = []
    prepared = {} if device.type == "cpu" else None
    cached_bytes = 0
    for sample, (state, moves, action_index), targets in _read_supervision_samples(path, expected_sha256=expected_sha256):
        samples.append(sample)
        if prepared is not None:
            # Keep the state once per sample, plus one feature vector per candidate.
            cached_bytes += 4 * (len(state) + len(moves) * learned_policy.MOVE_FEATURE_SIZE)
            if cached_bytes > SUPERVISION_INPUT_CACHE_BYTES:
                prepared = None
            else:
                prepared[id(sample)] = _PreparedSupervision(
                    sample, torch.as_tensor(state, dtype=torch.float32, device=device),
                    torch.as_tensor(moves, dtype=torch.float32, device=device), action_index, targets,
                )
    if not samples:
        raise ValueError("dataset contains no samples")
    return samples, prepared


def comparison_dataset_paths(value) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [path for path in value if path is not None]
    return [value]


def load_comparison_samples(path_or_paths) -> list[dict]:
    return [pair for pair, _ in _read_comparison_samples(path_or_paths)]


def _read_comparison_samples(path_or_paths, *, expected_sha256=None):
    for path in comparison_dataset_paths(path_or_paths):
        with open_jsonl(path, expected_sha256=expected_sha256) as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    pair = json.loads(line)
                    features = comparison_features_from_pair(pair)
                except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"invalid comparison sample in {path} at line {line_number}: {exc}") from exc
                yield pair, features


def _load_training_comparisons(paths, validation_seeds, device, torch, *, prepare_inputs, expected_sha256=None):
    pairs = []
    rows = 0
    inputs = [] if prepare_inputs and device.type == "cpu" else None
    features_per_action = learned_policy.STATE_FEATURE_SIZE + learned_policy.MOVE_FEATURE_SIZE
    bytes_per_pair = 2 * features_per_action * 4  # Two float32 feature vectors.
    capacity = COMPARISON_INPUT_CACHE_BYTES // bytes_per_pair
    for pair, features in _read_comparison_samples(paths, expected_sha256=expected_sha256):
        rows += 1
        if validation_seeds and _sample_seed(pair, required=True) in validation_seeds:
            continue
        pairs.append(pair)
        if inputs is not None:
            if len(pairs) > capacity:
                inputs = None
            else:
                inputs.append(_comparison_model_input(features, device, torch))
    return pairs, rows, inputs


def load_value_samples(path_or_paths, validation_seeds=()) -> tuple[list[dict], int, int]:
    samples, _, rows_read, validation_rows = _load_value_partitions(path_or_paths, validation_seeds)
    return samples, rows_read, validation_rows


def _load_value_partitions(path_or_paths, validation_seeds, *, prepared_inputs=None, torch=None):
    paths = comparison_dataset_paths(path_or_paths)
    train_states, validation_states = {}, {}
    rows_read = 0
    validation_rows = 0
    prepare = prepared_inputs is not None
    bytes_per_input = 4 * (learned_policy.STATE_FEATURE_SIZE + learned_policy.MOVE_FEATURE_SIZE)
    capacity = VALUE_INPUT_CACHE_BYTES // bytes_per_input
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    sample = json.loads(line)
                    state, action = _value_sample_parts(sample)
                    seed = _sample_seed(sample, required=bool(validation_seeds))
                    state_key = sample.get("state_key")
                    if state_key is None:
                        state_key = state
                    key = (seed, json.dumps(state_key, sort_keys=True, separators=(",", ":")))
                    is_validation = seed in validation_seeds
                    partition = validation_states if is_validation else train_states
                    representative, total, count, model_input = partition.get(key, (sample, 0.0, 0, None))
                    if count and state == representative["state"]:
                        if action is not None:
                            move_to_features(state, action)
                    else:
                        state_features, move_features = _value_features(state, action)
                        if not count and prepare:
                            prepare = len(train_states) + len(validation_states) < capacity
                            if prepare:
                                model_input = torch.tensor(
                                    state_features + move_features, dtype=torch.float32, device="cpu",
                                )
                except (json.JSONDecodeError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
                    raise ValueError(f"invalid value sample in {path} at line {line_number}: {exc}") from exc
                rows_read += 1
                validation_rows += is_validation
                partition[key] = (representative, total + sample["state_value"], count + 1, model_input)
    train, validation = [], []
    for partition, rows in ((train_states, train), (validation_states, validation)):
        for representative, total, count, model_input in partition.values():
            aggregated = {**representative, "state_value": total / count}
            rows.append(aggregated)
            if prepare:
                prepared_inputs[id(aggregated)] = model_input
    return train, validation, rows_read, validation_rows


def _value_sample_parts(sample):
    if not isinstance(sample, dict) or not isinstance(sample.get("state"), dict):
        raise ValueError("state must be a dict")
    action = sample.get("action")
    if sample.get("source") == BOUNDED_OPENING_VALUE_SOURCE:
        if "action" in sample:
            raise ValueError("bounded opening state value rows must omit action")
    elif not isinstance(action, dict):
        raise ValueError("action must be a dict")
    value = sample.get("state_value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("state_value must be a number in [0, 1]")
    return sample["state"], action


def value_features_from_sample(sample):
    return _value_features(*_value_sample_parts(sample))


def _value_features(state, action):
    if action is None:
        return state_to_features(state), [0.0] * MOVE_FEATURE_SIZE
    state_features, move_features = features_from_state_and_moves(state, [action])
    return state_features, move_features[0]


def split_samples(samples, validation_split: float | None, seed: int, *, validation_deals=None):
    if validation_deals is None and (validation_split is None or not 0.0 <= validation_split < 1.0):
        raise ValueError("validation_split must be >= 0 and < 1")
    if not samples:
        raise ValueError("training split contains no samples")
    if validation_deals is None and validation_split == 0.0:
        return list(samples), []

    deal_seeds = sorted({_sample_seed(sample, required=True) for sample in samples})
    if validation_deals is None:
        if len(deal_seeds) < 2:
            raise ValueError("seed-based validation needs at least two deal seeds; use --validation-split 0")
        random.Random(seed).shuffle(deal_seeds)
        validation_count = max(1, min(len(deal_seeds) - 1, int(len(deal_seeds) * validation_split)))
        validation_seeds = set(deal_seeds[:validation_count])
    else:
        validation_deals = list(validation_deals)
        if not validation_deals or any(type(deal) is not int for deal in validation_deals):
            raise ValueError("explicit validation requires integer deal seeds")
        validation_seeds = set(validation_deals)
        if len(validation_seeds) != len(validation_deals):
            raise ValueError("explicit validation deal seeds must be distinct")
        unknown = validation_seeds.difference(deal_seeds)
        if unknown:
            raise ValueError(f"validation deal seeds are absent from supervision: {sorted(unknown)}")
        if len(validation_seeds) == len(deal_seeds):
            raise ValueError("explicit validation leaves no training deal seeds")
    train_samples = []
    validation_samples = []
    for sample in samples:
        destination = validation_samples if sample["seed"] in validation_seeds else train_samples
        destination.append(sample)
    return train_samples, validation_samples


def _sample_seed(sample, *, required=False):
    seed = sample.get("seed")
    if seed is None and not required:
        return None
    if type(seed) is not int:
        raise ValueError("sample needs an integer deal seed for seed-based validation")
    return seed


def _deal_seeds(samples):
    return sorted({seed for sample in samples if (seed := _sample_seed(sample)) is not None})


def train(args) -> dict:
    winning_set_loss_weight = getattr(args, "winning_set_loss_weight", DEFAULT_WINNING_SET_LOSS_WEIGHT)
    if not 0 <= winning_set_loss_weight <= 1:
        raise ValueError("winning-set-loss-weight must be between 0 and 1")
    validation_seed_file = getattr(args, "validation_seed_file", None)
    validation_deals = None if validation_seed_file is None else load_seeds(validation_seed_file)
    manifest_path = getattr(args, "matched_manifest", None)
    matched_inputs = None if manifest_path is None else load_matched_training_inputs(manifest_path, args.matched_arm)
    comparison_datasets = comparison_dataset_paths(getattr(args, "comparison_dataset", None))
    if matched_inputs is None:
        dataset_path = args.dataset
        supervision_checksum = comparison_checksum = None
    else:
        if getattr(args, "dataset", None) is not None or comparison_datasets:
            raise ValueError("matched manifest already specifies supervision and comparison inputs")
        protected = [matched_inputs.manifest_path, matched_inputs.comparison_path]
        protected.extend(matched_inputs.manifest_path.parent / name for name in SUPERVISION_FILES.values())
        if Path(args.output).resolve() in {path.resolve() for path in protected}:
            raise ValueError("model output must be distinct from the matched manifest and its inputs")
        dataset_path = matched_inputs.supervision_path
        comparison_datasets = [matched_inputs.comparison_path]
        supervision_checksum = matched_inputs.supervision_sha256
        comparison_checksum = matched_inputs.comparison_sha256

    torch = learned_policy._import_torch()
    device = learned_policy.resolve_device(args.device, torch=torch)
    _set_seed(args.seed, torch)

    samples, supervision_inputs = _load_training_supervision(
        dataset_path, device, torch, expected_sha256=supervision_checksum,
    )
    if matched_inputs is not None and len(samples) != matched_inputs.supervision_rows:
        raise ValueError(f"matched manifest expected {matched_inputs.supervision_rows} supervision rows, got {len(samples)}")
    train_samples, validation_samples = split_samples(
        samples, args.validation_split, args.seed, validation_deals=validation_deals,
    )
    validation_seeds = set(_deal_seeds(validation_samples))

    hidden_size = getattr(args, "hidden_size", learned_policy.DEFAULT_HIDDEN_SIZE)
    batch_size = getattr(args, "batch_size", 1)
    progress_loss_weight = getattr(
        args,
        "progress_loss_weight",
        learned_policy.DEFAULT_PROGRESS_LOSS_WEIGHT,
    )
    if hidden_size < 1:
        raise ValueError("hidden_size must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if progress_loss_weight < 0:
        raise ValueError("progress_loss_weight must be >= 0")
    comparison_loss_weight = getattr(args, "comparison_loss_weight", 0.0)
    if comparison_loss_weight < 0:
        raise ValueError("comparison_loss_weight must be >= 0")
    comparison_samples, comparison_rows, comparison_inputs = _load_training_comparisons(
        comparison_datasets, validation_seeds, device, torch, prepare_inputs=comparison_loss_weight > 0,
        expected_sha256=comparison_checksum,
    )
    if matched_inputs is not None and comparison_rows != matched_inputs.comparison_rows:
        raise ValueError(f"matched manifest expected {matched_inputs.comparison_rows} comparison rows, got {comparison_rows}")
    value_datasets = comparison_dataset_paths(getattr(args, "value_dataset", None))
    value_loss_weight = getattr(args, "value_loss_weight", 0.0)
    if value_loss_weight < 0:
        raise ValueError("value_loss_weight must be >= 0")
    value_inputs = {} if device.type == "cpu" and value_loss_weight > 0 else None
    value_samples, value_validation_samples, value_rows, value_validation_rows = _load_value_partitions(
        value_datasets, validation_seeds, prepared_inputs=value_inputs, torch=torch,
    )
    random.Random(args.seed).shuffle(value_samples)
    data_split = {
        "train_seeds": _deal_seeds(train_samples),
        "validation_seeds": sorted(validation_seeds),
        "comparison_train_seeds": _deal_seeds(comparison_samples),
        "comparison_validation_rows_excluded": comparison_rows - len(comparison_samples),
        "value_train_seeds": _deal_seeds(value_samples),
        "value_validation_rows_excluded": value_validation_rows,
    }
    supervision = {
        "multi_action_train_rows": sum("winning_alternatives" in sample for sample in train_samples),
        "multi_action_validation_rows": sum("winning_alternatives" in sample for sample in validation_samples),
    }
    if supervision_inputs is not None:
        train_samples = [supervision_inputs[id(sample)] for sample in train_samples]
        validation_samples = [supervision_inputs[id(sample)] for sample in validation_samples]
    if comparison_inputs is not None:
        comparison_samples = comparison_inputs

    model = learned_policy.create_model(hidden_size=hidden_size, torch=torch).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_loss = 0.0
    train_accuracy = 0.0
    progress_loss = 0.0
    comparison_loss = 0.0
    comparison_accuracy = 0.0
    value_loss = 0.0
    for epoch in range(args.epochs):
        random.Random(args.seed + epoch).shuffle(train_samples)
        if comparison_samples:
            random.Random(args.seed + epoch).shuffle(comparison_samples)
        train_loss, train_accuracy, progress_loss, value_loss = _run_epoch(
            model,
            train_samples,
            optimizer,
            device,
            torch,
            batch_size=batch_size,
            progress_loss_weight=progress_loss_weight,
            comparison_samples=comparison_samples,
            comparison_loss_weight=comparison_loss_weight,
            value_samples=value_samples,
            value_loss_weight=value_loss_weight,
            value_offset=epoch * len(train_samples),
            winning_set_loss_weight=winning_set_loss_weight,
            value_inputs=value_inputs,
        )

    value_draws_per_epoch = len(train_samples) if value_samples and value_loss_weight > 0 else 0
    value_sampling = {
        "value_rows": value_rows,
        "value_samples": len(value_samples),
        "value_draws_per_epoch": value_draws_per_epoch,
        "value_draws": args.epochs * value_draws_per_epoch,
        "value_unique_states_seen": min(len(value_samples), args.epochs * value_draws_per_epoch),
    }
    validation_accuracy = _evaluate(model, validation_samples, device, torch) if validation_samples else 0.0
    value_validation = _evaluate_value_validation(
        model, value_samples, value_validation_samples, device, torch, value_inputs=value_inputs,
    )
    if comparison_samples:
        comparison_loss, comparison_accuracy = _evaluate_comparison_samples(model, comparison_samples, device, torch)

    metadata = learned_policy.base_metadata(
        seed=args.seed,
        hidden_size=hidden_size,
        progress_loss_weight=progress_loss_weight,
        training_args={
            "epochs": args.epochs,
            "batch_size": batch_size,
            "hidden_size": hidden_size,
            "lr": args.lr,
            "progress_loss_weight": progress_loss_weight,
            "winning_set_loss_weight": winning_set_loss_weight,
            "comparison_dataset": None if not comparison_datasets else str(comparison_datasets[0]),
            "comparison_datasets": [str(path) for path in comparison_datasets],
            "comparison_loss_weight": comparison_loss_weight,
            "comparison_targets": list(COMPARISON_TARGETS),
            "value_dataset": None if not value_datasets else str(value_datasets[0]),
            "value_datasets": [str(path) for path in value_datasets],
            "value_loss_weight": value_loss_weight,
            "validation_split": args.validation_split,
            "device": str(device),
            "batch_accumulation": True,
        },
    )
    metadata["comparison_loss_weight"] = comparison_loss_weight
    metadata["comparison_targets"] = list(COMPARISON_TARGETS)
    metadata["comparison_datasets"] = [str(path) for path in comparison_datasets]
    metadata["value_datasets"] = [str(path) for path in value_datasets]
    metadata["value_loss_weight"] = value_loss_weight
    metadata["value_targets"] = list(VALUE_TARGETS)
    metadata["data_split"] = data_split
    metadata["value_sampling"] = value_sampling
    metadata["value_validation"] = value_validation
    metadata["supervision"] = supervision
    if validation_seed_file is not None:
        metadata["training_args"]["validation_seed_file"] = str(validation_seed_file)
    if matched_inputs is not None:
        metadata["matched_training_inputs"] = {
            "manifest": str(manifest_path), "manifest_sha256": matched_inputs.manifest_sha256,
            "arm": matched_inputs.arm, "supervision_sha256": supervision_checksum,
            "comparison_sha256": comparison_checksum,
        }
    learned_policy.save_model(args.output, model, metadata)

    summary = {
        "samples": len(samples),
        "model_type": metadata["model_type"],
        "train_samples": len(train_samples),
        "validation_samples": len(validation_samples),
        "epochs": args.epochs,
        "batch_size": batch_size,
        "hidden_size": hidden_size,
        "lr": args.lr,
        "device": str(device),
        "train_loss": train_loss,
        "progress_loss": progress_loss,
        "progress_loss_weight": progress_loss_weight,
        "winning_set_loss_weight": winning_set_loss_weight,
        "comparison_datasets": len(comparison_datasets),
        "comparison_samples": len(comparison_samples),
        "comparison_loss": comparison_loss,
        "comparison_accuracy": comparison_accuracy,
        "comparison_loss_weight": comparison_loss_weight,
        "value_datasets": len(value_datasets),
        **value_sampling,
        "value_loss": value_loss,
        "value_loss_weight": value_loss_weight,
        "value_validation": value_validation,
        "data_split": data_split,
        "supervision": supervision,
        "train_accuracy": train_accuracy,
        "validation_accuracy": validation_accuracy,
        "model_path": str(args.output),
    }
    if matched_inputs is not None:
        summary["matched_training_inputs"] = metadata["matched_training_inputs"]
    if validation_seed_file is not None:
        summary["validation_seed_file"] = str(validation_seed_file)
    return summary


def _run_epoch(
    model,
    samples,
    optimizer,
    device,
    torch,
    batch_size=1,
    progress_loss_weight=0.0,
    comparison_samples=None,
    comparison_loss_weight=0.0,
    value_samples=None,
    value_loss_weight=0.0,
    value_offset=0,
    winning_set_loss_weight=DEFAULT_WINNING_SET_LOSS_WEIGHT,
    value_inputs=None,
):
    model.train()
    total_loss = 0.0
    total_progress_loss = 0.0
    progress_count = 0
    total_value_loss = 0.0
    value_count = 0
    correct = 0
    batch_size = max(1, int(batch_size))
    optimizer.zero_grad()
    pending_losses = []

    for sample_index, sample in enumerate(samples, start=1):
        loss, predicted, targets, progress_loss = _sample_loss(
            model,
            sample,
            device,
            torch,
            progress_loss_weight=progress_loss_weight,
            winning_set_loss_weight=winning_set_loss_weight,
        )
        if comparison_samples and comparison_loss_weight > 0:
            pair = comparison_samples[(sample_index - 1) % len(comparison_samples)]
            pair_loss, _ = _comparison_loss(model, pair, device, torch)
            loss = loss + comparison_loss_weight * pair_loss
        if value_samples and value_loss_weight > 0:
            value_sample = value_samples[(value_offset + sample_index - 1) % len(value_samples)]
            model_input = value_inputs.get(id(value_sample)) if value_inputs is not None else None
            sample_value_loss = _value_loss(model, value_sample, device, torch, model_input=model_input)
            loss = loss + value_loss_weight * sample_value_loss
            total_value_loss += float(sample_value_loss.detach().cpu())
            value_count += 1
        pending_losses.append(loss)
        total_loss += float(loss.detach().cpu())
        if progress_loss is not None:
            total_progress_loss += progress_loss
            progress_count += 1
        correct += int(predicted in targets)

        if len(pending_losses) >= batch_size or sample_index == len(samples):
            batch_loss = torch.stack(pending_losses).mean()
            batch_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            pending_losses = []
    average_progress_loss = total_progress_loss / progress_count if progress_count else 0.0
    average_value_loss = total_value_loss / value_count if value_count else 0.0
    return total_loss / len(samples), correct / len(samples), average_progress_loss, average_value_loss


def _evaluate(model, samples, device, torch) -> float:
    if not samples:
        return 0.0
    model.eval()
    correct = 0
    with torch.no_grad():
        for sample in samples:
            _, predicted, targets, _ = _sample_loss(model, sample, device, torch, compute_loss=False)
            correct += int(predicted in targets)
    return correct / len(samples)


def _evaluate_comparison_samples(model, samples, device, torch) -> tuple[float, float]:
    if not samples:
        return 0.0, 0.0
    model.eval()
    total_loss = 0.0
    correct = 0
    with torch.no_grad():
        for sample in samples:
            loss, is_correct = _comparison_loss(model, sample, device, torch)
            total_loss += float(loss.detach().cpu())
            correct += int(is_correct)
    return total_loss / len(samples), correct / len(samples)


def _sample_loss(
    model, sample, device, torch, compute_loss=True, progress_loss_weight=0.0, *,
    winning_set_loss_weight=DEFAULT_WINNING_SET_LOSS_WEIGHT,
):
    if isinstance(sample, _PreparedSupervision):
        model_input = learned_policy.candidate_model_input_from_tensors(
            sample.state_features, sample.move_features, torch=torch,
        )
        action_index, targets = sample.action_index, sample.targets
        sample = sample.sample
    else:
        state_features, move_features, action_index = features_from_sample(sample)
        targets = winning_action_indices(sample)
        model_input = learned_policy.candidate_model_input(state_features, move_features, device=device, torch=torch)
    outputs = model(model_input)
    action_scores = learned_policy.action_scores_from_output(outputs).view(1, -1)
    predicted = int(action_scores.argmax(dim=1).item())
    progress_loss = _progress_loss(outputs, sample, action_index, device, torch)
    if compute_loss:
        loss = _action_supervision_loss(action_scores, targets, winning_set_loss_weight, torch)
        if progress_loss is not None and progress_loss_weight > 0:
            loss = loss + progress_loss_weight * progress_loss
    else:
        loss = torch.tensor(0.0, device=device)
    progress_loss_value = None if progress_loss is None else float(progress_loss.detach().cpu())
    return loss, predicted, targets, progress_loss_value


def _action_supervision_loss(scores, targets, set_weight, torch):
    use_set = len(targets) > 1 and set_weight > 0
    if use_set:
        winning_scores = scores[:, list(targets)]
        set_loss = (torch.logsumexp(scores, dim=1) - torch.logsumexp(winning_scores, dim=1)).mean()
        if set_weight == 1:
            return set_loss

    reference = torch.tensor([targets[0]], dtype=torch.long, device=scores.device)
    reference_loss = torch.nn.functional.cross_entropy(scores, reference)
    if not use_set:
        return reference_loss
    return (1 - set_weight) * reference_loss + set_weight * set_loss


def _comparison_loss(model, pair, device, torch):
    model_input = pair if torch.is_tensor(pair) else _comparison_model_input(comparison_features_from_pair(pair), device, torch)
    outputs = model(model_input)
    action_scores = learned_policy.action_scores_from_output(outputs)
    score_diff = action_scores[0] - action_scores[1]
    target = torch.ones((), dtype=torch.float32, device=device)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(score_diff, target)
    return loss, bool(score_diff.detach().cpu().item() > 0)


def _comparison_model_input(features, device, torch):
    state_features, preferred_features, rejected_features = features
    return learned_policy.candidate_model_input(
        state_features, [preferred_features, rejected_features], device=device, torch=torch,
    )


def comparison_features_from_pair(pair):
    state_features, move_features = features_from_state_and_moves(
        pair["state"],
        [pair["preferred_action"], pair["rejected_action"]],
    )
    return state_features, move_features[0], move_features[1]


def _value_loss(model, sample, device, torch, *, model_input=None):
    if model_input is None:
        state_features, move_features = value_features_from_sample(sample)
        model_input = torch.tensor(state_features + move_features, dtype=torch.float32, device=device)
    outputs = model(model_input.unsqueeze(0))
    value_scores = learned_policy.state_value_scores_from_output(outputs)
    if value_scores is None:
        raise ValueError("model has no value output")
    target = torch.tensor([sample["state_value"]], dtype=torch.float32, device=device)
    return torch.nn.functional.mse_loss(value_scores.view(1), target)


def _evaluate_value_validation(model, train_samples, validation_samples, device, torch, *, value_inputs=None):
    metrics = {
        "states": len(validation_samples),
        "rmse": None,
        "train_mean_rmse": None,
        "foundation_count_rmse": None,
    }
    if not validation_samples:
        return metrics

    targets = [sample["state_value"] for sample in validation_samples]

    def rmse(predictions):
        return math.sqrt(mean((prediction - target) ** 2 for prediction, target in zip(predictions, targets)))

    predictions = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(validation_samples), 256):
            batch = validation_samples[start : start + 256]
            if value_inputs:
                inputs = torch.stack([value_inputs[id(sample)] for sample in batch])
            else:
                features = [state + move for state, move in map(value_features_from_sample, batch)]
                inputs = torch.tensor(features, dtype=torch.float32, device=device)
            predictions.extend(learned_policy.state_value_scores_from_output(model(inputs)).tolist())
    metrics["rmse"] = rmse(predictions)

    if train_samples:
        train_targets = [sample["state_value"] for sample in train_samples]
        train_counts = [_foundation_count(sample) for sample in train_samples]
        target_mean, count_mean = mean(train_targets), mean(train_counts)
        count_variance = math.fsum((count - count_mean) ** 2 for count in train_counts)
        covariance = math.fsum(
            (count - count_mean) * (target - target_mean) for count, target in zip(train_counts, train_targets)
        )
        slope = covariance / count_variance if count_variance else 0.0
        metrics["train_mean_rmse"] = rmse([target_mean] * len(targets))
        metrics["foundation_count_rmse"] = rmse(
            target_mean + slope * (_foundation_count(sample) - count_mean) for sample in validation_samples
        )
    return metrics


def _foundation_count(sample):
    home = sample["state"]["home_cells"]
    return sum(len(home[suit]) for suit in SUITS)


def _progress_loss(outputs, sample, action_index, device, torch):
    target_value = _progress_target(sample)
    if target_value is None:
        return None
    progress_scores = learned_policy.progress_scores_from_output(outputs)
    if progress_scores is None:
        return None
    predicted_value = progress_scores[action_index].view(1)
    target = torch.tensor([target_value], dtype=torch.float32, device=device)
    return torch.nn.functional.mse_loss(predicted_value, target)


def _progress_target(sample):
    progress = sample.get("progress")
    if not isinstance(progress, dict):
        return None
    remaining_after = progress.get("remaining_moves_after")
    remaining = progress.get("remaining_moves", sample.get("remaining_moves"))
    if remaining_after is None or remaining is None:
        return None
    path_length = int(sample.get("step_index", 0)) + max(int(remaining), 0)
    if path_length <= 0:
        return 0.0
    value = 1.0 - max(int(remaining_after), 0) / path_length
    return min(max(value, 0.0), 1.0)


def _set_seed(seed: int, torch) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def add_validation_arguments(parser):
    validation = parser.add_mutually_exclusive_group()
    validation.add_argument("--validation-split", type=float, default=0.2)
    validation.add_argument("--validation-seed-file", type=Path, help="Use an exact list of validation deal seeds.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a minimal imitation policy on FreeCell JSONL samples.")
    data_source = parser.add_mutually_exclusive_group(required=True)
    data_source.add_argument("--dataset")
    data_source.add_argument("--matched-manifest", type=Path, help="Use and verify a matched training dataset manifest.")
    parser.add_argument("--matched-arm", choices=tuple(SUPERVISION_FILES))
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of samples to accumulate before each optimizer step.",
    )
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden-size", type=int, default=learned_policy.DEFAULT_HIDDEN_SIZE)
    parser.add_argument("--progress-loss-weight", type=float, default=learned_policy.DEFAULT_PROGRESS_LOSS_WEIGHT)
    parser.add_argument(
        "--winning-set-loss-weight", type=float, default=DEFAULT_WINNING_SET_LOSS_WEIGHT,
        help="Weight from 0 to 1 for the winning-set loss on multi-action rows. The remaining weight uses the reference action.",
    )
    parser.add_argument("--comparison-dataset", action="append")
    parser.add_argument("--comparison-loss-weight", type=float, default=0.0)
    parser.add_argument("--value-dataset", action="append")
    parser.add_argument("--value-loss-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    add_validation_arguments(parser)
    args = parser.parse_args(argv)
    if (args.matched_manifest is None) != (args.matched_arm is None):
        parser.error("--matched-manifest and --matched-arm must be supplied together")
    if args.matched_manifest is not None and args.comparison_dataset is not None:
        parser.error("--matched-manifest already specifies the shared comparison dataset")
    if args.validation_seed_file is not None:
        args.validation_split = None
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.dataset is not None and not Path(args.dataset).exists():
        print(f"dataset does not exist: {args.dataset}", file=sys.stderr)
        return 1
    if args.epochs < 1:
        print("epochs must be >= 1", file=sys.stderr)
        return 1
    if args.batch_size < 1:
        print("batch-size must be >= 1", file=sys.stderr)
        return 1
    if args.hidden_size < 1:
        print("hidden-size must be >= 1", file=sys.stderr)
        return 1
    if args.progress_loss_weight < 0:
        print("progress-loss-weight must be >= 0", file=sys.stderr)
        return 1
    if args.comparison_loss_weight < 0:
        print("comparison-loss-weight must be >= 0", file=sys.stderr)
        return 1
    if args.value_loss_weight < 0:
        print("value-loss-weight must be >= 0", file=sys.stderr)
        return 1
    for comparison_dataset in comparison_dataset_paths(args.comparison_dataset):
        if not Path(comparison_dataset).exists():
            print(f"comparison dataset does not exist: {comparison_dataset}", file=sys.stderr)
            return 1
    for value_dataset in comparison_dataset_paths(args.value_dataset):
        if not Path(value_dataset).exists():
            print(f"value dataset does not exist: {value_dataset}", file=sys.stderr)
            return 1

    try:
        summary = train(args)
    except (ModuleNotFoundError, ValueError, OSError, RuntimeError) as exc:
        print(f"failed to train policy: {exc}", file=sys.stderr)
        return 1

    for key in (
        "samples",
        "model_type",
        "train_samples",
        "validation_samples",
        "epochs",
        "batch_size",
        "hidden_size",
        "lr",
        "device",
        "train_loss",
        "progress_loss",
        "progress_loss_weight",
        "winning_set_loss_weight",
        "comparison_datasets",
        "comparison_samples",
        "comparison_loss",
        "comparison_accuracy",
        "comparison_loss_weight",
        "value_datasets",
        "value_rows",
        "value_samples",
        "value_draws_per_epoch",
        "value_draws",
        "value_unique_states_seen",
        "value_loss",
        "value_loss_weight",
        "value_validation",
        "data_split",
        "supervision",
        "train_accuracy",
        "validation_accuracy",
        "model_path",
    ):
        value = summary[key]
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")
    if "matched_training_inputs" in summary:
        print(f"matched_training_inputs: {summary['matched_training_inputs']}")
    if "validation_seed_file" in summary:
        print(f"validation_seed_file: {summary['validation_seed_file']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
