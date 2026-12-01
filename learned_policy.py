from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from artifact_integrity import atomic_output
from dataset_builder import state_to_dict
from game_model import Move
from policy_features import (
    CARDS,
    FEATURE_VERSION,
    MOVE_FEATURE_SIZE,
    STATE_FEATURE_SIZE,
    STATE_REMAINING_MOVES_IDX,
    SUITS,
    column_card_locations,
    column_structure_features,
    features_from_state_and_moves,
)
from trace_io import move_to_dict


MODEL_TYPE = "candidate_mlp_v4"
INDEPENDENT_VALUE_MODEL_TYPE = "candidate_mlp_v3"
LEGACY_MODEL_TYPE = "candidate_mlp_v2"
SUPPORTED_MODEL_TYPES = (MODEL_TYPE, INDEPENDENT_VALUE_MODEL_TYPE, LEGACY_MODEL_TYPE)
DEFAULT_HIDDEN_SIZE = 64
DEFAULT_PROGRESS_LOSS_WEIGHT = 0.1
AUXILIARY_TARGETS = ("progress_value", "solver_outcome_state_value")


@dataclass
class ModelBundle:
    model: object
    metadata: dict
    device: object


def load_model(path, device=None) -> ModelBundle:
    torch = _import_torch()
    resolved_device = resolve_device(device, torch=torch)
    checkpoint = _torch_load(path, resolved_device, torch=torch)
    metadata = checkpoint["metadata"]
    _validate_metadata(metadata)

    model = create_model(
        hidden_size=metadata.get("hidden_size", DEFAULT_HIDDEN_SIZE),
        torch=torch,
        model_type=metadata["model_type"],
    ).to(resolved_device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return ModelBundle(model=model, metadata=metadata, device=resolved_device)


def load_checkpoint(path, device=None, *, expected_sha256=None) -> tuple[ModelBundle, str]:
    path = Path(path)
    payload = path.read_bytes()
    checksum = sha256(payload).hexdigest()
    if expected_sha256 is not None and checksum != expected_sha256:
        raise ValueError(f"checkpoint SHA-256 mismatch for {path}")
    return load_model(BytesIO(payload), device=device), checksum


def save_model(path, model, metadata: dict) -> None:
    torch = _import_torch()
    with atomic_output(path) as handle:
        torch.save({"metadata": metadata, "model_state": model.state_dict()}, handle)


def create_model_bundle(seed=None, device=None, hidden_size=DEFAULT_HIDDEN_SIZE) -> ModelBundle:
    torch = _import_torch()
    resolved_device = resolve_device(device, torch=torch)
    if seed is not None:
        torch.manual_seed(seed)
    metadata = base_metadata(seed=seed, hidden_size=hidden_size, training_args={})
    model = create_model(hidden_size=hidden_size, torch=torch).to(resolved_device)
    model.eval()
    return ModelBundle(model=model, metadata=metadata, device=resolved_device)


def create_model(hidden_size=DEFAULT_HIDDEN_SIZE, torch=None, model_type=MODEL_TYPE):
    if torch is None:
        torch = _import_torch()
    input_size = STATE_FEATURE_SIZE + MOVE_FEATURE_SIZE
    if model_type == LEGACY_MODEL_TYPE:
        return torch.nn.Sequential(
            torch.nn.Linear(input_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, 2),
        )
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(f"unsupported model type: {model_type}")

    class IndependentValueModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.action_progress = torch.nn.Sequential(
                torch.nn.Linear(input_size, hidden_size),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_size, 2),
            )
            self.state_value = torch.nn.Sequential(
                torch.nn.Linear(STATE_FEATURE_SIZE, hidden_size),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_size, 1),
            )

        def forward(self, inputs):
            action_progress = self.action_progress(inputs)
            state_value = self.state_value(inputs[:, :STATE_FEATURE_SIZE])
            return torch.cat((action_progress, state_value), dim=1)

    if model_type == INDEPENDENT_VALUE_MODEL_TYPE:
        return IndependentValueModel()

    class SharedValueModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.state_encoder = torch.nn.Sequential(
                torch.nn.Linear(STATE_FEATURE_SIZE, hidden_size),
                torch.nn.ReLU(),
            )
            self.action_progress = torch.nn.Sequential(
                torch.nn.Linear(hidden_size + MOVE_FEATURE_SIZE, hidden_size),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_size, 2),
            )
            self.state_value = torch.nn.Linear(hidden_size, 1)

        def forward(self, inputs):
            state_inputs = inputs[:, :STATE_FEATURE_SIZE].clone()
            # Remaining steps in a solved trace are unavailable during live play.
            state_inputs[:, STATE_REMAINING_MOVES_IDX] = 0
            state_encoding = self.state_encoder(state_inputs)
            action_inputs = torch.cat((state_encoding, inputs[:, STATE_FEATURE_SIZE:]), dim=1)
            return torch.cat((self.action_progress(action_inputs), self.state_value(state_encoding)), dim=1)

    return SharedValueModel()


def base_metadata(
    seed=None,
    hidden_size=DEFAULT_HIDDEN_SIZE,
    training_args=None,
    progress_loss_weight=DEFAULT_PROGRESS_LOSS_WEIGHT,
    model_type=MODEL_TYPE,
) -> dict:
    return {
        "feature_version": FEATURE_VERSION,
        "state_feature_size": STATE_FEATURE_SIZE,
        "move_feature_size": MOVE_FEATURE_SIZE,
        "model_type": model_type,
        "hidden_size": hidden_size,
        "auxiliary_targets": ["progress_value"] if model_type == LEGACY_MODEL_TYPE else list(AUXILIARY_TARGETS),
        "progress_loss_weight": progress_loss_weight,
        "seed": seed,
        "training_args": training_args or {},
    }


def candidate_model_input(state_features, move_features, *, device, torch):
    state = torch.tensor(state_features, dtype=torch.float32, device=device)
    moves = torch.tensor(move_features, dtype=torch.float32, device=device)
    return candidate_model_input_from_tensors(state, moves, torch=torch)


def candidate_model_input_from_tensors(state, moves, *, torch):
    state_batch = state.unsqueeze(0).expand(len(moves), -1)
    return torch.cat((state_batch, moves), dim=1)


def score_legal_moves(
    game, model_bundle: ModelBundle, device=None, *, legal_moves: list[Move] | None = None,
) -> list[tuple[Move, float]]:
    return prepare_legal_move_scorer(model_bundle, device)(game, legal_moves)


def prepare_legal_move_scorer(model_bundle: ModelBundle, device=None, *, reuse_prepared_model=False):
    """Prepare a scorer that can reuse the game's exact positional key."""
    score_candidates = prepare_candidate_scorer(model_bundle, device, reuse_prepared_model=reuse_prepared_model)
    encoded_cards = None

    @lru_cache(maxsize=2048)
    def decode_column(key):
        column = tuple(encoded_cards[card] for card in key)
        return column, column_structure_features(column), column_card_locations(key)

    def score(game, legal_moves: list[Move] | None = None, *, state_key=None) -> list[tuple[Move, float]]:
        nonlocal encoded_cards
        if legal_moves is None:
            legal_moves = game.generate_legal_moves()
        if not legal_moves:
            return []

        if state_key is None:
            state = state_to_dict(game)
            column_structure = None
            column_locations = None
        else:
            if encoded_cards is None:
                encoded_cards = {card: {"suit": card[0], "value": card[1]} for card in CARDS}
            state, column_structure, column_locations = _state_from_key(state_key, encoded_cards, decode_column)
        legal_move_dicts = [move_to_dict(move) for move in legal_moves]
        state_features, move_features = features_from_state_and_moves(
            state, legal_move_dicts, column_structure=column_structure, column_locations=column_locations,
        )
        return list(zip(legal_moves, score_candidates(state_features, move_features)))

    return score


def _state_from_key(state_key, encoded_cards, decode_column):
    columns, free_cells, home_cells = state_key
    decoded_columns = [decode_column(column) for column in columns]
    state = {
        "columns": [column for column, _, _ in decoded_columns],
        "free_cells": [None if card is None else encoded_cards[card] for card in free_cells],
        "home_cells": {suit: [encoded_cards[card] for card in pile] for suit, pile in zip(SUITS, home_cells)},
    }
    return state, [structure for _, structure, _ in decoded_columns], [locations for _, _, locations in decoded_columns]


def prepare_candidate_scorer(model_bundle: ModelBundle, device=None, *, reuse_prepared_model=False):
    """Create a scorer, optionally leaving a preloaded evaluation model untouched."""
    torch = _import_torch()
    resolved_device = resolve_device(device, torch=torch) if device is not None else model_bundle.device
    if reuse_prepared_model and (resolved_device != model_bundle.device or model_bundle.model.training):
        raise ValueError("a shared scoring model must already be on the requested device in evaluation mode")
    model = model_bundle.model if reuse_prepared_model else None

    def score(state_features, move_features) -> list[float]:
        nonlocal model
        model_input = candidate_model_input(state_features, move_features, device=resolved_device, torch=torch)
        if model is None:
            model = model_bundle.model.to(resolved_device)
            model.eval()
        with torch.no_grad():
            outputs = model(model_input)
            scores = action_scores_from_output(outputs).view(-1).detach().cpu().tolist()
        return [float(score) for score in scores]

    return score


def action_scores_from_output(outputs):
    if outputs.dim() == 1:
        return outputs
    return outputs[:, 0]


def progress_scores_from_output(outputs):
    if outputs.dim() == 1:
        return None
    if outputs.size(-1) < 2:
        return None
    return outputs[:, 1]


def state_value_scores_from_output(outputs):
    if outputs.dim() == 1 or outputs.size(-1) < 3:
        return None
    return outputs[:, 2]


def choose_action(game, model_bundle: ModelBundle, device=None) -> Move:
    scored_moves = score_legal_moves(game, model_bundle, device=device)
    if not scored_moves:
        raise ValueError("game has no legal moves")
    return max(scored_moves, key=lambda item: item[1])[0]


def resolve_device(device=None, torch=None):
    if torch is None:
        torch = _import_torch()
    requested = "auto" if device is None else str(device)
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("cuda device requested but not available")
    if requested == "cpu" or requested == "cuda":
        return torch.device(requested)
    raise ValueError(f"unsupported device: {device}")


def _validate_metadata(metadata: dict) -> None:
    if metadata.get("feature_version") != FEATURE_VERSION:
        raise ValueError("model feature version does not match current features")
    if metadata.get("state_feature_size") != STATE_FEATURE_SIZE:
        raise ValueError("model state feature size does not match current features")
    if metadata.get("move_feature_size") != MOVE_FEATURE_SIZE:
        raise ValueError("model move feature size does not match current features")
    if metadata.get("model_type") not in SUPPORTED_MODEL_TYPES:
        raise ValueError(f"unsupported model type: {metadata.get('model_type')}")


def _torch_load(path, device, torch):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _import_torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyTorch is required for learned policy training/inference. "
            "Install optional dependencies from requirements-ml.txt."
        ) from exc
    return torch
