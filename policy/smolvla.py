"""v0 pipeline check: LeRobot SmolVLA (lerobot 0.7.0) behind the Reality Check contract v0 Policy class.

This submission only exercises the submission pipeline (load, warmup, /act latency, memory). The
checkpoint is the organizers' public mock (lucaslim/rc-mock-smolvla-ft, Apache-2.0), whose weights are
identical to lerobot/smolvla_base. It is not trained for this robot, so it is not expected to score.

Weights layout under /weights (RC_WEIGHTS_DIR):
    config.json, model.safetensors, policy_{pre,post}processor*     the SmolVLA checkpoint
    hub-cache/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/  the VLM backbone and tokenizer that
                                                                    SmolVLA loads by hub id, as an offline
                                                                    hub cache (HF_HUB_CACHE points here)
"""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any

VLM_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def _weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def _use_bundled_hub_cache(weights: Path) -> None:
    # Fallback only: load() also passes the backbone and tokenizer as local paths. huggingface_hub and
    # transformers read HF_HUB_CACHE at import time, so set it as early as possible.
    if (weights / "hub-cache").is_dir():
        os.environ["HF_HUB_CACHE"] = str(weights / "hub-cache")


_use_bundled_hub_cache(_weights_dir())
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from rc_sdk.contract import CAMERA_VIEWS, MAX_JOINT_DELTA  # noqa: E402
from rc_sdk.policy import Policy  # noqa: E402

# Camera slots named by the checkpoint config (input_features), filled in CAMERA_VIEWS order.
CAMERA_KEYS = (
    "observation.images.camera1",
    "observation.images.camera2",
    "observation.images.camera3",
)
FRAME_CHW = (3, 360, 640)
STATE_DIM = 6
# The mock checkpoint emits 6 numbers (no gripper channel); hold the gripper open.
DEFAULT_GRIPPER = 1.0


def _log(message: str) -> None:
    print(f"[rc-v0] {message}", flush=True)


def _vlm_snapshot(weights: Path) -> Path:
    """The bundled SmolVLM2 snapshot folder (config, weights, tokenizer, processor) inside the hub cache."""
    repo = weights / "hub-cache" / ("models--" + VLM_REPO.replace("/", "--"))
    ref = repo / "refs" / "main"
    if ref.is_file():
        folder = repo / "snapshots" / ref.read_text().strip()
        if (folder / "config.json").is_file():
            return folder
    for folder in sorted((repo / "snapshots").glob("*")):
        if (folder / "config.json").is_file():
            return folder
    raise RuntimeError(f"bundled {VLM_REPO} snapshot missing under {repo}")


def _jpeg_chw(payload: Any) -> torch.Tensor:
    """Base64 JPEG -> float CHW in [0, 1]. A frame that will not decode becomes black, so act() still runs."""
    try:
        with Image.open(io.BytesIO(base64.b64decode(payload))) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))
    except Exception:
        return torch.zeros(FRAME_CHW, dtype=torch.float32)


def _state(obs: dict[str, Any]) -> torch.Tensor:
    proprio = obs.get("proprio") or {}
    values = [float(v) for v in list(proprio.get("joint_pos") or [])[:STATE_DIM]]
    values += [0.0] * (STATE_DIM - len(values))
    return torch.nan_to_num(torch.tensor(values, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _first_action_row(action: Any) -> torch.Tensor:
    if isinstance(action, dict):
        action = action["action"]
    if not isinstance(action, torch.Tensor):
        action = torch.as_tensor(action, dtype=torch.float32)
    vector = action.detach().to(dtype=torch.float32, device="cpu")
    while vector.ndim > 1:
        vector = vector[0]
    return torch.nan_to_num(vector.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)


def _clip(value: float, low: float, high: float) -> float:
    # Python floats, so the bound holds exactly (a float32 clamp can round past the engine's float64 limit).
    return min(high, max(low, float(value)))


def _joint_delta(vector: torch.Tensor) -> dict[str, Any]:
    numbers = vector.tolist() + [0.0] * max(0, 6 - vector.numel())
    gripper = _clip(numbers[6], 0.0, 1.0) if len(numbers) > 6 else DEFAULT_GRIPPER
    return {
        "type": "joint_delta",
        "values": [_clip(v, -MAX_JOINT_DELTA, MAX_JOINT_DELTA) for v in numbers[:6]],
        "gripper": gripper,
    }


class SmolVLAPolicy(Policy):
    """SmolVLA behind the Reality Check container contract."""

    def load(self) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as LeRobotSmolVLA

        weights = _weights_dir()
        if not (weights / "config.json").is_file():
            raise RuntimeError(f"SmolVLA checkpoint missing: {weights}/config.json")
        _use_bundled_hub_cache(weights)
        vlm = str(_vlm_snapshot(weights))
        started = time.monotonic()
        source = str(weights)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _log(f"loading SmolVLA from {source} on {device}; backbone and tokenizer from {vlm}")
        config = PreTrainedConfig.from_pretrained(source)
        config.device = device
        config.vlm_model_name = vlm  # was the hub id; the run is offline
        self.policy = LeRobotSmolVLA.from_pretrained(source, config=config)
        self.policy.eval()
        # The saved preprocessor tokenizes `task` into observation.language.tokens, which select_action reads.
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            pretrained_path=source,
            preprocessor_overrides={
                "device_processor": {"device": device},
                "tokenizer_processor": {"tokenizer_name": vlm},
            },
        )
        self.policy.reset()
        self._episode: Any = None
        self._memo: tuple[Any, Any, dict[str, Any]] | None = None
        self._calls = 0
        _log(f"loaded in {time.monotonic() - started:.1f}s")

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        episode_id = obs.get("episode_id")
        step = obs.get("step")
        # The same (episode_id, step) must give the same action.
        if self._memo is not None and self._memo[0] == episode_id and self._memo[1] == step:
            return self._memo[2]
        if episode_id != self._episode or step == 0:
            self._episode = episode_id
            self.policy.reset()

        started = time.monotonic()
        images = obs.get("images") or {}
        # The goal views (pictures of the finished scene) are not used by this checkpoint.
        frame: dict[str, Any] = {
            "observation.state": _state(obs),
            "task": obs.get("instruction") or "move the arm",
        }
        for key, view in zip(CAMERA_KEYS, CAMERA_VIEWS):
            frame[key] = _jpeg_chw(images.get(view))
        batch = self.preprocess(frame)
        with torch.inference_mode():
            action = self.postprocess(self.policy.select_action(batch))
        out = _joint_delta(_first_action_row(action))
        self._memo = (episode_id, step, out)

        self._calls += 1
        if self._calls <= 3 or step % 200 == 0:
            _log(f"task={obs.get('task_id')} step={step} act_ms={1000 * (time.monotonic() - started):.0f}")
        return out
