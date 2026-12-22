"""Common native simulator, planner and scoring interface for JEPA-TTT v2."""

import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("JEPA_TTT_ROOT", str(ROOT))
os.environ.setdefault("CUBE_MODELS", str(ROOT / "experiments" / "cube" / "models"))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

SHIFTS = {
    "two": ("grid", "wave"),
    "pusht": ("action", "contact"),
    "reacher": ("joint-phase", "harmonic"),
    "cube": ("quadratic", "delayed"),
}


class Room:
    def __init__(self, seed, shift):
        from common import grid_action, wave_action, make_eval_env, score

        self.f = {"grid": grid_action, "wave": wave_action, "original": None}[shift]
        self.env = make_eval_env(seed)
        self._score = score

    def render(self):
        return self.env.render()

    def step(self, cmd):
        a = cmd if self.f is None else self.f(cmd, self.env.agent_position.numpy())
        _, _, hit, _, info = self.env.step(a)
        return float(self._score(info["state"])), bool(hit)

    def close(self):
        self.env.close()


class Task:
    def __init__(self, key, bound_rotated_target=False):
        self.bound_rotated_target = bound_rotated_target
        if bound_rotated_target and key != "pusht":
            raise ValueError("The post-rotation bound applies only to PushT")
        if key not in SHIFTS:
            raise ValueError(key)
        self.key = key
        self.horizon = 300 if key == "pusht" else 50
        self.peak = key == "pusht"
        self.dim = 3 if key == "cube" else 2
        if key != "two":
            from benchmark import load_adapter

            file = "online_adapter.py" if key == "reacher" else "adapter.py"
            self.adapter = load_adapter(ROOT / "experiments" / key / file)

    def env(self, seed, shift):
        if shift not in ("original", *SHIFTS[self.key]):
            raise ValueError((self.key, shift))
        if self.key == "two":
            return Room(seed, shift)
        env = self.adapter.make_env(seed, shift)
        if self.bound_rotated_target:
            if shift != "action":
                raise ValueError("Use the action shift for the bounded diagnostic")
            # Diagnostic intervention only. Equation (6) alone can send the
            # kinematic body far beyond the walls in this simulator version.
            native = env.target
            env.target = lambda a: np.clip(native(a), 0.0, float(env.base.window_size))
        return env

    def planner(self):
        if self.key == "two":
            from experiment import get_planner

            planner = get_planner("scratch")
        else:
            planner = self.adapter.load_planner()
        planner.model.eval().requires_grad_(False)
        planner.head.eval().requires_grad_(False)
        assert planner.action_dim == self.dim
        return planner

    def result(self, seed, values, hits):
        return dict(
            seed=int(seed),
            score=float(max(values) if self.peak else values[-1]),
            terminal_score=float(values[-1]),
            peak_score=float(max(values)),
            success=bool(any(hits)),
            steps=len(values),
        )


def evaluate_rows(rows):
    return dict(
        mean=float(np.mean([r["score"] for r in rows])),
        success_rate=float(np.mean([r["success"] for r in rows])),
        episodes=rows,
    )


def write_json(path, data):
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)
