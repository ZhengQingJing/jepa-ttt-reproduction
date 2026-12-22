"""Audit archived and new v2 results using the Python standard library.

A completed short experiment and a paper-budget experiment have distinct
keys. Within a cell, the best checkpoint is chosen on the mean curve,
never independently for each seed. AUC integrates from episode zero.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from math import isclose, isfinite
from check_results import check_shift
from check_tworoombaselines import summarize
from summarize_benchmark import calculate

ROOT = Path(__file__).resolve().parents[1]
WORK = {
    "two": ("grid", "wave"),
    "reacher": ("joint-phase", "harmonic"),
    "cube": ("quadratic", "delayed"),
    "pusht": ("action", "contact"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(a, b):
    if not isclose(a, b, rel_tol=1e-7, abs_tol=1e-8):
        raise ValueError((a, b))


def series(t, rates):
    if len(t) == 1:
        return rates[0]
    assert t[0] == 0 and all(y > x for x, y in zip(t, t[1:]))
    return sum((b - a) * (x + y) / 2 for a, b, x, y in zip(t, t[1:], rates, rates[1:])) / t[-1]


def validate_eval(ev, n, task):
    rows = ev["episodes"]
    assert [r["seed"] for r in rows] == list(range(1000000, 1000000 + n))
    for r in rows:
        assert 0 <= r["score"] <= 1.000001
        assert 1 <= r["steps"] <= (300 if task == "pusht" else 50)
        close(r["score"], r["peak_score" if task == "pusht" else "terminal_score"])
    close(ev["mean"], mean(r["score"] for r in rows))
    close(ev["success_rate"], mean(float(r["success"]) for r in rows))


def point_file(task, shift, method, seed, t, s, h, updates):
    assert len(s) == len(h) == len(t)
    assert all(isfinite(v) and -0.000001 <= v <= 1.000001 for v in s)
    return dict(
        task=task,
        shift=shift,
        method=method,
        seed=seed,
        times=t,
        scores=s,
        hits=h,
        updates=updates,
    )


def original():
    out = []
    base = ROOT / "results"
    for task, shifts in WORK.items():
        for shift in shifts:
            if task == "two":
                root = base / ("two-room-" + shift)
                check_shift(root, shift)
                frozen = read(root / "frozen" / "frozen.json")[shift]
                key = "mean_end"
            else:
                root = base / "additional" / task / shift
                summary = calculate(root)
                frozen = read(root / "frozen.json")["evaluations"][shift]
                key = "mean"
                validate_eval(frozen, 100, task)
                for k in ("best", "auc", "final_mse"):
                    close(summary[k]["mean"], read(root / "comparison.json")[k]["mean"])
            out.append(
                point_file(
                    task, shift, "frozen", 0, [0], [frozen[key]], [frozen["success_rate"]], 0
                )
            )
            for seed in range(3):
                d = read(root / f"run{seed}" / "ttt.json")
                pts = d["checkpoints"]
                if task != "two":
                    for c in pts:
                        validate_eval(c["eval"], 100, task)
                close(pts[0]["eval"][key], frozen[key])
                out.append(
                    point_file(
                        task,
                        shift,
                        "dense-replay",
                        seed,
                        [c["episode"] for c in pts],
                        [c["eval"][key] for c in pts],
                        [c["eval"]["success_rate"] for c in pts],
                        pts[-1]["updates"],
                    )
                )
            if task != "two":
                continue
            for mode in ("sparse", "matched-sparse", "dense"):
                path = base / "additional" / "stream-controls" / shift / mode
                res = summarize(path, "stream")
                close(res["best"]["mean"], read(path / "comparison.json")["best"]["mean"])
                for seed in range(3):
                    d = read(path / f"run{seed}.json")
                    pts = d["checkpoints"]
                    out.append(
                        point_file(
                            task,
                            shift,
                            mode,
                            seed,
                            [c["episode"] for c in pts],
                            [c["eval"][key] for c in pts],
                            [c["eval"]["success_rate"] for c in pts],
                            pts[-1]["updates"],
                        )
                    )
            for mode in ("persistent", "reset"):
                path = base / "persistence" / shift / mode
                for seed in range(3):
                    d = read(path / f"run{seed}.json")
                    assert d["run"] == seed and d["arm"] == mode and d["batch"] == 8
                    pts = d["checkpoints"]
                    assert [c["updates"] for c in pts] == list(range(0, 2001, 200))
                    out.append(
                        point_file(
                            task,
                            shift,
                            mode,
                            seed,
                            [c["episode"] for c in pts],
                            [c[key] for c in pts],
                            [c["success_rate"] for c in pts],
                            pts[-1]["updates"],
                        )
                    )
            for name in ("trainable", "frozen"):
                path = base / "additional" / "episodic-baseline" / shift / name
                res = summarize(path, "episodic")
                for seed in range(3):
                    d = read(path / f"run{seed}.json")
                    rows = d["episodes"]
                    out.append(
                        point_file(
                            task,
                            shift,
                            "ada-" + name,
                            seed,
                            [100],
                            [res["episodic_score"]["per_run"][seed]],
                            [mean(r["success"] for r in rows)],
                            sum(r["updates"] for r in rows),
                        )
                    )
    return out


def new_trial(d):
    if "config" in d:
        c = d["config"]
        method = c.get("mode")
        if method is None and "source_steps" in c and "_Qs" in d["initial"]:
            method = "fowm"
        if method is None:
            raise ValueError("Unknown method")
        task, shift, seed = c["task"], c["shift"], c["seed"]
        assert d["complete"]
        count = d["episode"]
        n = c["eval_n"]
        adalocal = method in ("ada-trainable", "ada-frozen")
        assert len(d["online"]) == count
        assert count == c["ada_episodes" if adalocal else "episodes"]
        assert all(d["initial"][k] == v for k, v in d["final"].items() if k not in d["changed"])
        assert sorted(k for k, v in d["final"].items() if v != d["initial"][k]) == sorted(
            d["changed"]
        )
        if method != "fowm":
            assert d["initial"]["reward"] == d["final"]["reward"]
            if method not in ("full", "ada-trainable", "ada-retained"):
                for k in ("encoder", "projector"):
                    assert d["initial"][k] == d["final"][k]
        h = 300 if task == "pusht" else 50
        if adalocal:
            rows = d["online"]
            assert [r["seed"] for r in rows] == list(
                range(1000000 + 10000 * seed, 1000000 + 10000 * seed + count)
            )
            close(d["episodic"]["mean"], mean(r["score"] for r in rows))
            assert d["updates"] == sum((r["steps"] - int(r["success"])) // 5 for r in rows)
            return point_file(
                task,
                shift,
                method,
                seed,
                [count],
                [d["episodic"]["mean"]],
                [d["episodic"]["success_rate"]],
                d["updates"],
            )
        assert [r["seed"] for r in d["online"]] == list(
            range(4000001 + 100000 * seed, 4000001 + 100000 * seed + count)
        )
        assert all(r["steps"] == h for r in d["online"])
        if method == "sparse":
            expected = count * (h // 5 - 2) // 64
        elif method in ("reset", "persistent"):
            expected = count * ((h - 18) // 8)
        elif method == "ada-retained":
            expected = count * (h // 5)
        else:
            expected = count * (h - 18) // 64
        assert d["updates"] == expected
        assert d["updates"] == 0 or d["changed"]
        if method == "fowm":
            assert len(d["losses"]) == expected
        assert [c2["episode"] for c2 in d["checkpoints"]] == sorted(
            set(range(0, count, c["period"])) | {count}
        )
    else:
        task, shift, seed, method = d["task"], d["shift"], d["seed"], d["method"]
        assert method == "ppo-ttt" and d["epochs"] == 10 and d["batch_episodes"] == 10
        n = d["eval_n"]
        assert d["initial_sha"] != d["final_sha"]
        assert d["updates"] == d["episodes"] * (6 if task == "pusht" else 1)
    assert shift in (*WORK[task], "original") and 0 <= seed < 3
    pts = d["checkpoints"]
    for c in pts:
        validate_eval(c["eval"], n, task)
    return point_file(
        task,
        shift,
        method,
        seed,
        [c["episode"] for c in pts],
        [c["eval"]["mean"] for c in pts],
        [c["eval"]["success_rate"] for c in pts],
        d["updates"],
    )


def aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in ("task", "shift", "method"))].append(row)
    result = []
    for keys, group in sorted(grouped.items()):
        task, shift, method = keys
        group.sort(key=lambda x: x["seed"])
        assert len(group) == len(set(x["seed"] for x in group))
        times = group[0]["times"]
        assert all(r["times"] == times for r in group)

        def stats(v):
            v = list(v)
            return mean(v), stdev(v) if len(v) > 1 else None

        values = [mean(x) for x in zip(*(r["scores"] for r in group))]
        hits = [mean(x) for x in zip(*(r["hits"] for r in group))]
        k = max(range(1, len(times)), key=values.__getitem__) if len(times) > 1 else 0
        best, sd = stats(r["scores"][k] for r in group)
        auc, asd = stats(series(times, r["scores"]) for r in group)
        result.append(
            dict(
                task=task,
                shift=shift,
                method=method,
                n=len(group),
                seeds=",".join(str(r["seed"]) for r in group),
                episodes=times[-1],
                updates_mean=mean(r["updates"] for r in group),
                initial=values[0] if len(times) > 1 or method == "frozen" else None,
                best=best,
                best_sd=sd,
                best_episode=times[k] if len(times) > 1 else None,
                auc=auc,
                auc_sd=asd,
                final=values[-1],
                hit_final=hits[-1],
                peak_hit=max(hits),
                peak_hit_episode=times[hits.index(max(hits))] if len(times) > 1 else None,
            )
        )
    return result


def export(label, rows, out):
    if not rows:
        return
    records = aggregate(rows)
    out.mkdir(parents=True, exist_ok=True)
    with (out / (label + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    (out / (label + "-runs.json")).write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print(
        label,
        len(rows),
        "complete runs",
        len(records),
        "cells",
        sum(x["n"] == 3 for x in records),
        "three-run cells",
    )


def check_budget(key, data, inputs):
    """Guard against accidentally moving a pilot into the main tables."""
    if key in {"formal-ppo", "ppo-early", "ppo-fixed"}:
        assert data["method"] == "ppo-ttt"
        assert data["eval_n"] == 100
        assert data["source"]["sha"] == data["initial_sha"]
        assert [v["episode"] for v in data["checkpoints"]] == list(range(0, 501, 50))
        if key == "ppo-early":
            assert data["source"]["steps"] == 300000
            return
        task = data["task"]
        directory = "ppo-egl" if task == "cube" else "ppo"
        path = inputs / directory / task / "source" / "result.json"
        if not path.is_file():
            path = inputs / "source" / "ppo" / (task + ".json")
        source = read(path)
        assert source["task"] == task and source["method"] == "ppo"
        if key == "ppo-fixed":
            # Closest archived validation point to each paper-selected step.
            # 300-step PushT episodes give 1,298,700 in this validation grid.
            steps = {"two": 1500000, "pusht": 1298700, "cube": 1700000, "reacher": 1200000}
            chosen = next(c for c in source["checkpoints"] if c["steps"] == steps[task])
            assert chosen["sha"] == data["initial_sha"] and data["source"]["steps"] == steps[task]
            return
        selected = max(source["checkpoints"], key=lambda row: row["eval"]["mean"])
        assert selected["steps"] == data["source"]["steps"] == source["selected_step"]
        assert selected["sha"] == data["initial_sha"]
        if task != "pusht":
            assert source["steps"] == 2000000
        else:
            assert source["steps"] >= 10000000 or source["steps"] - selected["steps"] >= 1100000
        return
    c = data["config"]
    if key in ("formal", "formal-fowm", "bounded500"):
        assert [c[x] for x in ("samples", "elites", "iterations")] == [256, 32, 6]
        assert (c["episodes"], c["period"], c["eval_n"]) == (500, 50, 100)
        if key == "formal-fowm":
            assert c["source_steps"] == 25000 and c["mode"] == "fowm"
        else:
            assert c["ada_episodes"] == 100 and c["mode"] != "fowm"
    elif key in ("paired", "fowm-1k", "no-shift"):
        assert [c[x] for x in ("samples", "elites", "iterations")] == [32, 4, 3]
        assert (c["episodes"], c["period"], c["eval_n"]) == (16, 16, 8)
        if key == "fowm-1k":
            assert c["source_steps"] == 1000
        else:
            assert c["ada_episodes"] == 8
    elif key.startswith("pusht-paired/"):
        assert c["task"] == "pusht" and c["shift"] == "action"
        assert [c[x] for x in ("samples", "elites", "iterations")] == [32, 4, 3]
        assert (c["episodes"], c["period"], c["eval_n"]) == (100, 25, 32)
    assert (c["shift"] == "original") == (key == "no-shift")
    assert bool(c.get("bound_rotated_target")) == (key in ("pusht-paired/bounded", "bounded500"))
    if key == "bounded500":
        assert c["task"] == "pusht" and c["shift"] == "action" and c["mode"] == "dense-replay"


def main(args):
    reference = original()
    export("archive", reference, args.output)
    if args.inputs is None:
        return
    for key in args.suites:
        rows = []
        for f in sorted((args.inputs / key).rglob("result.json")):
            d = read(f)
            if d.get("method") == "ppo":
                continue
            if d.get("method") == "ppo-ttt" and d["episodes"] != 500:
                continue
            if not d.get("complete", True):
                continue
            try:
                check_budget(key, d, args.inputs)
                rows.append(new_trial(d))
            except Exception as exc:
                raise ValueError(f"Check {f}") from exc
        if key == "bounded500" and rows:
            # Compare only with archived raw runs that use the matching seeds.
            seeds = {r["seed"] for r in rows}
            for r in rows:
                r["method"] = "bounded"
            matched = [
                {**r, "method": "raw"}
                for r in reference
                if r["task"] == "pusht"
                and r["shift"] == "action"
                and r["method"] == "dense-replay"
                and r["seed"] in seeds
            ]
            assert len(rows) == len(matched)
            rows.extend(matched)
        export(key.replace("/", "-"), rows, args.output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--inputs", type=Path)
    ap.add_argument(
        "--suites",
        nargs="+",
        default=[
            "formal",
            "paired",
            "no-shift",
            "fowm-1k",
            "formal-fowm",
            "formal-ppo",
            "ppo-early",
            "ppo-fixed",
            "pusht-paired/bounded",
            "pusht-paired/raw",
            "bounded500",
        ],
    )
    main(ap.parse_args())
