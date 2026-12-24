"""Verify that the proposal generator, matched peers and shift controls saw identical plans."""

from pathlib import Path
import hashlib
import json
import csv
import numpy as np

from paired_intervals import interval_rng, mean_interval

ROOT = Path(__file__).resolve().parents[1]
SHIFTS = ("grid", "wave")
ROLES = ("frozen", "generator", "matched_peer", "other_shift", "other_shift_same_seed")


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def role(h, seed, name):
    if name == "frozen":
        return "frozen"
    shift, run = name.split("-run")
    if shift == h:
        return "generator" if int(run) == seed else "matched_peer"
    return "other_shift_same_seed" if int(run) == seed else "other_shift"


def one(inputs, h, seed):
    frozen = read(inputs / "rank/two" / h / f"run{seed}/ranking.json")
    swap = read(inputs / f"proposal-swap/{h}/run{seed}.json")
    cross = read(inputs / f"cross-selectors/{h}/run{seed}.json")
    assert (cross["task"], cross["shift"], cross["seed"]) == ("two", h, seed)
    assert cross["slot"] == swap["slot"] == 1
    assert len(cross["states"]) == len(frozen["states"]) == len(swap["states"]) == 32
    expected = {
        f"{s}-run{k}": read(ROOT / f"results/two-room-{s}/run{k}/ttt.json")["last_predictor_sha"]
        for s in SHIFTS
        for k in range(3)
    }
    assert cross["weights"] == expected and len(set(expected.values())) == 6
    out = []
    keep = [i for i in range(16) if i != 1]
    for st, change, ctrl in zip(frozen["states"], swap["states"], cross["states"]):
        assert st["seed"] == change["seed"] == ctrl["seed"]
        assert st["context_sha"] == change["context_sha"] == ctrl["context_sha"]
        assert (
            ctrl["proposal_sha"]
            == hashlib.sha256(np.asarray(change["proposal"], np.float32).tobytes()).hexdigest()
        )
        before = np.asarray(st["actual"])
        after = before.copy()
        after[1] = np.dot(change["scores"], 0.99 ** np.arange(1, 6))
        assert set(ctrl["predictions"]) == set(expected) | {"frozen"}
        for scorer, pred in ctrl["predictions"].items():
            a, b = (np.asarray(pred[k]) for k in ["before", "after"])
            assert a.shape == b.shape == (16,) and np.isfinite([a, b]).all()
            np.testing.assert_allclose(a[keep], b[keep], rtol=0, atol=1e-5)
            label = role(h, seed, scorer)
            if label in ("frozen", "generator"):
                ref = change["predictions"]["frozen" if label == "frozen" else "dense-replay"]
                np.testing.assert_allclose(a, ref["before"], rtol=0, atol=1e-5)
                np.testing.assert_allclose(b, ref["after"], rtol=0, atol=1e-5)
                assert a.argmax() == np.argmax(ref["before"]) and b.argmax() == np.argmax(
                    ref["after"]
                )
            consistent = a.copy()
            consistent[1] = b[1]
            assert consistent.argmax() == b.argmax()
            i, j = int(a.argmax()), int(b.argmax())
            rank = int(np.flatnonzero(np.argsort(-b, kind="stable") == 1)[0]) + 1
            out.append(
                dict(
                    shift=h,
                    proposer_seed=seed,
                    start=st["seed"],
                    scorer=scorer,
                    role=label,
                    strictly_better=int(after[1] > before.max() + 1e-6),
                    chosen_before=i,
                    chosen_after=j,
                    selected_new=int(j == 1),
                    new_rank=rank,
                    before=before[i],
                    after=after[j],
                    gain=after[j] - before[i],
                    regret=after.max() - after[j],
                )
            )
    return out


def rows_by_role(data, h):
    result = {}
    ids = sorted({(r["proposer_seed"], r["start"]) for r in data})
    assert len(ids) == 96 and len({s for _, s in ids}) == 96
    for k in ROLES:
        group = [r for r in data if r["role"] == k]
        n = 2 if k in ("matched_peer", "other_shift") else 1
        assert len(group) == n * 96
        per_start = []
        for seed, start in ids:
            rows = [r for r in group if r["proposer_seed"] == seed and r["start"] == start]
            assert len(rows) == n
            assert len({r["strictly_better"] for r in rows}) == 1
            per_start.append(
                [np.mean([r[t] for r in rows]) for t in ["selected_new", "after", "gain", "regret"]]
            )
        eligible = [r for r in group if r["strictly_better"]]
        result[k] = (
            dict(
                shift=h,
                role=k,
                states=96,
                models_per_state=n,
                decisions=len(group),
                selected=sum(r["selected_new"] for r in group),
                eligible=len(eligible),
                picked_when_better=sum(r["selected_new"] for r in eligible),
                mean_rank=np.mean([r["new_rank"] for r in group]),
                **{
                    m: np.mean([r[m] for r in group]) for m in ("before", "after", "gain", "regret")
                },
            ),
            np.array(per_start).reshape(3, 32, 4),
        )
    return result


def export(base, out):
    stats = {}
    detailed = []
    summary = []
    contrasts = []
    for h in SHIFTS:
        obs = [r for seed in range(3) for r in one(base, h, seed)]
        detailed.extend(obs)
        roles = rows_by_role(obs, h)
        stats[h] = roles
        summary.extend(roles[k][0] for k in ROLES)
        for a, b in [
            ("matched_peer", "frozen"),
            ("matched_peer", "other_shift"),
            ("generator", "matched_peer"),
        ]:
            for j, metric in enumerate(["selected_new", "after", "gain", "regret"]):
                x = roles[a][1][:, :, j] - roles[b][1][:, :, j]
                n, count, v, lo, hi = mean_interval(
                    x, interval_rng("two", h, a + "-vs-" + b, metric), 10000
                )
                assert n == 3 and count == 96
                contrasts.append(
                    dict(
                        shift=h,
                        first=a,
                        second=b,
                        metric=metric,
                        states=count,
                        change=v,
                        lo=lo,
                        hi=hi,
                    )
                )
    for path, content in [
        ("cross-selector-choices", detailed),
        ("cross-selectors", summary),
        ("cross-selector-differences", contrasts),
    ]:
        with (out / (path + ".csv")).open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(content[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(content)
    return stats, contrasts


def explain(result, zh):
    tr = lambda en, cn: cn if zh else en
    stats, contrasts = result
    rows = [
        tr("## Would another model pick the same plan?", "## 换一份独立训练的权重，还会选中它吗？"),
        "",
        tr(
            "The 500-episode model that generated the proposal also judged it in the first test. We now keep every plan fixed and score it again with the two other deployment seeds under the same shift. For a control, we use those two seed numbers trained under the other shift. They all share the original offline encoder and reward head.",
            "第一组实验中，提出新方案的模型也参与了评分。现在把两组候选都固定，换成同一扰动下另外两个部署种子的模型来选。再用相同的两个种子在另一种扰动下训练得到的模型作为对照。它们共享原始离线模型的视觉编码器和奖励头。",
        ),
        "",
        tr(
            "| Shift | Selector | Picks / decisions | Picks when better than all originals | Mean return after swap |",
            "| 测试扰动 | 评分模型 | 选中新提案 / 评分次数 | 新提案超过原有全部方案时选中 | 替换后平均回报 |",
        ),
        "|---|---|---:|---:|---:|",
    ]
    for h in SHIFTS:
        name = tr("Grid", "网格旋转") if h == "grid" else tr("Wave", "空间波动")
        for role_id, label in [
            ("frozen", tr("Frozen", "冻结模型")),
            ("generator", tr("Generator", "提案模型本身")),
            ("matched_peer", tr("Other seeds, same shift", "另两个种子，同一扰动")),
            ("other_shift", tr("Other seeds, other shift", "另两个种子，另一扰动")),
        ]:
            x = stats[h][role_id][0]
            rows.append(
                f"| {name} | {label} | {x['selected']}/{x['decisions']} | {x['picked_when_better']}/{x['eligible']} | {x['after']:.3f} |"
            )
    rows += [
        "",
        tr(
            "Two peer decisions per state give 192 decisions on 96 states per shift. The next table averages the two scores for each state before estimating differences. As above, the intervals resample paired states within each deployment, conditional on these weights.",
            "每个扰动有 96 个状态，每个状态由另两个种子各选一次，共 192 次评分。下表先在同一状态内对这两次评分对应的真实回报取平均，再计算差值。区间按每次部署内的配对状态重采样，只反映这些权重下的起点变化。",
        ),
        "",
        tr(
            "| Shift | Matched peers minus frozen | Matched peers minus other shift | Generator minus matched peers |",
            "| 测试扰动 | 同扰动其他种子减冻结 | 同扰动减另一扰动 | 提案模型减同扰动其他种子 |",
        ),
        "|---|---:|---:|---:|",
    ]
    for h in SHIFTS:
        vals = [c for c in contrasts if c["shift"] == h and c["metric"] == "after"]
        name = tr("Grid", "网格旋转") if h == "grid" else tr("Wave", "空间波动")
        rows.append(
            "| "
            + name
            + " | "
            + " | ".join(f"{c['change']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]" for c in vals)
            + " |"
        )
    rows += [
        "",
        tr(
            "This checks transfer between deployment seeds and sensitivity to the training shift. All predictors share a pretrained model. The test does not measure adaptation to a previously unseen shift or forgetting after a return to the original environment.",
            "这组对照检查方案能否被同一扰动下的其他模型识别，以及所学扰动对判断有什么影响。各模型共享预训练来源。这里没有测试对陌生扰动的即时适应，也没有测切回原环境后的遗忘。",
        ),
        "",
        tr(
            "[All individual decisions](tables/cross-selector-choices.csv) · [Including the same-seed cross-shift control](tables/cross-selectors.csv) · [Paired differences](tables/cross-selector-differences.csv)",
            "[逐次选择](tables/cross-selector-choices.csv) · [含同种子跨扰动对照的统计](tables/cross-selectors.csv) · [配对差值](tables/cross-selector-differences.csv)",
        ),
        "",
    ]
    return rows
