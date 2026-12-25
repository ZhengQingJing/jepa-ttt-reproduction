"""Rebuild all released v2 tables and figures from run records without a GPU."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "results/v2/records"


def run(script, *args):
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts" / (script + ".py")), *map(str, args)],
        check=True,
    )


def build(records, out):
    v = out / "results/v2"
    tables = v / "tables"
    figures = out / "docs/media"
    if not (records / "formal-ppo").is_dir():
        raise ValueError(f"Expected the released v2 records under {records}")
    run("audit_v2", "--inputs", records, "--output", tables)
    run("paired_intervals", "--inputs", records, "--out", tables / "paired-deltas.csv")
    run("plot_v2", "--tables", tables, "--output", figures)
    run("benchmark_index", "--tables", tables, "--output", v)
    run("compare_starts", "--out", out)
    if (records / "formal-rank").exists():
        run(
            "audit_rankings",
            "--root",
            records / "formal-rank",
            "--out",
            tables / "formal-ranking.csv",
        )
    if (records / "paired").exists():
        run("short_controls", "--inputs", records, "--out", out)
        run("reacher_distribution", "--inputs", records, "--out", out)
        run("ablation_index", "--tables", tables, "--inputs", records, "--out", v)
    if (records / "rank").exists():
        run("audit_rankings", "--root", records / "rank", "--out", tables / "ranking.csv")
        run("plan_panel", "--inputs", records, "--out", v)
    if (records / "reference-two").exists():
        run("shift_comparison", "--inputs", records, "--out", v)
    if (records / "proposal-swap").exists():
        run("swap_analysis", "--inputs", records, "--out", v)
    if (records / "search-open").exists():
        run(
            "audit_open_plans",
            "--inputs",
            records / "search-open",
            "--out",
            tables / "open-plans.csv",
        )
        if (records / "search-budget").exists():
            run("audit_search", "--inputs", records, "--out", tables / "search.csv")
        if (records / "collection-budget").is_dir():
            from collection_effect import build_collection

            build_collection(records, tables / "collection-effect.csv")
        run("search_report", "--tables", tables, "--out", v)


def products(root):
    for folder, mask in [
        ("docs/media", "v2-*.svg"),
        ("results/v2/tables", "*"),
        ("results/v2", "*.md"),
    ]:
        for file in (root / folder).glob(mask):
            if file.is_file() and not file.name.startswith("README"):
                yield file.relative_to(root)


def compare(out):
    if (RECORDS / "proposal-swap").is_dir():
        from swap_analysis import verify_explorer

        verify_explorer(
            RECORDS,
            ROOT / "experiments/v2/swap_explorer.html",
            ROOT / "docs/media/v2-swap-explorer.html",
        )
    generated = set(products(out))
    saved = set(products(ROOT))
    if generated != saved:
        raise ValueError(f"File lists disagree: {sorted(generated.symmetric_difference(saved))}")
    for f in sorted(saved):
        # Treat LF and CRLF as identical on Windows checkouts.
        if (out / f).read_text(encoding="utf8") != (ROOT / f).read_text(encoding="utf8"):
            raise ValueError(f"Rebuild differs from {f}")
    print(f"Verified {len(saved)} generated files against the published tables and figures.")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=RECORDS)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs/rebuild-v2",
        help="Write a docs/ and results/ tree under this directory",
    )
    group.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild into a temporary folder and compare with this checkout",
    )
    args = p.parse_args()
    if not __debug__:
        p.error("Run with Python assertions enabled.")
    if args.verify:
        with tempfile.TemporaryDirectory() as tmp:
            build(args.inputs, Path(tmp))
            compare(Path(tmp))
    else:
        build(args.inputs, args.output)


if __name__ == "__main__":
    main()
