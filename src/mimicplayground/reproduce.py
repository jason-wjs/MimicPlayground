"""Check a published cohort against the private replays used to build it."""

from pathlib import Path
from tempfile import TemporaryDirectory

from . import boards, latency_study, report
from .compare import read
from .evaluate import save
from .release_check import DOWNLOADS, verified_cohort


def check(path, roots, inventory, pairs, store, *, readers=None):
    """Recompute all reported measurements without writing to any input directory."""
    receipt = path.with_name(path.stem + "-replays.json")
    if receipt.exists() and read(receipt) != inventory:
        raise ValueError("Private inventory differs from the published inventory")
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        cohort = verified_cohort(path, scratch, {})
        manifest = cohort.manifest
        has_pairs = any("latency_pair" in row for row in manifest["runs"].values())
        if has_pairs != bool(pairs) or bool(pairs) != bool(store):
            raise ValueError("Match the published latency protocol using --latency-pair and --latency-store")
        timings = latency_study.release_sources(roots, pairs, store) if pairs else None
        options = {}
        if readers is not None:
            from .replay_columns import prepare

            options["finals"] = prepare(roots, readers)
        data = boards.boards(boards.load_runs(roots, False, timings, **options), manifest["quality_gates"])
        data["scope"] = data["fixed_budget"][0]["scope"]
        rebuilt = scratch / path.name
        save(rebuilt, data)
        if rebuilt.read_bytes() != path.read_bytes():
            raise ValueError(f"Different rebuilt {path.name}. Check the original order of the runs.")
        directory = path.with_suffix("")
        paired = (directory / "conditions.json").is_file()
        output = rebuilt.with_suffix("")
        report.release(
            output,
            roots,
            data,
            manifest["baseline"],
            paired_conditions=paired,
            timing_sources=timings,
            include_stress="stress_overlap" in cohort.group.get("conditions", {}),
            **options,
        )
        files = (*DOWNLOADS, "conditions.json") if paired else DOWNLOADS
        for name in files:
            row = output / name
            if not row.is_file() or row.read_bytes() != (directory / name).read_bytes():
                raise ValueError(f"Missing or different rebuilt {name}")
