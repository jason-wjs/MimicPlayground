import argparse
import json
from pathlib import Path

from . import benchmark, execution, nominations, quality, replay_benchmark, replay_queue, storage, tracker
from .boards import boards, coverage, load_runs, milestone
from .catalog import BONES, FULL, for_scope, for_store
from .compare import RULES, compare, read
from .data import check_index, library
from .evaluate import SIZES, evaluate
from .report import release
from .robots import ROBOTS
from .score import STAGES, score_run
from .sim import PROFILES
from .terrain import cli as terrain
from .train import METHODS, train

MN = Path("external/MimicNow")


def certify(args):
    """Replay unresolved saves in time order, stopping at the first proven pass."""
    (rows,) = load_runs([args.run], False)
    allowed = for_scope(rows[-1].get("scope", BONES.scope)).milestones[args.certify]
    scored = False
    for row in rows:
        if row["failed"] > allowed:
            continue
        if row["full"]:
            break
        status = score_run(argparse.Namespace(**(vars(args) | {"select": [row["file"]]})))
        scored = True
        if status and status.get("stopped"):
            continue
        result = read(args.run / "eval" / row["file"] / "nominal/summary.json")
        if result["profiles"]["nominal"]["failed"] <= allowed:
            break
    if scored:
        (rows,) = load_runs([args.run], False)
    return milestone(rows, allowed)


def _add_final_readers(parser):
    parser.add_argument(
        "--final-readers",
        type=int,
        metavar="N",
        help="Validate final replays once and retain metric columns for paired reports, using up to N readers",
    )


def _add_latency_options(parser):
    parser.add_argument("--latency-store", type=Path, help="Verify the quick split for --latency-pair")
    parser.add_argument(
        "--latency-pair",
        action="append",
        nargs=2,
        type=Path,
        metavar=("PRIMARY", "REPEAT"),
        help="Use the first guarded core for every final policy. Repeat once per run",
    )


def main():
    p = argparse.ArgumentParser(prog="mplay")
    sub = p.add_subparsers(dest="cmd", required=True)
    xml = MN / "data/g1_description/g1_29dof.xml"
    replay_queue.configure(sub, xml)
    storage.configure(sub)
    tracker.configure(sub, xml)
    benchmark.configure(sub, xml)
    terrain.configure(sub, xml)
    c = sub.add_parser("verify-results", help="Check a public benchmarks directory without private replays")
    c.add_argument("directory", type=Path)
    c = sub.add_parser("check-extension", help="Check that an expanded cohort preserves previous results")
    c.add_argument("previous", type=Path, help="Earlier comparison.json or calibration.json")
    c.add_argument("current", type=Path, help="New aggregate for the same protocol, recipe and cohort")
    c = sub.add_parser(
        "recover-replay", help="Check a complete replay against a second copy's interrupted journal"
    )
    c.add_argument("source", type=Path, help="Completed run with the original full-library evidence")
    c.add_argument("target", type=Path, help="Copy of the same run with an interrupted replay")
    c.add_argument("checkpoint", help="One exact filename from the training ledger")
    c.add_argument("--stage", choices=("nominal", "final"), required=True)
    c.add_argument("--store", type=Path, required=True)
    c.add_argument("--xml", type=Path, default=xml)
    c.add_argument("--publish", action="store_true", help="Copy the verified replay to an absent target")
    c.add_argument(
        "--allow-legacy", action="store_true", help="Accept a missing original evaluator fingerprint"
    )
    c = sub.add_parser(
        "nominate-failures", help="Freeze private witness IDs from replays or sealed full batches"
    )
    c.add_argument("sources", type=Path, nargs="+")
    c.add_argument("--xml", type=Path, default=xml)
    c.add_argument("--store", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--limit", type=int, default=32)
    c.add_argument("--library-batch", type=int, help="Include all neighbors at this full replay batch size")
    c.add_argument(
        "--from-profile",
        choices=tuple(nominations.PROFILE_SETS),
        default="nominal",
        help="Use stress for delay20 or dr failures. Live batches must simulate every selected condition.",
    )
    c.add_argument(
        "--exclude", type=Path, action="append", default=[], help="Omit motions from a prior private list"
    )
    c = sub.add_parser(
        "nominate-starts", help="Select low, slow Motion Decode starts for full-length witnesses"
    )
    c.add_argument("--store", type=Path, required=True)
    c.add_argument("--xml", type=Path, default=xml)
    c.add_argument("--discovery", type=Path, required=True, help="Omit all recordings in this private list")
    c.add_argument(
        "--exclude", type=Path, action="append", default=[], help="Omit individual motions from a prior list"
    )
    c.add_argument(
        "--limit", type=int, default=256, help="Select the shortest remaining motions, up to 4,096"
    )
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("nominal-progress", help="Compare complete policies on shared nominal successes")
    c.add_argument(
        "--series",
        nargs="+",
        action="append",
        required=True,
        type=Path,
        help="Two or three complete replay directories in time order. Repeat once per seed.",
    )
    c.add_argument("--store", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("check-subset", help="Compare a subset to the same policy on the whole library")
    c.add_argument("runs", type=Path, nargs="+")
    c.add_argument("--store", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument(
        "--subset", default="dev", help="quick, dev, screen, tail, first-failure, witness or witness-<digest>"
    )
    c.add_argument("--reference", choices=("nominal", "final"), default="final")
    c.add_argument("--checkpoint", help="One exact ledger filename, defaults to the last save")
    c = sub.add_parser("coverage", help="Audit nominal speedrun evidence without starting a replay")
    c.add_argument("run", type=Path)
    c.add_argument("--costs", action="store_true", help="Include measured subset work and unique exclusions")
    c.add_argument("--trace", action="store_true", help="Include nominal failure bounds for every save")
    c.add_argument("--gates", type=Path, help="Also audit the next save needed for the quality limits")
    replay_benchmark.configure(sub, xml)
    c = sub.add_parser("check-controller", help="Check sensor inputs and targets against scalar MuJoCo")
    c.add_argument("policy", type=Path)
    c.add_argument("--xml", type=Path, default=xml)
    source = c.add_mutually_exclusive_group(required=True)
    source.add_argument("--smoke", action="store_true", help="Use four synthetic motions")
    source.add_argument("--store", type=Path, help="Use the 32-motion quick split from a verified store")
    c = sub.add_parser("archive", help="Copy a completed training run to private storage or verify a copy")
    c.add_argument("run", type=Path)
    c.add_argument("--to", type=Path, help="Fresh destination. Omit to verify an existing archive")
    c = sub.add_parser("archive-replay", help="Preserve or verify private published CPU replay evidence")
    c.add_argument("run", type=Path)
    c.add_argument("--to", type=Path, help="New snapshot directory. Omit to verify a snapshot")
    c.add_argument("--link-root", type=Path, help="Allow links only to verified files below this directory")
    c.add_argument("--reuse", type=Path, action="append", default=[], help="Another persistent run to search")
    c.add_argument("--max-copy-mib", type=int, help="Limit new file content, excluding the manifest")
    c.add_argument("--expect", help="Previously recorded SHA-256 of the private replay manifest")
    c = sub.add_parser("audit-replays", help="Recheck private replay snapshots for a final policy cohort")
    c.add_argument("runs", type=Path, nargs="+")
    c.add_argument("--link-root", type=Path, help="Allow verified links under this directory")
    c.add_argument("--expect", type=Path, help="Check against a prior aggregate replay inventory")
    c.add_argument("--reproduce", type=Path, help="Rebuild a public cohort and match every JSON and CSV byte")
    _add_final_readers(c)
    _add_latency_options(c)
    c = sub.add_parser("audit-training", help="Read and verify completed training runs in place")
    c.add_argument("runs", type=Path, nargs="+")
    c.add_argument("--expect", type=Path, help="Check against an earlier aggregate training inventory")
    c = sub.add_parser(
        "robots", help="Inspect Paired-304K robot maps and optionally verify private S0 assets"
    )
    c.add_argument("--assets", type=Path, help="Path to s0_assets")
    c = sub.add_parser("verify", help="Verify the official selection and optionally the motion store")
    c.add_argument("--index", type=Path, default=MN / "configs/bones_seed_paper_129514_indices.txt")
    c.add_argument("--store", type=Path)
    for name in ("evaluate", "score-run"):
        c = sub.add_parser(
            name,
            help="Replay one ONNX policy" if name == "evaluate" else "Export and replay timed checkpoints",
        )
        if name == "evaluate":
            c.add_argument("onnx", type=Path)
            c.add_argument("--out", type=Path, required=True)
            c.add_argument("--split", choices=(*SIZES, "changed"), default="full")
            c.add_argument("--raw", action="store_true")
            c.add_argument("--profiles", choices=PROFILES, nargs="+", default=PROFILES)
        else:
            c.add_argument("run", type=Path)
            c.add_argument("--python", type=Path, required=True)
            c.add_argument("--party", type=Path)
            c.add_argument("--adapter", type=Path, help="Trusted external training adapter for export")
            c.add_argument(
                "--reuse-nominal", action="store_true", help="Reuse matching full nominal evidence"
            )
            c.add_argument("--reuse-from", type=Path, help="Verify and reuse a full replay from another copy")
            c.add_argument("--stage", choices=STAGES, default="final")
            c.add_argument(
                "--failures-from",
                type=Path,
                help="Full baseline for tail. For witness use quick, dev, screen or a frozen nomination file",
            )
            saves = c.add_mutually_exclusive_group()
            saves.add_argument("--select", nargs="+", help="last, all or explicit checkpoint filenames")
            saves.add_argument("--certify", choices=RULES["milestones"], help="Resolve a nominal milestone")
            c.add_argument(
                "--fail-fast",
                action="store_true",
                help="Stop dispatch after a failing nominal batch for --certify 100. Implies --resume.",
            )
        c.add_argument(
            "--resume", action="store_true", help="Keep validated batches between interrupted CPU replays"
        )
        c.add_argument("--batch", type=int, default=96)
        c.add_argument("--workers", type=int, default=1)
        c.add_argument("--xml", type=Path, default=MN / "data/g1_description/g1_29dof.xml")
        mode = c.add_mutually_exclusive_group(required=True)
        mode.add_argument("--smoke", action="store_true")
        mode.add_argument("--store", type=Path)
    c = sub.add_parser("train", help="Run a timed single-GPU training job")
    c.add_argument("method", help=f"{', '.join(METHODS)} or an external method name")
    c.add_argument("--adapter", type=Path, help="Run a trusted external Python adapter")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--python", type=Path, required=True)
    c.add_argument("--repo", type=Path)
    c.add_argument("--recipe", choices=("official", "budget30", "study"), default="official")
    c.add_argument("--duration", type=int, help="Wall seconds for an unranked training study")
    c.add_argument("--layout", choices=("stream", "stream-fp32", "compact-qd"), help="Study only")
    execution.configure(c)
    c.add_argument("--cache", type=Path, help="MimicNow compiler cache or NablaMimic shard directory")
    mode = c.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--store", type=Path)
    c = sub.add_parser("compare", help="Compare paired replay directories with a common motion selection")
    c.add_argument("baseline", type=Path)
    c.add_argument("candidate", type=Path)
    c.add_argument("--out", type=Path, required=True)
    for name, label in (
        ("recipe-pair", "Pair full official and Budget30 replays for one method and seed"),
        ("recipe-consistency", "Check whether the same motions improve across all three seeds"),
        ("recipe-draws", "Retest six-policy BONES regressions and matched controls with fresh dynamics"),
    ):
        c = sub.add_parser(name, help=label)
        single = name == "recipe-pair"
        c.add_argument(
            "replays",
            nargs=2 if single else 6,
            type=Path,
            help="Final replays, official then Budget30"
            + ("" if single else " for seeds 1, 2 and 3 in order"),
        )
        c.add_argument("--official", type=Path, required=True, help="Official comparison report")
        c.add_argument("--budget30", type=Path, required=True, help="Budget30 comparison report")
        c.add_argument("--method", required=True)
        if single:
            c.add_argument("--seed", type=int, choices=RULES["formal_seeds"], required=True)
        elif name == "recipe-draws":
            c.add_argument("--store", type=Path, required=True)
            c.add_argument("--xml", type=Path, required=True)
            c.add_argument("--consistency", type=Path, required=True, help="Original recipe-consistency JSON")
            c.add_argument("--private", type=Path, required=True, help="Resumable private replay directory")
            c.add_argument("--max-anon-shmem-slab-mib", type=int)
            c.add_argument("--pause-on-full-psi", action="store_true")
        else:
            c.add_argument("--store", type=Path, help="Group 5 mm changes by duration and starting height")
        c.add_argument("--out", type=Path, required=True)
    for command, n, description in (
        ("library-pair", 2, "Compare the BONES motions in two full training libraries"),
        (
            "library-consistency",
            6,
            "Compare the same BONES motions across two training libraries and three seeds",
        ),
    ):
        c = sub.add_parser(command, help=description)
        c.add_argument(
            "replays",
            nargs=n,
            type=Path,
            help="Final replay directories, BONES then Full-323K within each seed in order",
        )
        c.add_argument("--bones", type=Path, required=True, help="BONES comparison report")
        c.add_argument("--full", type=Path, required=True, help="Full-323K report for the same recipe")
        c.add_argument("--method", required=True)
        if command == "library-pair":
            c.add_argument("--seed", type=int, choices=RULES["formal_seeds"], required=True)
        c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("nabla-access", help="Compare identical BONES motions by NablaMimic shard order")
    c.add_argument("runs", type=Path, nargs=3, help="Training roots in formal seed order, 1 then 2 then 3")
    c.add_argument("--report", type=Path, required=True, help="BONES report with paired conditions")
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("failure-timing", help="Count failures at fixed horizons on Full-323K")
    c.add_argument("replay", type=Path, help="Complete nominal or final replay directory")
    c.add_argument("--store", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("failure-overlap", help="Count Full-323K motions failing at one, two or three seeds")
    c.add_argument(
        "replays", type=Path, nargs=3, help="Full replays of the same method and recipe at seeds 1, 2 and 3"
    )
    c.add_argument("--store", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("shared-failures", help="Match Full-323K nominal failures across nine Official saves")
    c.add_argument(
        "replays", type=Path, nargs=9, help="XMimic, MimicNow and PartyMimic, seeds 1–3 for each tracker"
    )
    c.add_argument(
        "--overlaps", type=Path, nargs=3, required=True, help="Three matching failure-overlap files"
    )
    c.add_argument(
        "--paired-errors", action="store_true", help="Compare errors on motions all nine policies complete"
    )
    c.add_argument("--bones-report", type=Path, help="Official BONES comparison for the same nine seeds")
    c.add_argument(
        "--bones-replays", type=Path, nargs=9, help="BONES final replays in the same order as Full-323K"
    )
    c.add_argument("--store", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("dashboard", help="Combine public reports in a standalone offline explorer")
    c.add_argument("reports", type=Path, nargs="*", help="Release directories or aggregate report JSON files")
    c.add_argument("--benchmarks", type=Path, help="Rebuild all published panels from a benchmarks directory")
    c.add_argument("--scaling", type=Path, help="G1 matched held-out diagnostic summary")
    c.add_argument("--scaling-sources", type=Path, help="Source-weighted effects for --scaling")
    c.add_argument("--scaling-recipes", type=Path, help="Full-323K recipe comparisons for --scaling")
    c.add_argument("--nabla-recipes", type=Path, help="NablaMimic schedules for both four-method --cohorts")
    c.add_argument("--nabla-access", type=Path, nargs="+", help="BONES results by NablaMimic shard order")
    c.add_argument("--fast-study", type=Path, help="Paired fast-rotation NablaMimic diagnostic")
    c.add_argument("--long-study", type=Path, help="Paired one-hour BONES and Full training study")
    c.add_argument("--long-curve", type=Path, help="Held-out checkpoint histories for --long-study")
    c.add_argument("--long-clock", type=Path, help="MimicNow library checks during --long-study")
    c.add_argument(
        "--cohorts", type=Path, nargs="+", help="Matched transfer results across G1 methods and seeds"
    )
    c.add_argument("--diagnostics", type=Path, nargs="+", help="One audited dev file per G1 dataset")
    c.add_argument("--cpu-profiles", type=Path, nargs="+", help="CPU breakdowns for matching dev policies")
    c.add_argument("--subset-checks", type=Path, nargs="+", help="Agreement on fixed development motions")
    c.add_argument(
        "--nominal-progress", type=Path, nargs="+", help="Full nominal comparisons linked to saved policies"
    )
    c.add_argument("--reservation", type=Path, help="Anonymous gpu-window-v1 report with training ledger")
    c.add_argument("--latency-studies", type=Path, nargs="+", help="Two guarded replays for dev policies")
    c.add_argument("--recipe-pairs", type=Path, nargs="+", help="Matched official and Budget30 replays")
    c.add_argument("--recipe-consistency", type=Path, nargs="+", help="All-seed per-motion recipe outcomes")
    c.add_argument("--recipe-draws", type=Path, nargs="+", help="Matched follow-up under fresh dynamics")
    c.add_argument("--library-pairs", type=Path, nargs="+", help="Matched BONES and Full-323K replays")
    c.add_argument("--library-consistency", type=Path, nargs="+", help="Three matched training library pairs")
    c.add_argument(
        "--start-studies", type=Path, nargs="+", help="Full-323K paired starts and optional population checks"
    )
    c.add_argument("--failure-timing", type=Path, nargs="+", help="Full-323K exposure and failure windows")
    c.add_argument("--studies", type=Path, nargs="+", help="Training duration or velocity precision studies")
    c.add_argument(
        "--curves", type=Path, nargs="+", help="Verified G1 checkpoint histories on fixed dev sets"
    )
    c.add_argument(
        "--nabla-traces", type=Path, nargs="+", help="Native trainer samples for matching update histories"
    )
    c.add_argument("--research", type=Path, nargs="+", help="Repeated, matched XMimic research comparisons")
    c.add_argument("--research-repeats", type=Path, nargs="+", help="Second-device evidence for --research")
    c.add_argument(
        "--paired", type=Path, nargs="+", help="Paired-304K data audit followed by Sparse5 results"
    )
    c.add_argument("--out", required=True, type=Path)
    c = sub.add_parser("diagnostics", help="Audit and summarize the final 512-clip dev replay of each run")
    c.add_argument("runs", nargs="+", type=Path)
    c.add_argument("--store", required=True, type=Path)
    c.add_argument("--gpu-log", type=Path, help="Timestamped GPU samples from the same host and reservation")
    c.add_argument("--gpu-period", type=int, default=15, help="Seconds between GPU samples")
    c.add_argument("--coverage-from", nargs="+", type=Path, help="Audit earlier saves in these original runs")
    c.add_argument("--coverage-costs", action="store_true", help="Include subset costs in the same audit")
    target = c.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path)
    target.add_argument(
        "--expect", type=Path, help="Verify these runs in a published dev file without writing"
    )
    c = sub.add_parser("latency-study", help="Compare two guarded CPU replays for each G1 policy")
    c.add_argument("--pair", nargs=2, type=Path, action="append", required=True, metavar=("RUN", "REPEAT"))
    c.add_argument("--store", required=True, type=Path)
    c.add_argument("--out", required=True, type=Path)
    c = sub.add_parser(
        "study", help="Pair unranked G1 dev replays by training duration or velocity precision"
    )
    c.add_argument("runs", nargs="+", type=Path)
    c.add_argument("--store", required=True, type=Path)
    c.add_argument("--out", required=True, type=Path)
    cut = c.add_mutually_exclusive_group(required=True)
    cut.add_argument("--before", nargs="+", type=int, help="Observer seconds for earlier saves in each run")
    cut.add_argument(
        "--update",
        type=int,
        action="append",
        help="Compare both PartyMimic layouts at this update (repeat in increasing order) and at the end",
    )
    c = sub.add_parser("learning-curve", help="Track dev failures and shared accuracy across G1 saves")
    c.add_argument("runs", nargs="+", type=Path)
    c.add_argument("--store", required=True, type=Path)
    c.add_argument("--out", required=True, type=Path)
    axis = c.add_mutually_exclusive_group(required=True)
    axis.add_argument("--updates", nargs="+", type=int, help="Match these exact update numbers")
    axis.add_argument("--before", nargs="+", type=int, help="Match last durable saves by observer seconds")
    axis.add_argument("--trainer-before", nargs="+", type=int, help="Match saves by native trainer seconds")
    c = sub.add_parser("report", help="Build both leaderboards and the Pareto frontier")
    c.add_argument("runs", nargs="+", type=Path)
    c.add_argument("--smoke", action="store_true")
    c.add_argument("--gates", type=Path)
    c.add_argument("--out", type=Path, help="Write aggregate tables and an offline HTML report")
    c.add_argument("--baseline", help="Pair other methods against this method in the release")
    _add_final_readers(c)
    _add_latency_options(c)
    c.add_argument(
        "--paired-conditions", action="store_true", help="Compare all three profiles on shared completions"
    )
    a = p.parse_args()
    if a.cmd == "queue":
        result = replay_queue.queue(a)
    elif a.cmd == "terrain":
        result = terrain.run(a)
    elif a.cmd == "tracker":
        result = tracker.run(a)
    elif a.cmd == "verify-results":
        from .release_check import verify

        result = verify(a.directory)
    elif a.cmd == "check-extension":
        from .release_extension import check

        result = check(a.previous, a.current)
    elif a.cmd == "recover-replay":
        from .recovery import recover

        result = recover(
            a.source,
            a.target,
            a.checkpoint,
            a.stage,
            a.store,
            a.xml,
            publish=a.publish,
            allow_legacy=a.allow_legacy,
        )
    elif a.cmd == "nominate-failures":
        result = nominations.freeze(
            a.store,
            a.xml,
            a.sources,
            a.out,
            a.limit,
            exclude=a.exclude,
            from_profile=a.from_profile,
            library_batch=a.library_batch,
        )
    elif a.cmd == "nominate-starts":
        result = nominations.freeze_starts(a.store, a.xml, a.discovery, a.out, a.limit, exclude=a.exclude)
    elif a.cmd == "replay-bench":
        result = replay_benchmark.run(a)
    elif a.cmd == "check-controller":
        from .controller_check import report as check_controller

        result = check_controller(a.policy, a.xml, a.store)
    elif a.cmd == "storage":
        result = storage.inspect(a)
    elif a.cmd == "archive":
        from .archive import publish, verify

        result = publish(a.run, a.to) if a.to else verify(a.run)
    elif a.cmd == "archive-replay":
        from .replay_archive import archive

        result = archive(a)
    elif a.cmd == "audit-replays":
        from .replay_archive import audit

        if not a.reproduce and (a.latency_pair or a.latency_store):
            p.error("Latency options for audit-replays require --reproduce")
        if a.final_readers is not None and (not a.reproduce or a.final_readers < 1):
            p.error("--final-readers requires a positive count and --reproduce")
        result = audit(a.runs, link_root=a.link_root, expected=read(a.expect) if a.expect else None)
        if a.reproduce:
            from .reproduce import check

            check(a.reproduce, a.runs, result, a.latency_pair, a.latency_store, readers=a.final_readers)
    elif a.cmd == "audit-training":
        from .archive import audit

        expected = None
        if a.expect:
            expected = json.loads(a.expect.read_bytes())
            if not isinstance(expected, dict) or expected.get("schema") != "training-inventory-v1":
                raise ValueError("Expected an existing training inventory")
        result = audit(a.runs, expected=expected)
    elif a.cmd in ("recipe-pair", "recipe-consistency", "recipe-draws"):
        from .recipe_pairs import publish

        result = publish(a)
    elif a.cmd == "library-pair":
        from .library_pairs import publish

        result = publish(a)
    elif a.cmd == "failure-timing":
        from .failure_timing import publish

        result = publish(a)
    elif a.cmd == "failure-overlap":
        from .failure_overlap import publish

        result = publish(a)
    elif a.cmd == "shared-failures":
        from .shared_failures import publish

        result = publish(a)
    elif a.cmd == "library-consistency":
        from .library_consistency import publish

        result = publish(a)
    elif a.cmd == "nabla-access":
        from .nabla_access import publish

        result = publish(a)
    elif a.cmd == "dashboard":
        from .dashboard import build, release_inputs

        panels = (
            "scaling",
            "scaling_sources",
            "scaling_recipes",
            "nabla_recipes",
            "nabla_access",
            "fast_study",
            "long_study",
            "long_curve",
            "long_clock",
            "diagnostics",
            "cpu_profiles",
            "subset_checks",
            "nominal_progress",
            "reservation",
            "cohorts",
            "studies",
            "curves",
            "nabla_traces",
            "research",
            "research_repeats",
            "paired",
            "latency_studies",
            "recipe_pairs",
            "recipe_consistency",
            "recipe_draws",
            "library_pairs",
            "library_consistency",
            "start_studies",
            "failure_timing",
        )
        inputs = {"paths": a.reports, **{k: getattr(a, k) for k in panels}}
        if a.benchmarks:
            if any(inputs.values()):
                raise ValueError("Use --benchmarks on its own or specify individual report inputs")
            inputs = release_inputs(a.benchmarks)
        result = build(out=a.out, **inputs)
    elif a.cmd in {"diagnostics", "study", "latency-study", "learning-curve"}:
        from . import diagnostics, latency_study, learning_curve, study
        from .evaluate import save

        if a.out and a.out.exists():
            raise FileExistsError(a.out)
        if a.cmd == "diagnostics":
            summary = diagnostics.collect(
                a.runs,
                a.store,
                gpu_log=a.gpu_log,
                period=a.gpu_period,
                coverage_from=a.coverage_from,
                coverage_costs=a.coverage_costs,
            )
        elif a.cmd == "latency-study":
            summary = latency_study.collect(a.pair, a.store)
        elif a.cmd == "learning-curve":
            summary = learning_curve.collect(
                a.runs, a.store, before=a.before, updates=a.updates, trainer_before=a.trainer_before
            )
        else:
            summary = study.collect(a.runs, a.store, before=a.before, update=a.update)
        if a.cmd == "diagnostics" and a.expect:
            result = diagnostics.check_expected(summary, read(a.expect))
        else:
            a.out.parent.mkdir(exist_ok=True, parents=True)
            save(a.out, summary)
            count = len(a.pair) if a.cmd == "latency-study" else len(a.runs)
            result = {"runs": count, "clips": summary["clips"], "out": str(a.out)}
    elif a.cmd == "nominal-progress":
        from .nominal_progress import publish

        result = publish(a)
    elif a.cmd == "check-subset":
        from .subset_check import publish

        result = publish(a)
    elif a.cmd == "coverage":
        gates = read(a.gates) if a.gates else None
        if a.gates and not quality.valid(gates):
            p.error("Invalid quality gates")
        result = coverage(a.run, costs=a.costs, trace=a.trace, gates=gates)
    elif a.cmd == "robots":
        result = [r.describe(a.assets) for r in ROBOTS]
    elif a.cmd == "verify":
        if a.store:
            meta, _ = library(a.store)
            dataset = for_store(meta)
            result = (
                {"clips": dataset.clips, "sha256": meta["index_sha256"]}
                if dataset is FULL
                else check_index(a.index)
            )
            result.update(
                scope=dataset.scope,
                protocol=dataset.protocol,
                states_sha256=meta["states_sha256"],
                frames=meta["num_frames"],
            )
        else:
            result = check_index(a.index)
    elif a.cmd == "evaluate":
        result = evaluate(
            a.onnx, a.xml, a.out, a.store, a.workers, a.split, a.profiles, a.batch, a.raw, resume=a.resume
        )
    elif a.cmd == "compare":
        result = compare(a.baseline, a.candidate, a.out)
    elif a.cmd == "train":
        result = train(a)
    elif a.cmd == "score-run":
        if a.reuse_nominal and a.stage != "final":
            p.error("--reuse-nominal requires --stage final")
        if a.resume and a.stage == "latency":
            p.error("Latency cannot be resumed")
        if a.certify and a.reuse_from:
            p.error("--reuse-from cannot certify milestones")
        if a.certify and (a.stage != "nominal" or a.smoke):
            p.error("--certify requires --stage nominal and --store")
        if a.fail_fast and (a.certify != "100" or a.batch < 2):
            p.error("--fail-fast requires --certify 100 and --batch of at least 2")
        result = certify(a) if a.certify else score_run(a)
    else:
        gates = read(a.gates) if a.gates else None
        if a.gates and not quality.valid(gates):
            p.error("Invalid quality gates")
        sources = None
        if a.cmd == "benchmark":
            benchmark.score(a)
            a.runs, a.baseline, a.paired_conditions = [a.run], None, not a.smoke
        elif a.latency_pair or a.latency_store:
            from .latency_study import release_sources

            if a.smoke or not a.latency_pair or not a.latency_store or not a.out:
                raise ValueError("Use --latency-pair with --latency-store and a real --out release")
            sources = release_sources(a.runs, a.latency_pair, a.latency_store)
        options = {}
        if getattr(a, "final_readers", None) is not None:
            if a.final_readers < 1 or a.smoke or not a.out or not (a.baseline or a.paired_conditions):
                p.error("--final-readers needs a positive count, --out and a paired report on real runs")
            from .replay_columns import prepare

            options["finals"] = prepare(a.runs, a.final_readers)
        result = boards(load_runs(a.runs, a.smoke, sources, **options), gates)
        result["scope"] = result["fixed_budget"][0]["scope"]
        if a.baseline and not a.out:
            p.error("--baseline requires --out")
        if a.paired_conditions and not a.out:
            p.error("--paired-conditions requires --out")
        if a.out:
            release(
                a.out,
                a.runs,
                result,
                a.baseline,
                paired_conditions=a.paired_conditions,
                timing_sources=sources,
                **options,
            )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
