"""Command line for diagnostic terrain transfer. Nothing here publishes a v1 score."""

from pathlib import Path

RELEASE_HELP = "Ask the OS to release clean file cache for each finished trace. Retain all replay files."


def configure(sub, xml):
    terrain = sub.add_parser("terrain", help="Blind G1 terrain transfer on CPU MuJoCo")
    tasks = terrain.add_subparsers(dest="task", required=True)
    c = tasks.add_parser(
        "freeze", help="Audit BONES, select motion windows and compile terrain before replay"
    )
    c.add_argument("--store", type=Path, required=True)
    c.add_argument("--xml", type=Path, default=xml)
    c.add_argument("--out", type=Path, required=True)
    c = tasks.add_parser("sweep", help="Enroll Budget30 runs and resume any interrupted terrain work")
    c.add_argument("--release-trace-cache", action="store_true", help=RELEASE_HELP)
    c.add_argument("--bundle", type=Path, required=True)
    c.add_argument("--runs", type=Path, nargs="+", required=True)
    c.add_argument("--xml", type=Path, default=xml)
    c.add_argument("--seeds", type=int, nargs="+", help="Run only these seeds from the enrolled cohort")
    c.add_argument(
        "--cutoff-s",
        type=int,
        choices=(600, 1200, 1800),
        default=1800,
        help="Last checkpoint by this time in the same Budget30 run",
    )
    c.add_argument("--out", type=Path, required=True)
    c.add_argument(
        "--pool", type=Path, required=True, help="Private shared CPU and disk reservation directory"
    )
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--pool-cpus", type=int, default=8)
    c.add_argument("--pool-mib", type=int, default=16384)
    c.add_argument("--yield-to-training", type=Path, action="append", default=[])
    c.add_argument("--max-anon-shmem-slab-mib", type=int)
    c.add_argument("--pause-on-full-psi", action="store_true")
    c.add_argument(
        "--memory-retry-seconds",
        type=int,
        default=0,
        help="On memory pressure, release reservations and wait up to this many seconds for one retry per policy",
    )
    c.add_argument("--floor-mib", type=int, default=8192)
    c = tasks.add_parser("audit", help="Recompute measurements offline and verify a private replay")
    c.add_argument("--bundle", type=Path, required=True)
    c.add_argument("--replay", type=Path, required=True)
    c = tasks.add_parser("inspect", help="Scrub a private terrain trial against its flat control offline")
    c.add_argument("--bundle", type=Path, required=True)
    c.add_argument("--replay", type=Path, required=True)
    c.add_argument("--scene", required=True)
    c.add_argument("--motion", type=int, help="BONES ID, defaults to the first flat pass that fails here")
    c.add_argument("--reason", help="Filter by primary reason, for example fall_after_goal or tracking")
    c.add_argument("--xml", type=Path, default=xml)
    c.add_argument("--out", type=Path, required=True)
    c = tasks.add_parser("compare", help="Recompute and compare matched Budget30 sweeps")
    c.add_argument("--release-trace-cache", action="store_true", help=RELEASE_HELP)
    c.add_argument("--bundle", type=Path, required=True)
    c.add_argument("--sweeps", type=Path, nargs="+", required=True)
    c.add_argument(
        "--seeds", type=int, nargs="+", default=[1, 2, 3], help="1 for the pilot or 1 2 3 for replication"
    )
    c.add_argument("--out", type=Path, required=True)
    c = tasks.add_parser("verify", help="Check a terrain aggregate without private traces or weights")
    c.add_argument("directory", type=Path)
    c = tasks.add_parser("dashboard", help="Render verified aggregate data as a standalone HTML report")
    c.add_argument("directory", type=Path)
    c.add_argument("--out", type=Path, required=True)


def run(args):
    from . import freeze, queue, replay

    if args.task == "freeze":
        return freeze.freeze(args.store, args.xml, args.out)
    if args.task == "sweep":
        return queue.sweep(args)
    if args.task == "verify":
        from . import release

        return release.verify(args.directory)
    if args.task == "dashboard":
        from . import release

        return release.dashboard(args.directory, args.out)
    spec = freeze.load(args.bundle, getattr(args, "xml", None))
    if args.task == "inspect":
        from . import view

        return view.inspect(
            args.bundle, spec, args.replay, args.scene, args.motion, args.xml, args.out, args.reason
        )
    if args.task == "compare":
        from . import report

        return report.compare(
            args.bundle,
            spec,
            args.sweeps,
            args.seeds,
            args.out,
            release_trace_cache=args.release_trace_cache,
        )
    summary, _ = replay.audit(args.bundle, spec, args.replay)
    return summary
