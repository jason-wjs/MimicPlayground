"""Observe sealed nominal batches while the evaluator holds its publication lock."""

import json
import time

from . import early_stop, shards
from .catalog import for_scope
from .compare import read, replay
from .evaluate import aggregate, save
from .nominations import selection_digest


class Stopped(Exception):
    """A checked negative result was published. The full journal stays resumable."""


class FirstFailure:
    """Inspect the next contiguous group before permitting more CPU work.

    Only the evaluator writes its journal. The observer runs on the same thread,
    after a seal or recovery, before the next fresh submission. A late failure
    (no more submissions) yields an ordinary complete measurement.
    """

    def __init__(self, nominal, prepared, workers, guard):
        identity, bounds = prepared
        spec = for_scope(identity["scope"])
        if (
            identity["split"] != "full"
            or identity["init"] != "p_init"
            or identity["protocol"] != spec.protocol
            or len(bounds) != spec.clips
            or sorted(r[0] for r in bounds) != list(range(spec.clips))
            or identity["ids_sha256"] != selection_digest(range(spec.clips))
        ):
            raise ValueError("First-failure checks require the full library")
        self.out = nominal.with_name(early_stop.PREFIX)
        if self.out.exists():
            raise FileExistsError(self.out)
        self.path = nominal.with_name(".nominal.partial")
        self.guard = guard
        self.workers = workers
        self.bounds = sorted(bounds, key=lambda r: (r[1] - r[2], r[0]))
        self.index = 0
        self.reader = None
        self.started = time.monotonic()

    def _read(self, i):
        pos = i * self.reader.size
        return self.reader.recover(i, self.bounds[pos : pos + self.reader.size], ("nominal",))

    def __call__(self):
        if self.guard is not None:
            self.guard()
        if self.reader is None:
            # The active evaluator already matched these inputs to the store,
            # ONNX, XML, runtime and source digests under its exclusive lock.
            manifest = read(self.path / "inputs.json")
            self.inputs = manifest["inputs"]
            width = manifest["size"]
            if (
                self.inputs["profiles"] != ["nominal"]
                or self.inputs["clips"] != len(self.bounds)
                or type(width) is not int
                or not 1 <= width <= self.inputs["batch"]
            ):
                raise ValueError("Expected a full nominal journal")
            self.reader = shards.Journal(self.path, self.inputs, width, self.workers)
        while (self.index + 1) * self.reader.size < len(self.bounds):
            group = self._read(self.index)
            if group is None:
                return
            self.index += 1
            if any(r["nominal"]["failed"] for r in group):
                self._publish()
                raise Stopped

    def _publish(self):
        # Read a second time only on a negative. Do not keep a copy of
        # hundreds of thousands of rows in RAM during a successful pass.
        width = self.reader.size
        with shards.publication(self.out, None, width, self.workers) as (dest, _):
            metrics, ids = [], []
            with (dest / "clips.jsonl").open("x") as stream:
                for i in range(self.index):
                    group = self._read(i)
                    if group is None:
                        raise ValueError("The sealed failure prefix changed")
                    for row in group:
                        ids.append(row["id"])
                        metrics.append(row["nominal"])
                        print(json.dumps(row, allow_nan=False), file=stream)
            meta = {k: v for k, v in self.inputs.items() if k != "clips"}
            meta.update(
                scope="subset",
                split=early_stop.PREFIX,
                stop_rule=early_stop.RULE,
                requested_batch=self.inputs["batch"],
                journal_sha256=self.reader.token.hex(),
                full_ids_sha256=meta["ids_sha256"],
                ids_sha256=selection_digest(ids),
                profiles={"nominal": aggregate(metrics)},
                count=len(ids),
                batch=width,
                workers=self.workers,
                replay_s=self.reader.elapsed + time.monotonic() - self.started,
            )
            save(dest / "summary.json", meta)
            del metrics, ids
            data, rows = replay(dest)
            early_stop.verify(data, rows)
            early_stop.verify_library(data, rows, {i: end - start - 1 for i, start, end, _ in self.bounds})
