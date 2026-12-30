# NablaMimic working sets on BONES-129K

Open [Official robustness](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/official/comparison/robust)
or [Budget30 robustness](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/budget30/comparison/robust) to
compare tracking on the same motions when different training seeds
loaded them in a different order. The [analysis and reproduction
guide](../../docs/nabla-access.md) defines the two directions,
denominators and limitations.

- [Official](official.json) compares access with no access. The
  nominal failure rate was 0.086–0.114 percentage points lower with
  access after averaging both directions of each pair.
- [Budget30](budget30.json) compares earlier and later access to
  motions. All three policies could train on every shard.

Each file contains assignment and failure counts, per-seed means,
save updates and the cohort digest. It contains no individual motion
identifiers. The release check binds all three policies and checks
the count tables against the complete benchmark replays.
