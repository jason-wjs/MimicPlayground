# What changes with a 30-minute training budget?

In the [explorer](../index.html), select a final policy under either
**Official** or **Budget30**. The **Official → Budget30** selector compares
that policy with the one from the other recipe, whenever both have a
verified full replay. Both runs start from scratch with the same method
and seed. The official stopping rule, update schedule or data rotation
can differ. The two policies belong to separate rankings.

## XMimic on BONES-129K

For [seed 1](xm-s1.json), the official save reached disk at 61.64 s
and the Budget30 save at 1,793.75 s. Each policy attempted all 129,514
motions in each condition. A loss means that only the official policy
succeeded. A recovery means that only the Budget30 policy succeeded.

| Condition | Lost | Recovered | Shared successes | Mean local MPJPE, mm | Lower / higher error | Median change, mm | P95 change, mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 0 | 0 | 129,514 | 15.49 → 12.81 | 121,339 / 8,175 | −2.36 | +0.20 |
| 20 ms delay | 16 | 54 | 129,442 | 17.82 → 15.34 | 109,310 / 20,132 | −1.87 | +1.42 |
| Randomized dynamics | 5 | 21 | 129,486 | 17.16 → 16.03 | 88,537 / 40,949 | −1.05 | +3.49 |

Every error comparison uses the shared successes within its row. The
percentiles summarize per-motion differences, Budget30 minus official.
Under randomization, mean error fell by 1.13 mm, yet error rose on
31.6% of shared successes. The two aggregate failure counts also hide
five new failures. One seed cannot establish a repeatable gain.

Use the [publication instructions](../../docs/results.md#pair-the-two-recipes-on-the-full-library)
to repeat this analysis. The public files contain no motion IDs.
