# Do faster humanoid motion trackers generalize better to uneven terrain?

**XMimic covered flat BONES first. MimicNow had the highest mean crossing rate at 30 minutes.**
XMimic reached full coverage in **87.70 s** of training at the median. MimicNow took **750.84 s**.
At a common 30-minute budget both passed all 768 short flat controls, but the same motions yielded
**3,681** passes for XMimic and **3,801** for MimicNow in 6,144 paired terrain attempts each.
The other three trackers did not reach full-library coverage within the budget.
With only two methods reaching full coverage, the relationship between speed and transfer remains open.

<picture>
  <source media="(max-width: 600px)" srcset="transfer-mobile.svg">
  <img src="transfer.svg" alt="G1 blind crossing rates for all five trackers at the 10, 20 and 30 minute cutoffs. Each bar uses 6,144 attempts.">
</picture>

This **development study** measures zero-shot terrain transfer under nominal CPU MuJoCo dynamics.
The robot follows the same flat reference without a terrain map. All windows come from the training
library. These results describe a change in physical terrain. They do not establish transfer to
new motions or hardware. [Full-library coverage](../budget30_g1_v1/) is a separate flat result.

## What changed during training?

The mean gap between XMimic and MimicNow changed direction. XMimic was ahead by 53 passes
at 10 minutes. MimicNow was ahead by 28 at 20 minutes and 120 at 30 minutes.
The paired 95% intervals for the first two differences both include zero. These snapshots
cannot pinpoint a crossover time.

Four methods had a lower mean core pass rate at 30 minutes than at 20 minutes. For XMimic,
PartyMimic and NablaMimic the decreases were under 0.35 percentage points and their paired
intervals included zero. FlashMimic lost 610 passes and gained 482, a drop of **2.08 points**
(95% interval for the drop, 0.84 to 3.29 points). These checkpoints were selected by time alone.

| Tracker | 10 min | 20 min | 30 min | Core Δ (pp) | Flat Δ (pp) | Core gains / regressions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XMimic | 58.68% | 60.06% | 59.91% | +1.24 | 0.00 | 383 / 307 |
| MimicNow | 57.81% | 60.51% | 61.87% | +4.05 | +0.26 | 620 / 371 |
| PartyMimic | 35.40% | 36.47% | 36.18% | +0.78 | +7.94 | 619 / 571 |
| NablaMimic | 35.73% | 46.52% | 46.18% | +10.45 | +15.625 | 1,194 / 552 |
| FlashMimic Sprint-88 | 47.35% | 51.48% | 49.40% | +2.05 | +4.69 | 830 / 704 |

The first three percentages are core pass rates. Changes compare 10 to 30 minutes in
percentage points, calculated before rounding. Flat Δ uses the 768 matched short controls.
MimicNow gained 4.05 points on terrain while gaining 0.26 on flat. NablaMimic gained
10.45 points on terrain, but improved even more on flat. Its gap between flat and terrain
therefore **widened by 5.18 points**. A rise in terrain success alone can obscure that gap.

Each time column uses the last eligible save by that cutoff from the same 15 single-H100
Budget30 runs. All saves fell within 32 seconds of their cutoff. The [overview](overview.csv)
gives median save times in seconds and pass rates by seed and terrain family as fractions.
The [paired changes](summary.json) count a gain only when the
same method, seed, scene and motion changed from fail to pass. A regression is the reverse change.

## How consistent was the 30-minute difference?

Only XMimic passed in 438 pairs. Only MimicNow passed in 558. The difference of **1.95 percentage
points** in favor of MimicNow has a descriptive 95% interval of **0.80 to 3.05 points**.
The difference by seed was **+3.42, −0.54 and +2.98 points**. In particular, the order reversed
in seed 2. The exploratory contrasts pair seed indices across methods, which does not imply that
different trainers used identical random streams.

| Tracker | Flat controls | Core passes | 95% interval | Lost / gained vs flat | Loss given flat success |
| --- | ---: | ---: | ---: | ---: | ---: |
| XMimic | 768 / 768 | 3,681 / 6,144 | 58.41–61.33% | 2,463 / 0 | 40.09% |
| MimicNow | 768 / 768 | 3,801 / 6,144 | 60.53–63.19% | 2,343 / 0 | 38.13% |
| PartyMimic | 689 / 768 | 2,223 / 6,144 | 34.28–37.95% | 3,429 / 140 | 62.21% |
| NablaMimic | 750 / 768 | 2,837 / 6,144 | 44.70–47.58% | 3,179 / 16 | 52.98% |
| FlashMimic Sprint-88 | 768 / 768 | 3,035 / 6,144 | 48.02–50.74% | 3,109 / 0 | 50.60% |

Each control is paired with eight courses. A loss is a flat pass followed by a terrain failure,
and a gain is a terrain pass paired with a flat failure. Conditional loss uses only pairs where the
flat control passed. A terrain pass requires progress, sustained obstacle loading, a stable finish
and tracking accuracy as well as survival. The flat controls use the same route, tracking and
finish checks without the obstacle requirement.

The intervals resample 203 recording suffix groups 2,000 times, keeping paired outcomes together.
They describe variation across these proxy groups conditional on the observed training seeds and
course instances. Suffixes cannot establish independent subjects. There is no adjustment for
multiple exploratory comparisons.

## What stops the robot on stairs?

On three 10 cm steps the main failure was losing stability on the way up and contacting the
stairs outside the sole on the way down. Each row pools 3,840 attempts over all five methods and
three seeds at 30 minutes. A trial can cross the gate and still terminate early.

| Course | Completed the window | Reached the gate | Passed all checks | Non-sole contact was the only failed check |
| --- | ---: | ---: | ---: | ---: |
| Up 4 cm | 3,370 | 3,473 | 2,022 | 759 |
| Up 10 cm | 506 | 1,004 | 86 | 78 |
| Down 4 cm | 3,828 | 3,829 | 3,585 | 19 |
| Down 10 cm | 3,768 | 3,822 | 1,467 | 1,627 |

- **Climbing.** On the 10 cm ascent the height or tilt guard stopped 3,334 trials. Of those,
  508 had already crossed the gate. Counting a first crossing alone would credit many unstable trials.
- **Descending.** On the 10 cm descent, 1,995 trials failed first on at least 20 N of external
  contact outside the sole spheres. This can include a shin or ankle collision while the robot
  remains upright. A further check found that 368 of those trials also failed another condition.

We added a [post hoc sensitivity check](contact-sensitivity.csv) after seeing the contact counts.
Ignoring just the non-sole scoring rule on the same trajectories would raise the 10 cm descent
rate from **38.20% to 80.57%**, but the ascent rate from **2.24% to 4.27%**. The original
collision forces still shaped the simulated motion. The primary scores retain this check.
A useful follow-up would test intermediate riser heights on fresh courses and separate
pre-gate stops from non-sole impacts on otherwise stable descents.

## Foot support and pose accuracy

| Tracker | Supported stances / loaded stances | Fraction | Slip (cm/s) |
| --- | ---: | ---: | ---: |
| XMimic | 31,428 / 50,512 | 62.22% | 17.93 |
| MimicNow | 31,279 / 50,507 | 61.93% | 17.33 |
| PartyMimic | 30,692 / 62,060 | 49.46% | 27.11 |
| NablaMimic | 23,239 / 46,370 | 50.12% | 15.60 |
| FlashMimic Sprint-88 | 31,604 / 59,416 | 53.19% | 23.87 |

These 30-minute core diagnostics include failed attempts up to termination. A stance lasts at least
three loaded samples. Peak support means at least 12 of 15 geometric sole samples are within 1 cm
of the surface at peak load. Slip weights contact-point tangential speed by normal force. Early
termination changes exposure to contacts, so these columns alone cannot determine traversal quality.

A pose comparison requires 20 motion IDs per scene on which all methods and all three seeds pass both
the course and the matched flat control. Only the 5° slope (79) and the 4 cm descent (162) met that
threshold on the eight core scenes. The aggregate withholds the combined core pose mean.
The dashboard shows the eligible individual scenes.

## Design and evidence

- We screened the full **129,514-motion BONES** inventory before running the policies. Of 2,733
  eligible motions in 1,037 groups, 256 distinct groups contributed one two-to-four-second window
  each, balanced over four speed quartiles. Each of the 13 physical scenes passed all 256 spawn checks.
- The seed 1 pilot has **11,520** primary trials, including flat controls. The three-seed final
  panel includes this pilot, with 34,560 primary and 15,360 supplementary trials. The earlier
  cutoffs bring the total to **149,760**. Each of the eight nonflat core courses receives equal
  weight. The two rough surfaces and two box courses are separate probes.
- We checked all 11,520 flat window replays against the scalar v1 evaluator on the same aligned
  inputs. These controls do not repeat full-library certification. The five methods share the
  original flat references, robot and dynamics. There was no terrain training or checkpoint search.
  Across 45 exports the maximum absolute discrepancy on the ONNX parity fixtures was 4.11 × 10⁻⁶.
- [Study generation](../../tools/terrain_study.py) matches the 45 export hashes and clocks to
  [the checkpoint inventory](../mjwarp_g1/curve.csv) and the final run evidence to
  [CPU receipts](../mjwarp_g1/budget30.csv) and [the five-tracker study](../flashmimic_g1_v1/).
  All terrain results come from CPU MuJoCo.

## Verify and explore

Run from the repository root after the [CPU setup](../../README.md#start-on-cpu).

```bash
source .venv/bin/activate
S=benchmarks/terrain_g1_dev_v1
mplay terrain verify "$S"
mplay terrain dashboard "$S" --out runs/terrain-study.html
python -m tools.terrain_study "$S" --out runs/terrain-figures
```

Open `runs/terrain-study.html` offline to select the time limit, terrain and tracker pair.
The aggregate supports arithmetic checks and figure regeneration. The
[protocol and private replay instructions](../../docs/terrain.md) cover selection,
contact measurement, paired uncertainty, recovery and reproduction of the sensitivity check.
Keep the motion store, identifiers, policies, per-window traces and trial inspector private.
