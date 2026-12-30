# Which failures does a delay test miss?

The benchmark measures nominal control, a fixed 20 ms command delay
and randomized dynamics on the same motions. A fixed delay and a
randomized rollout can have similar failure counts on different
motions. This study compares their outcomes for the same policies.

We specified the following comparison after reading the BONES failure
counts by condition and their three-seed totals, before tabulating
which nominal successes failed both tests. The same comparison applies
to Full-323K. Use the last eligible saves of every method with all
three formal seeds. Keep recipes and training libraries separate.

## Count policy and motion pairs

For each method take the nominal successes of each seed. Count each
policy and motion pair once. The same motion can contribute up to
three pairs. Report how many pairs failed only with the fixed delay,
only with randomized dynamics, under both or under neither.

The primary quantity is the fraction of new failures under randomized
dynamics that the fixed delay missed. Divide the randomized-only count
by the sum of that count and the count failing both. Pool the counts
before dividing. Keep the raw counts and the three individual results.
Leave the fraction undefined when the denominator is zero. For the
reverse question use delay-only failures over all new failures under
the fixed delay.

## Count distinct motions

As a separate check, require a motion to pass nominal control at
**all three seeds** of the same method. Count each such motion once.
Repeat the four-way comparison using failures in at least one, at
least two and all three seeds. A motion meeting both criteria need
not fail on identical seeds in the two tests. Published results must
distinguish this motion-level comparison from the paired policy counts.

## Limits of the comparison

The randomized condition changes gains, friction and action delay
together. Each motion has one repeatable perturbation schedule shared
across training seeds. This check measures the additional failures
found by each test. It cannot isolate a cause, estimate an independent
per-trial failure probability or establish safety on a real robot.
The comparison uses completed replays and has no effect on scoring.
