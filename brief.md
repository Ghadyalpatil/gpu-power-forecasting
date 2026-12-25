# Brief — GPU Power Forecasting

*Last updated: 2026-12-26 · Stage: Spark*

> **Scope unconfirmed.** Written for per-kernel power/energy prediction from profiler
> counters. If the intent was node-level time-series forecasting, simulator-side power
> modelling, or DVFS frequency selection, this brief needs rewriting first.

## Question
Can a model trained on cheaply-collected profiler counters from one GPU predict a kernel's
average power within a useful error bound at DVFS states it was never profiled at, and
hold up on kernels outside its training set?

## Closest prior work
**Braun et al.** (arXiv:2001.07104) is the nearest: a random forest over 189 kernels
reporting 1.84–2.94% power error across five GPUs. **Dutta et al.** (CF 2018) predicts
power at unseen DVFS states, which is the same framing. **Liu et al.** (arXiv:2411.16954)
does this on a single consumer card, closest to the hardware available here.

**Difference, in one sentence:** _to be written after reading five papers closely._
Candidate framing: existing models are validated on held-out *runs* of benchmark families
they were trained on; this project tests whether the same features survive a held-out
*kernel* split, and reports where they fail.

## Baseline
To fix. Minimum credible baseline is a linear regression on frequency, occupancy and
memory throughput — a model that beats nothing simple is not a result. The published
random-forest approach is the real target, run on the same data with the same care.

## Metric
To fix. Likely MAPE on average power per kernel launch, on a **held-out-kernel** split,
reported across several random seeds with the spread shown, not the best run.

## Stop rule
**To be written before the Probe experiment runs.**
Draft: if a frequency-plus-occupancy linear baseline is within 2 percentage points MAPE of
the counter-based model on a held-out-kernel split, the counters are not earning their
cost — stop or reshape.

## Risks
1. **No usable measurement path.** The laptop GPU may not report power via NVML and almost
   certainly will not allow DVFS locking. This is the project-killing risk and the Probe
   must resolve it first.
2. **Thermal confounding.** A laptop throttles. Power at a given counter profile will drift
   with temperature across a long sweep, which is exactly what Nunez-Yanez et al. model.
   Any measurement campaign needs a temperature column and a cooldown protocol.
3. **Crowded field.** Counter-based GPU power models are a well-worked area. The
   contribution has to be the generalisation finding, not another regressor.

## Target venue
Not yet chosen. Decide by end of Probe.

## Probe plan — week 1, in order
1. Identify the GPU; check `nvidia-smi --query-gpu=power.draw,clocks.sm,temperature.gpu
   --format=csv -l 1` returns real numbers. *(hours)*
2. Check Nsight Compute collects a counter set on that part without admin driver flags.
   *(hours)*
3. If both pass: write the harness, pick a small kernel set, collect one sweep.
4. If either fails: switch to a published dataset or a free cloud GPU session, and record
   in `log.md` that the measurement path changed and why.
