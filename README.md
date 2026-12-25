# GPU Power Forecasting

**Neutrino project · Stage: Spark**

Predicting the power and energy a GPU kernel will draw, from features available without
running that kernel at every configuration.

> **Scoping assumption — confirm before any work starts.** This repo is set up for
> *per-kernel power/energy prediction from profiler counters and kernel features*, in the
> line of Braun et al. and Dutta et al. below. If what you meant was something else —
> time-series forecasting of datacenter or node power, power prediction inside a
> cycle-level simulator, or DVFS frequency selection as the primary output — say so and
> the question, baselines and metric below change accordingly.

---

## The question

> Can a model trained on cheaply-collected profiler counters from a single GPU predict a
> kernel's average power within a useful error bound at DVFS states it was never profiled
> at, and does it stay accurate on kernels outside its training set?

A result that would answer "no": the model's error on held-out *kernels* (not just held-out
runs) is no better than a simple occupancy-and-frequency regression, or it exceeds the
~5% band that published per-kernel power models report.

## Why it matters

Power is now the binding constraint on accelerator deployment. A model that predicts a
kernel's power before it runs lets a scheduler or compiler choose a frequency, a kernel
variant or a device without measuring every combination — the measurement space is the
cross product of kernels, input sizes and DVFS states, and it is far too large to sweep.
Published models reach low error on power but are usually validated on the same benchmark
families they were trained on, and cross-kernel generalisation is where they are weakest.

## Honest feasibility note

The hardware on hand is a Windows laptop with no Linux machine and no Jetson board. Before
this becomes a build project, Probe has to establish:

1. Which NVIDIA GPU is in the laptop, and whether NVML exposes power draw on it
   (`nvidia-smi --query-gpu=power.draw --format=csv` — many laptop and consumer parts
   report nothing useful, and `GeForce` cards generally do not allow DVFS locking).
2. Whether Nsight Compute will collect the needed counters on that part without admin
   driver flags.
3. If either fails, whether the project runs on an existing public dataset instead of new
   measurements, or on a free cloud GPU session.

**This is the cheapest test that can kill the project and it should come first.** It takes
hours, not days.

## Status

| Item | State |
|---|---|
| Stage | Spark |
| Scoping | **Unconfirmed — see assumption above** |
| Papers read closely | 0 / 5 required to pass the Scout gate |
| Measurement path | Unverified (see feasibility note) |
| Baseline | Not yet fixed |
| Metric | Not yet fixed — likely MAPE on held-out kernels |
| Stop rule | Not yet written |
| Target venue | Not yet chosen (decide by end of Probe) |

See [`brief.md`](brief.md) for the one-page plan and [`log.md`](log.md) for dated progress.

---

## Reference papers

Links below were opened and confirmed to resolve. Claims are taken from abstracts and
quoted passages found in search; **none of these has been read in full yet**.

### Closest prior work — counter-based power prediction

| Paper | Venue | Why it is close |
|---|---|---|
| Braun et al. — *A Simple Model for Portable and Fast Prediction of Execution Time and Power Consumption of GPU Kernels* | TACO 2021 · [arXiv:2001.07104](https://arxiv.org/pdf/2001.07104v3.pdf) | **Nearest work.** Random-forest model over 189 compute kernels from Parboil, Rodinia and Polybench-GPU; reports 1.84–2.94% error for power across five GPUs, with prediction latency of 15–108 ms. This is the error bar to beat or match. |
| Dutta, Adhinarayanan & Feng — *GPU Power Prediction via Ensemble Machine Learning for DVFS Space Exploration* | CF 2018 · [PDF](https://synergy.cs.vt.edu/pubs/papers/dutta-gpu-power-prediction-cf18.pdf) | Predicts power at DVFS states the kernel was not profiled at — the same framing as this project. Compares ML techniques with Tukey's HSD rather than comparing mean error alone. |
| Liu et al. — *Understanding GEMM Performance and Energy on NVIDIA Ada Lovelace: A Machine Learning-Based Analytical Approach* | 2024 · [arXiv:2411.16954](https://arxiv.org/html/2411.16954v1) | Random-forest multi-output regression on a single consumer card (RTX 4070), with a full profiling pipeline. Closest to the hardware situation here. |
| Nunez-Yanez, Nikov, Eder & Hosseinabady — *Run-Time Power Modelling in Embedded GPUs with Dynamic Voltage and Frequency Scaling* | arXiv preprint 2020; PDF header indicates PARMA-DITAM'20 · [arXiv:2006.12176](https://arxiv.org/pdf/2006.12176.pdf) | Models the frequency and **temperature** dependence explicitly — a term most counter-based models drop, and one that matters on a thermally-limited laptop. |
| Alnori, Djemame & Alsenani — *Agnostic Energy Consumption Models for Heterogeneous GPUs in Cloud Computing* | Applied Sciences 14(6), 2024 · [PDF](https://eprints.whiterose.ac.uk/id/eprint/211897/7/applsci-14-02385.pdf) | Shows hybrid inputs (counters + GPU and memory utilisation) improving a DNN power model by ~8% over counters alone — a concrete feature-set ablation to replicate. |

### Simulator-side power models (the other approach to the same problem)

| Paper | Venue | Link |
|---|---|---|
| Kandiah et al. — *AccelWattch: A Power Modeling Framework for Modern GPUs* | MICRO 2021 · [PDF](https://paragon.cs.northwestern.edu/papers/2021-MICRO-AccelWattch-Kandiah.pdf) · [artifact](https://github.com/accel-sim/accel-sim-framework) · [site](https://accel-sim.github.io/accelwattch.html) | Cycle-level power model validated against a Volta GPU; replaces GPUWattch in GPGPU-Sim 4.0. Can be driven by hardware counters, traces, or a mix. |

### Adjacent, for the motivation section

| Paper | Link |
|---|---|
| *Dynamic GPU Energy Optimization for Machine Learning Training Workloads* | [arXiv:2201.01684](https://arxiv.org/pdf/2201.01684) |
| *Power and Performance Estimation of GPGPUs for CNN workloads* | [arXiv:2102.02645](https://arxiv.org/pdf/2102.02645.pdf) |
| DNN-based DVFS power/performance model across Volta and Ampere | [PDF](https://par.nsf.gov/servlets/purl/10575874) |

### To read, links to confirm at Scout stage

- Leng et al. — *GPUWattch: Enabling Energy Optimizations in GPGPUs* (ISCA 2013)
- Hong & Kim — *An Integrated GPU Power and Performance Model* (ISCA 2010)
- Guerreiro et al. — *GPGPU Power Modeling for Multi-Domain Voltage-Frequency Scaling* (HPCA 2018)

Each one gets a row in [`papers.md`](papers.md) once read.

---

## Repository layout

```
brief.md     one page: question, prior work, baseline, metric, stop rule, risks, venue
log.md       dated entries — what was tried, the result, what it means (failures included)
papers.md    one entry per paper read
src/         profiling harness, feature extraction, models
data/        collected counter traces (raw, never edited in place)
results/     raw data + the script that produces each figure or table
docs/        notes, figures, draft text
```

## Reproducibility rules for this repo

Every reported number records the GPU, driver version, CUDA version, clock state, ambient
conditions, code version and the exact command. Every number is labelled **measured**,
**simulated**, **modelled** or **estimated**. Held-out *kernels*, not just held-out runs,
are the test set — splitting by run inflates accuracy and is the main way models in this
area overstate their results.
