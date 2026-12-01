# ECE 201C Project 3 · Block diffusion decoding

This fork extends RAPID-LLM to model multiple query positions per decode call, reuse the committed prefix KV cache during refinement, and commit each finalized block in one additional pass.

Open [the final notebook](project3_block_diffusion_final.ipynb) to view the recorded results, tables, and figures. The commands below reproduce the analyses or rerun the simulations for Llama 3.1-8B.

## Install

Run the commands below in Bash with Git and Python 3.12 installed. On macOS, open Terminal and type `bash`. On Windows, use an Ubuntu terminal in WSL.

On Ubuntu 24.04 (including WSL), install the virtual environment package if it is missing:

```bash
sudo apt update
sudo apt install python3.12-venv
```

From a fresh clone, set up the project:

```bash
git clone --branch project3-block-diffusion --single-branch https://github.com/Boyuedu/Rapid-LLM.git
cd Rapid-LLM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt matplotlib nbconvert ipykernel pytest
```

## Experiment inputs

The model template is `configs/model-config/course_project/Llama3.1-8B_inf.yaml`.
The course baselines, Case 1, and the Case 1 extension use the original single-GPU
A100 configuration at `configs/hardware-config/course_project/a100_80GB_1gpu.yaml`.
Case 2 creates two copies of that configuration, one with doubled peak compute
and one with doubled HBM bandwidth.

## Run

| Goal | Command | What runs |
|---|---|---|
| Reproduce all presentation results from simulations | `bash reproduce.sh full` | Runs **142 configurations** in a clean run and generates the figures, tables, and metrics from the simulation outputs. Allow several hours. |
| Review the figures and tables | `bash reproduce.sh review` | Regenerates all figures and tables from the recorded results embedded in the notebook. This mode runs **zero new simulations**. |
| Verify the Case 1 prediction of a 1.18× decode speedup | `bash reproduce.sh quick` | Runs **two simulations** on the original modeled A100 at batch size 64, with a 512-token prompt and 128 output tokens per request. It compares AR and block diffusion (`b=8`, `R=2`) against their recorded decode times and call counts. The remaining figures use recorded data. |

We verified full reproduction from a fresh clone on Ubuntu 24.04.1 LTS with Python 3.12 by running `bash reproduce.sh`.

### What the full run includes

- **Course baselines (12 configurations).** Compares AR and default block diffusion (`b=8`, `R=4`) at batch sizes 1, 16, and 64 and output lengths of 128 and 256 tokens. All runs use a 512-token prompt.
- **Case 1 (2 configurations).** At batch size 64, tests two changes to the default schedule: fewer refinement rounds (`b=8`, `R=2`) or a larger block (`b=16`, `R=4`). Both runs use a 512-token prompt and generate 128 tokens per request.
- **Case 1 extension (120 configurations).** Compares 12 AR baselines with 108 block diffusion configurations across prompt lengths of 2,048, 8,192, and 32,768 tokens and batch sizes of 1, 8, 32, and 64. Decode speed comparisons include only configurations that fit in memory for both methods.
- **Case 2 (8 configurations).** Compares AR and default block diffusion at batch sizes 1 and 64 on two hypothetical A100 variants. One doubles peak compute, and the other doubles HBM bandwidth. Both retain the original 80 GB memory capacity.

The default command `bash reproduce.sh` selects full reproduction, which may take several hours. Run each command from the repository with the virtual environment activated. A simulator run writes to the shared `output/LLM` folder. Run one notebook or command at a time per checkout.

Each mode writes to `project3_results/<mode>/`, including the CSV tables and PNG figures. The launcher executes the notebook cells as Python in their original order. Full and quick modes cache finished simulations by mode, Git revision and configuration. Rerunning the same command resumes completed work. To force a new run after local simulator edits, select a fresh directory, for example `PROJECT3_RESULTS="$PWD/repeat_01" bash reproduce.sh full`.

## Presentation results and supporting outputs

Open [the final notebook](project3_block_diffusion_final.ipynb) to view the project figures and read the explanation for each result. The table below follows the presentation topics and includes additional analyses from the notebook. Generated file paths are relative to `project3_results/<mode>/`, where `<mode>` is `review`, `quick`, or `full`.

| Order | Presentation result | Figure(s) | Supporting data |
|---|---|---|---|
| 1 | Baseline latency across batch sizes and output lengths | `baseline_latency.png` | `baseline.csv` |
| 2 | Baseline decode speedup and mean time per call | `baseline_speedup_and_call_cost.png` | `baseline.csv` |
| 3 | Case 1 · Fewer rounds versus larger blocks at batch 64 | `case1_decode_time.png` | `case1_short.csv` |
| 4 | Case 1 validation · Refinement steps and latency | Published H200 measurements from [Amin et al. (2026), Fig. 3](https://arxiv.org/abs/2608.23807) | Modeled A100 decode times and call counts in `case1_short.csv` |
| 5 | Case 1 extension · Largest tested refinement count that still beats AR | `case1_sweep/refinement_budget.png` | `case1_sweep/refinement_budget.csv`, `case1_sweep/all_runs.csv` |
| 6 | Case 1 extension · Decode latency, throughput, and peak memory at 2K, 8K, and 32K prompt lengths | `case1_sweep/metrics_S2048.png`, `case1_sweep/metrics_S8192.png`, `case1_sweep/metrics_S32768.png` | `case1_sweep/all_runs.csv` |
| 7 | Case 1 extension · First tested batch size at which AR matches or beats block diffusion | See CSV table | `case1_sweep/first_ar_catchup_batch.csv` |
| 8 | Case 2 · Effect of doubling peak compute or HBM bandwidth | `case2_hardware_speedup.png` | `case2_summary.csv` |

**AR timing check.** At `q=1`, all six AR configurations matched the previously recorded baseline decode times. The full run writes the reproduced decode times to `project3_results/full/baseline.csv`.

**Reading the Case 1 validation slide.** The published H200 figure shows that requests with fewer denoising steps had lower mean end-to-end latency. In our A100 simulation, reducing refinement from four to two rounds per block reduced total decode calls from 80 to 48 and modeled decode time from 3.268 s to 1.961 s (40%). The comparison checks whether latency changes in the same direction. To reproduce the A100 numbers, run `bash reproduce.sh full` and open `project3_results/full/case1_short.csv`.

## Key results

| Experiment | Main finding |
|---|---|
| Case 1 · Block schedule | At batch 64 with a 512-token prompt, reducing refinement from 4 to 2 rounds at block size 8 changed decode speedup over AR from 0.71× to 1.18×. |
| Case 1 extension · Refinement budget | At a 2,048-token prompt and block size 16, the largest tested round count that beat AR fell from 8 at batches 1 and 8 to 4 at batch 32 and 2 at batch 64. |
| Case 2 · Hardware sensitivity | At batch 64 with the default schedule, doubling compute raised diffusion’s decode speedup over AR from 0.707× to 0.879×. Doubling HBM bandwidth lowered it to 0.560× because AR benefited more. |

**Decode speedup over AR** is the AR decode time divided by the block diffusion decode time on the same workload and hardware. A value above 1× means block diffusion is faster.

**Hardware speedup** compares the same decoding method on two hardware configurations. It is the decode time on the original A100 divided by the decode time on the hardware variant.

---

# RAPID-LLM (course branch)

RAPID-LLM estimates how long a large language model takes to run on given hardware, and how much
GPU memory it needs. It does not run the model. It turns the model shape (layers, hidden size,
heads, experts) into matrix multiplications and other operations, prices each one from the GPU's
compute rate and memory bandwidth, adds communication time when several GPUs work together, and
adds everything up.

This course branch runs on the analytical backend. This file covers setup, running a config and
how RAPID-LLM prices a decode step. For the course projects, read
[COURSE_README.md](COURSE_README.md): the helpers we added and where to start in the code.

## Setup (Python 3.12)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
pytest -q                           # should pass
```

## Running one config

```bash
python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
                   --model_config configs/model-config/course_project/Llama3.1-8B_inf.yaml
```

Results go to `output/LLM/`: `LLM_inference_results.txt` repeats the summary, and
`memory-summary/memory_capacity_comparison.txt` gives the prefill, decode and maximum peak memory
per GPU. The lines that matter on screen:

```
[decode] sample step 0: seq_len=1025, time=0.0121s
[decode] sample step 1023: seq_len=2048, time=0.0122s
[prefill] time: 0.0661s, [decode] time: 12.4618s, [total] time: 12.5279s
[kv-cache] prefill_store=0.1 GiB, decode_store=0.1 GiB, decode_fetch=192.0 GiB
LLM time to first token: 0.08s
Aggregate decode throughput tok/s (batch=1, replica_count=1): start=82.40, mid(token 512)=82.17, end=81.94
```

- `sample step`: one decode step (one new token for every sequence) at that context length.
- `prefill` processes the prompt once; `decode` generates all output tokens; time to first token
  is prefill plus the first decode step.
- `kv-cache`: key/value bytes written in prefill and decode and read in decode. `tok/s`: tokens
  per second over the whole batch at the start, middle and end of decoding.

## Configs

Put all your settings in the model config. The hardware configs are shared: do not edit them.

`configs/model-config/course_project/` holds the four project models, and
`configs/hardware-config/course_project/` the GPUs used in the course.

| Model config | What it is |
|---|---|
| `course_project/qwen3_30b_a3b_inf.yaml` | Qwen3-30B-A3B, mixture of experts (Project 1) |
| `course_project/gemma_3_4b_inf.yaml` | Gemma 3 4B text model with sliding window (Project 2) |
| `course_project/Llama3.1-8B_inf.yaml` | Llama-3.1-8B, dense (Project 3) |
| `course_project/mimo_7b_inf.yaml` | MiMo-7B base model, dense (Project 4) |
| `Llama3.1-70B_inf.yaml`, `Llama3.1-405B_inf.yaml` | larger dense Llama models |
| `DeepSeekV3_inf.yaml`, `GLM4.7_358B_inf.yaml` | large mixture-of-experts models |
| `minicpm3_4b_inf.yaml` | a small dense model with MLA attention |

| Hardware config | What it is |
|---|---|
| `course_project/a100_80GB_1gpu.yaml` | one A100 80 GB (all project evaluations) |
| `course_project/a100_80GB.yaml` | two A100 80 GB, tensor parallel (tp: 2) |
| `course_project/H100_SXM5_80GB.yaml` | one H100 SXM5 80 GB |
| `waferscale_20v100_80hbm.yaml` | 20 V100-class GPUs in one node, tensor parallel |

The Gemma file is refused until Project 2 is done; delete its `window:` block to run it as a dense
model. Units: in the YAML files `GB` means 2^30 bytes (as a bandwidth, 2^30 bytes per second);
latencies are in seconds.

## Changing the inputs

In the model YAML, under `model_param`: `global_batch_size` is the number of sequences served
together (B), `decode_len` the decode (output) tokens per sequence, and `seq_len` the prefill plus
decode tokens; to change only the output length, change both by the same amount. Under
`inference_param`, `sample_every: -1` (the default) prices only the first and last decode step;
`sample_every: N` also prices every Nth step.

Your own inputs (link bandwidth and latency, window size, block size, number of guesses, and so
on) go in a `project_param:` block in the model YAML; see H1 in [COURSE_README.md](COURSE_README.md).

## How a decode step is priced

1. `TimeCalculationLLMInference.calc_total_inference_time` (inference_timing.py) runs prefill
   and peak memory in `calc_time`, then decode in `calc_decode_time`, which hands over to
   `DecodeGraph.build_decode_graph` (simulate_inference_graph.py).
2. `build_decode_graph` picks the sampled steps (`_generate_sample_points`; by default only the
   first and last step), computes the GEMM shapes for the current context length
   (`llm_util.process_decode_gemm_shapes`, which calls `autoregressive_decoder_gemm`) and calls
   `_execute_decode_step`.
3. `_execute_decode_step` makes a fresh timing object and calls `prepare_decode_graphs`
   (inference_timing.py).
4. `prepare_decode_graphs` calls `_build_decode_transformer_results` for a dense layer and, for
   MoE models, an MoE layer. Each call returns a table of operations (`qkv_proj`, `attention`,
   `ffn1`, ...) and a `node_breakdown` holding the per-layer time `transformer_time_f` and the
   output-head time `linear_softmax_f`.
5. `_prepare_execution_graphs` (train_timing.py) turns these into a graph of layers
   (simulate_train_graph.py), and `LLMExecutionDispatcher.run` (llm_execution.py) returns the
   step time.
6. `_integrate_decode_samples` joins the sampled steps with straight lines (trapezoid rule) to
   get the total decode time.

Peak memory: `calc_time` calls `MemoryEstimator.build_memory_data` (memory_estimation.py) for
weights, KV cache and activations, then `simulate_peak`, which replays the layer graph
(simulate_train_graph.py). Going over the GPU's memory prints a warning; it does not stop the run.
