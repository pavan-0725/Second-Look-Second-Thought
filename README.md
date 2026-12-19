<div align="center">

# Second Look, Second Thought
### Evidence Search and Event Verification for Repairing Transition Logs in Visual State Tracking

**Pavan Kumar Sathya Venkatesh · Rishiraj Girmal**

University of Massachusetts Amherst · COMPSCI 670 (Computer Vision), Fall 2026

</div>

<p align="center"><img src="assets/teaser.png" width="100%"></p>

**TL;DR.** Video-language models fail at *visual state tracking*: answering "how many / where / what state"
**after** a sequence of events. We make the model write a timestamped **event log** that a rule **replays** into
the final state, so every error traces to a *missed*, *misperceived*, or *mis-combined* event. Each error type has
its own correction: **search** for more frames, **verify** a logged event on dense frames, or **replay** the log.
On synthetic videos with distracting motion, search followed by verification raises accuracy from 30.0% to
71.0% (Qwen3-VL-2B), and is 43–45 points above naive fine-tuning on three backbones.

## Overview

<p align="center"><img src="assets/method.png" width="100%"></p>

1. **Event log + replay.** The fine-tuned model reads 16 timestamped frames and writes a JSON log of the events it
   sees (`{"events": [{"t": 3.2, "event": "add"}, ...], "state": 2}`); a fixed rule replays the log into the
   final state.
2. **Corrections.** *Search* adds 8 frames at change points of the video and rewrites the log; *verify* checks one
   logged event on ≤12 consecutive frames and edits the log; *replay* recomputes the state; *stop*.
3. **Measured gains.** Every correction is executed from the same first attempt and scored against exact event
   times (fix rate, harm rate, cost).
4. **Controller.** A gradient-boosted regressor predicts each correction's gain from features of the attempt and
   picks `argmax gain − λ·cost`.
5. **Data.** A procedural 2D generator (box counting, colored cups) with exact event times and optional
   distractor motion; the model is fine-tuned only on clean synthetic clips.

## Results

**Synthetic test** (200 clips with distractors; accuracy %, cost in units of the first attempt):

| Method | Qwen3-VL-2B | Molmo2-4B | LLaVA-OV-7B | Cost (Qwen) |
|---|:-:|:-:|:-:|:-:|
| Untrained, direct answer (u16) | 26.0 | 25.0 | 19.5 | – |
| Naive fine-tuning, direct answer (u16) | 27.5 | 31.5 | 32.5 | – |
| Fine-tuned, log + replay (u16) | 30.0 | 29.0 | 29.0 | 1.00 |
| + 8 change-point frames (c24) | 56.5 | 72.5 | 57.0 | 1.76 |
| Always search | 55.0 | 73.5 | 71.0 | 2.81 |
| **Search → verify all** | **71.0** | **74.5** | **77.5** | 3.50 |
| Learned controller | 54.0 | 72.5 | 71.0 | 2.77 |
| Frames on the true events (o24, oracle) | 83.5 | 97.5 | 62.0 | 1.82 |

**Real video (honest negatives).** On VSTAT (1,472 questions), fine-tuning on synthetic data changes direct-answer
scores by −1.0 to +2.0 points (Qwen3-VL-2B 29.5 → 28.5), all below the most-common-answer baseline (37.8). On
VSTAT's event-counting questions, log + replay scores below answering directly (13.6 vs. 25.3 MRA): the model logs
motion rather than the counted event. On RepCount, exact counts stay near the floor (≤ 9.9%). The learned
controller matches always searching, since almost all synthetic first-attempt errors are missed events.

## Repository structure

```
stage0/            pilot code: 2D generator v0, Qwen3-VL runner, parsers, pilot analysis (paths.py: data/results roots)
stc/
  gen/             procedural 2D generator (box, colored cups, optional distractors), splits by seed range
  model/           backends (Qwen3-VL-2B, Molmo2-4B, LLaVA-OneVision-7B), runner, prompts, parser
  core/            frame sampling (u/r/c/o), change score, replay, actions (search/verify/replay/stop), metrics
  sft/             fine-tuning data, LoRA training, checkpoint freezing
  controller/      rollouts (depth 1 and 2), features, controller training
  experiments/     evaluation and analysis
  tests/           unit tests (CPU)
assets/            figures for this README
requirements.txt
```

## Installation

```bash
conda create -n stc python=3.10 -y && conda activate stc
pip install -r requirements.txt
python -m pytest -q stc/tests                      # CPU only, ~20 s
```

Molmo2-4B needs a separate environment with `transformers==4.57.1 einops torchvision`. All experiments were run
on a single NVIDIA A100-80GB.

## Data

| Dataset | Use | How to get it |
|---|---|---|
| Synthetic (ours) | fine-tuning, controller, synthetic test | generated from fixed seed ranges (step 1 below) |
| RepCount Part A | zero-shot transfer (test) | official LLSP release → `$DATA_ROOT/Repcount/LLSP/{annotation,video}/test` |
| VSTAT | transfer (run once) | Hugging Face `nyu-visionx/VSTAT` → `$DATA_ROOT/vstat/data/vstat/` |

## Reproducing the results

Every command runs from this folder. Data and outputs go to `$DATA_ROOT` and `$RESULTS_ROOT`
(defaults: `../data` and `stage0/results`, see `stage0/paths.py`). Most scripts accept `--dry-run`
(no model; perfect perception) and `--limit N` (first N clips per scene) for quick checks.

```bash
export DATA_ROOT=$PWD/data RESULTS_ROOT=$PWD/results
R=$RESULTS_ROOT; C=checkpoints/sft_v1
```

### 1. Synthetic data (CPU)

```bash
python -m stc.gen.make_split --scene all --split all              # clean splits, frames + change.npy per clip
for sp in rollout val test; do for s in box colorcups; do
  python -m stc.gen.make_split --scene $s --split $sp --distractors   # *_dx versions (same seeds and events)
done; done
```

### 2. Fine-tuning

```bash
python -m stc.sft.build_sft_data --split sft --n 8000 --out-name train     # -> $DATA_ROOT/sft/train.jsonl
python -m stc.sft.build_sft_data --split val --n 400 --out-name val
python -m stc.sft.train_lora --train $DATA_ROOT/sft/train.jsonl --val $DATA_ROOT/sft/val.jsonl --out $C --epochs 2

# validation check (untrained vs fine-tuned), then freeze the checkpoint
python -m stc.experiments.eval_val --tag base --kinds probe verify log oneshot --out $R/val_base.jsonl
python -m stc.experiments.eval_val --tag sft_v1 --adapter $C/adapter --kinds probe verify log --out $R/val_sft_v1.jsonl
python -m stc.experiments.analyze_val $R/val_sft_v1.jsonl --gate --base $R/val_base.jsonl
python -m stc.sft.freeze --ckpt $C
```

### 3. Where the model looks: u16 / r24 / c24 / o24 on validation

```bash
python -m stc.experiments.eval_val --tag sft_v1 --adapter $C/adapter --suffix _dx --kinds verify log \
    --log-conds u16 r24 c24 o24 --out $R/val_sft_v1_dx.jsonl
python -m stc.experiments.analyze_pilot $R/val_sft_v1.jsonl $R/val_sft_v1_dx.jsonl
```

### 4. Rollouts and controller

```bash
python -m stc.controller.rollouts --split rollout --suffix _dx --limit 150 --adapter $C/adapter --out $R/rollouts_v1_dx.jsonl
python -m stc.controller.rollouts --split val --suffix _dx --limit 75 --adapter $C/adapter --out $R/rollouts_val_v1_dx.jsonl
python -m stc.controller.depth2 --adapter $C/adapter --depth1 $R/rollouts_v1_dx.jsonl        # -> rollouts_d2_v1_dx.jsonl
python -m stc.controller.depth2 --adapter $C/adapter --depth1 $R/rollouts_val_v1_dx.jsonl
python -m stc.controller.analyze_rollouts $R/rollouts_v1_dx.jsonl $R/rollouts_val_v1_dx.jsonl
python -m stc.controller.train --train $R/rollouts_v1_dx.jsonl --val $R/rollouts_val_v1_dx.jsonl \
    --out checkpoints/controller_v1_dx.pkl                                              # chooses alpha, lambda on val
```

### 5. Synthetic test (run once)

```bash
T="--split test --suffix _dx --limit 100"
python -m stc.controller.rollouts $T --adapter $C/adapter --out $R/rollouts_test_v1_dx.jsonl
python -m stc.controller.depth2 --adapter $C/adapter --depth1 $R/rollouts_test_v1_dx.jsonl
python -m stc.experiments.eval_val $T --tag sft_v1_test --kinds log --log-conds u16 u24 r24 c24 o24 \
    --adapter $C/adapter --out $R/test_sft_v1_dx.jsonl                                  # frame baselines
python -m stc.experiments.eval_val $T --tag sft_v1_direct --kinds oneshot --adapter $C/adapter \
    --out $R/test_sft_direct_dx.jsonl                                                   # naive fine-tuning
python -m stc.experiments.eval_val $T --tag base_test --kinds oneshot --out $R/test_base_dx.jsonl   # untrained
python -m stc.experiments.analyze_test --rollouts $R/rollouts_test_v1_dx.jsonl \
    --depth2 $R/rollouts_test_d2_v1_dx.jsonl --baselines $R/test_sft_v1_dx.jsonl \
    --controller checkpoints/controller_v1_dx.pkl --untrained $R/test_base_dx.jsonl \
    --naive $R/test_sft_direct_dx.jsonl --json $R/test_summary_v2_dx.json
python -m stc.experiments.plots $R/test_summary_v2_dx.json --out $R/figures
```

### 6. RepCount (zero-shot transfer)

```bash
(cd stage0 && python repcount_prep.py --split test)                   # frames at 10 fps -> $DATA_ROOT/repcount_test
python -m stc.experiments.repcount_fill_gaps $DATA_ROOT/repcount_test/index.jsonl
python -m stc.experiments.repcount_change $DATA_ROOT/repcount_test/index.jsonl
I="--index $DATA_ROOT/repcount_test/index.jsonl --log-conds u16 u24 r24 c24 o24"
python -m stc.experiments.eval_val $I --tag base --kinds repcount --out $R/repcount_test_base.jsonl
python -m stc.experiments.eval_val $I --tag sft_v1 --adapter $C/adapter --kinds repcount log --out $R/repcount_test_sft_v1.jsonl
python -m stc.experiments.analyze_repcount $R/repcount_test_base.jsonl $R/repcount_test_sft_v1.jsonl
```

### 7. VSTAT

```bash
python -m stc.experiments.vstat_filter                   # drop questions whose video is unavailable
python -m stc.experiments.vstat_eval prep                # 16 uniform frames per video (add --k 32 / --k 64 for more)
python -m stc.experiments.vstat_eval run --tag base --order random --out $R/vstat_base.jsonl
python -m stc.experiments.vstat_eval run --tag sft_v1 --order random --adapter $C/adapter --out $R/vstat_sft_v1.jsonl
python -m stc.experiments.vstat_eval analyze $R/vstat_base.jsonl $R/vstat_sft_v1.jsonl

# the method on event-counting questions (log + replay; no verify, no controller)
python -m stc.experiments.vstat_method route
python -m stc.experiments.vstat_method prep
python -m stc.experiments.eval_val --index $DATA_ROOT/vstat_clips/index.jsonl --tag vstat_method --kinds log \
    --log-conds u16 u24 c24 --adapter $C/adapter --out $R/vstat_method_sft_v1.jsonl
python -m stc.experiments.vstat_method analyze --results $R
```

### 8. Other backbones

The backbone is chosen by `STC_MODEL` (`qwen3vl2b` default, `llavaov7b`, `molmo2_4b`; see `stc/model/backends.py`).
Use a separate results folder and checkpoint per model, then repeat steps 2 (training and freezing), 4, 5 and 7:

```bash
export STC_MODEL=llavaov7b RESULTS_ROOT=$PWD/results/llavaov7b; R=$RESULTS_ROOT; C=checkpoints/llavaov7b/sft_v1
python -m stc.experiments.compare_models --results $PWD/results     # table across models (Qwen at the root)
```

## Citation

```bibtex
@misc{sathyavenkatesh2026secondlook,
  title  = {Second Look, Second Thought: Evidence Search and Event Verification for Repairing
            Transition Logs in Visual State Tracking},
  author = {Sathya Venkatesh, Pavan Kumar and Girmal, Rishiraj},
  note   = {COMPSCI 670 course project, University of Massachusetts Amherst},
  year   = {2026}
}
```

## Acknowledgements

We build on [VSTAT](https://github.com/vision-x-nyu/vstat) and RepCount for evaluation, and on
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [Molmo2](https://huggingface.co/allenai/Molmo2-4B) and
[LLaVA-OneVision](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf) as backbones, fine-tuned with
[PEFT](https://github.com/huggingface/peft) LoRA.
