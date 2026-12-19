# Stage 0 pilot: do frames on the true transitions help Qwen3-VL-2B?

The pilot answers one question before you build anything else: **if we give the model frames
exactly on the transitions it missed, does it get the answer right more often than if we give it
the same number of random extra frames?**

## Files

| File | What it does |
|---|---|
| `gen_pilot.py` | 2D generator: shell game (3 identical cups) and box counter (blocks in/out of an opaque box). Writes JPEG frames at 10 fps plus `meta.json` with exact transition times, and an `index.jsonl`. |
| `repcount_prep.py` | Converts RepCount Part A videos + annotation CSV into the same format (each repetition = one transition). |
| `pilot_run.py` | Runs Qwen3-VL-2B on every clip under each condition and appends results to a JSONL (resumable). `--dry-run` tests the plumbing with no model. |
| `analyze.py` | Per-condition accuracy, paired bootstrap (oracle vs random), the u16 coverage x correctness split, and the pilot verdict. |
| `check_vstat.py` | Not part of the pilot. Finds VSTAT questions whose videos are missing and writes a filtered QA file (plus a `_missing.json` list), so VSTAT's lmms-eval doesn't hang. |
| `paths.py` | Default locations (`DATA_ROOT`, `RESULTS_ROOT`) and RepCount auto-discovery. |
| `run_pilot.sh` | One command per step (see below). |
| `requirements.txt` | Lower-bound pins meant for the existing `vstat` env: `pip install -r requirements.txt` (no `-U`). |

## Setup (reusing the VSTAT env)
```bash
conda activate vstat
pip install -r stage0/requirements.txt
python -c "import transformers; print(transformers.__version__)"   # must load Qwen3-VL
```

## Missing data
- **Pilot clips:** `pilot_run.py` skips any clip whose frames folder is missing or empty (and lists
  them at the end), and uses only the frames on disk if a clip was partially written.
  `repcount_prep.py` skips videos it can't open.
- **VSTAT (separate from the pilot):**
  `run_pilot.sh vstat`, then `export VSTAT_QA_PATH=<data>/vstat/vstat_qa_available.json` for lmms-eval.
  It prints available/total per source. Check the printed sample paths match a real entry,
  since the QA schema isn't documented. Keep `vstat_qa_available_missing.json` to report
  exclusions (and to email the authors for the missing clips).

## Conditions (all start from 16 uniform frames)

| Name | Frames | Role |
|---|---|---|
| `u16`, `u24`, `u32` | uniform 16 / 24 / 32 | budget curve |
| `r24`, `r32` | u16 + 8 / 16 random extra | "just more frames" control |
| `o24`, `o32` | u16 + 8 / 16 frames on gold transitions (uncovered ones first) | oracle acquisition ceiling |
| `text` | none; exact event transcript as text | reasoning ceiling |

Frames are passed as timestamped images (`t=3.2s` + image), so irregular sampling needs no special handling.

## Layout and steps

The scripts find everything themselves, assuming `data/` sits next to `stage0/`:
```
<parent>/
├── stage0/            this code (results go to stage0/results/)
└── data/
    ├── Repcount/      any wrapper works, e.g. Repcount/LLSP/annotation/valid.csv + video/valid/
    ├── vstat/
    ├── gen_pilot/     created by step 1
    └── repcount_valid/ created by step 1
```
If `data/` lives elsewhere: `export DATA_ROOT=/abs/path/to/data` (and optionally `RESULTS_ROOT`).
On a pre-Ampere GPU (T4/V100), change `torch.bfloat16` to `torch.float16` in `pilot_run.py`.

| Step | Command | Where |
|---|---|---|
| 1. Data | `bash stage0/run_pilot.sh data` | CPU. 600 generator clips (300 per scene) + RepCount val frames |
| 2. VSTAT check | `bash stage0/run_pilot.sh vstat` | CPU. Independent of the pilot |
| 3. Plumbing test | `bash stage0/run_pilot.sh dry` | CPU, no model |
| 4. Smoke test | `bash stage0/run_pilot.sh smoke` | GPU, 20 clips; read `raw` in `results/smoke.jsonl` |
| 5. Full pilot | `bash stage0/run_pilot.sh full` | GPU; resumes if interrupted |
| 6. Verdict | `bash stage0/run_pilot.sh analyze` | CPU; `THRESHOLD=5` by default |

Each script also runs on its own with overrides, e.g. `python stage0/repcount_prep.py --csv ... --videos ...`
or `python stage0/gen_pilot.py --n 50`. Re-running a data step overwrites its `index.jsonl`.
Clip folders are stored relative to their index, so `data/` can be generated on a laptop and copied
to the GPU machine.

## Reading the result (`analyze.py` prints one verdict per task)

- **A: oracle beats random by >= threshold with CI above 0.** Missed transitions matter.
  Keep `search` + `verify` as the core actions.
- **B: oracle doesn't beat random, but `text` is >= 20 points above the best frame condition.**
  The model sees the transitions but misreads them. Put the weight on `verify`'s structured
  before/after query and on transition-log SFT.
- **C: neither.** The 2B model can't use the evidence at all; the error-attribution study
  becomes the main deliverable.

Also look at the u16 bucket lines: the `covered=False correct=False` row with `fixed_by_o24`
much higher than `fixed_by_r24` is the single most important number for the project.

## Things to keep fixed

- **Agree the threshold before running** (default 5 points; this is decision D12).
- **Pilot seeds (900000+) never reappear** in SFT / rollout / val / test (seed ranges in `gen_pilot.py`).
- **VSTAT is not in the pilot.** It has no transition times, so oracle frames are impossible there;
  only its uniform smoke test runs, and no settings are chosen from it.
- If the shell game is at chance under every condition, including `o32`, make it easier for the
  pilot (`--max-events 5 --min-dur 0.6`) rather than concluding immediately: you want to know
  whether the model can use transition frames at all.
