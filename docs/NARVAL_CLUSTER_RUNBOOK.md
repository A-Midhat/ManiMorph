# ManiMorph Narval Cluster Runbook

This runbook records the verified Narval setup for the 5-robot, 3-task ICRA27
benchmark. It covers environment creation, W&B authentication, validation,
smoke testing, full submission, monitoring, and the failures encountered while
bringing the workflow up.

## Experiment Contract

- Repository branch: `dev/manimorph-v2`
- Python: Alliance `python/3.11` module
- MuJoCo: Alliance `mujoco/3.3.0` module
- Persistent environment: `$SCRATCH/venvs/manimorph-icra27-py311`
- Local wheel cache: `$SCRATCH/wheelhouse`
- Run outputs: `$SCRATCH/manimorph-runs/<run-id>/...`
- W&B destination: `alimidhat62-org/ICRA27-ManiMorph-5R3T`
- Training split: five robots by three tasks; Sawyer is held out
- Matrix: seven methods by two controllers by six seeds, for 84 jobs
- Comparison order: seed, then OSC/JNT controller, then all seven matched methods
- Full-job resources: one full A100 (`gpu:a100:1`), 16 CPUs, 48 GB host RAM,
  and four days per job
- Smoke resources: one 10 GB A100 MIG slice, eight CPUs, and two hours per job

The launcher refuses dirty tracked source, records the exact branch and commit,
creates unique output directories, and refuses to reuse either an existing
campaign manifest or output directory. Jobs are submitted in matched order and
are eligible to start at one-minute offsets from the first job by default. It
does not provide exact PPO resume because optimizer, scheduler, and RNG state
are not all checkpointed.

Run-state markers have strict meanings: `RUNNING` means the job has not reached
a clean exit, `COMPLETED` is written only after `train_ppo.py` returns zero, and
`FAILED` covers ordinary command failures and cancellation signals that Bash
has time to handle. Slurm can kill the process group before cleanup runs, so a
stale `RUNNING` marker must be reconciled with `sacct`, never counted as success.

## Verified Status On 2026-08-14

The cluster workflow has passed both required smoke gates. The first full
84-job submission was immediately aborted before training because it requested
the smoke-sized GPU; the failure and corrected resource contract are recorded
below.

The verified one-job online smoke was:

- Campaign: `icra27-e2e5-20260814T025340Z`
- Slurm job: `886979`
- Source commit: `b7ddc99ee21ba2815838cf090711a1c4ce9e6c23`
- Method/controller/seed: ManiMorph avg-nodes, OSC, seed 1409
- Slurm result: `COMPLETED`, exit `0:0`, elapsed 36 seconds
- W&B run: `4ixu17ux`
- Training result: one PPO update, 64 environment steps, checkpoints and metrics
  saved locally

The verified matched 14-job smoke was:

- Campaign: `icra27-smoke14-staggered-20260814T032331Z`
- Slurm jobs: `888376` through `888389`
- Source commit: `ee37c969475c59a143ea0a9680061b3e7fda009c`
- Coverage: seven methods under OSC and JNT, all at seed 1409
- Slurm result: 14 `COMPLETED`, 14 exit `0:0`, zero failed jobs
- Output markers: 14 `COMPLETED`, zero `FAILED`, zero `RUNNING`
- Artifacts: 14 result JSONs, 14 final weights, 14 final checkpoints, and
  14 provenance records
- W&B: 14 live runs, 14 clean metric-only shutdowns, zero blocked file-transfer
  retries, and zero tracebacks

The first five jobs in the matched smoke spent 6:23 to 9:59 in cold shared-
filesystem startup. The remaining jobs took 23 seconds to 4:32 after caches
warmed. Nine pending jobs were temporarily held and then released during this
diagnosis, so the smoke validates every model/controller path but was not a
fully unattended test of the 14-job start schedule.

| Controller | Method | Slurm job | W&B run |
| --- | --- | ---: | --- |
| OSC | ManiMorph avg-nodes | 888376 | `2t7s8yhk` |
| OSC | ManiMorph all-nodes | 888377 | `florkxl3` |
| OSC | ModuMorph | 888378 | `zi6nv3vg` |
| OSC | MetaMorph | 888379 | `osk66jtb` |
| OSC | PureGNN | 888380 | `2v5v8qh5` |
| OSC | ManiMorph GNN | 888381 | `haw0bhym` |
| OSC | ManiMorph GCN | 888382 | `qpq9dpxr` |
| JNT | ManiMorph avg-nodes | 888383 | `6piadg2o` |
| JNT | ManiMorph all-nodes | 888384 | `woqee9ow` |
| JNT | ModuMorph | 888385 | `knhr9kf1` |
| JNT | MetaMorph | 888386 | `3qwn95lg` |
| JNT | PureGNN | 888387 | `aq58g57d` |
| JNT | ManiMorph GNN | 888388 | `i0sapvdw` |
| JNT | ManiMorph GCN | 888389 | `8z4ww8me` |

All IDs resolve under
`https://wandb.ai/alimidhat62-org/ICRA27-ManiMorph-5R3T/runs/<id>`.

The cluster-hardening commits, in order, were:

| Commit | Purpose |
| --- | --- |
| `960b90c` | Align Alliance package and module versions |
| `fc5a6aa` | Make environment setup resumable |
| `048bc5a` | Move heavyweight Torch checks off the login node |
| `1d7705e` | Verify setup through installed metadata |
| `936f31a` | Make W&B credential preflight nonblocking |
| `c8b2c94` | Pass the canonical repository path into Slurm |
| `5bef041` | Make completion/failure markers authoritative |
| `bafaab3` | Enable W&B through Narval's HTTP proxy module |
| `b7ddc99` | Make W&B metric-only shutdown deterministic |
| `39e9d2b` | Protect campaign manifests and outputs from reuse |
| `ee37c96` | Stagger Slurm job eligibility and record dependencies |

## 1. Connect To Narval

Run from the local machine:

```bash
ssh \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=20 \
  ali62@narval.alliancecan.ca
```

Complete Duo authentication when prompted. The keepalive options reduce idle
disconnects, but all long setup commands should still run in `tmux`.

## 2. Enter And Update The Repository

Run on Narval:

```bash
REPO="$HOME/projects/def-gberseth/ali62/ManiMorph"
cd "$REPO"

git status --short --branch
git pull --ff-only
git rev-parse HEAD
```

The expected branch is `dev/manimorph-v2`. Do not submit if tracked files are
modified. A private GitHub clone requires a Narval SSH public key registered
with GitHub; verify it separately with `ssh -T git@github.com` if pulls fail.

## 3. Load The Runtime Modules

Run from the repository on Narval:

```bash
module purge
module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0

module list
which python
python -c 'import mujoco; print(mujoco.__version__, mujoco.__file__)'
```

`module purge` may report that sticky Alliance modules were not unloaded. That
is normal. The important checks are Python 3.11 and MuJoCo 3.3.0 from CVMFS.

## 4. Build The Persistent Environment

Start a persistent terminal before running the installation:

```bash
tmux new -s manimorph-setup

cd "$HOME/projects/def-gberseth/ali62/ManiMorph"
module load StdEnv/2023 python/3.11 gcc opencv mujoco/3.3.0

SETUP_LOG="$SCRATCH/manimorph-setup-$(date -u +%Y%m%dT%H%M%SZ).log"
PIP_PROGRESS_BAR=on PYTHONUNBUFFERED=1 \
  bash scripts/cluster/setup_env.sh 2>&1 | tee "$SETUP_LOG"

SETUP_STATUS=${PIPESTATUS[0]}
echo "Setup status: $SETUP_STATUS"
echo "Setup log: $SETUP_LOG"
```

Detach with `Ctrl-b d`. Reattach after an SSH disconnect with:

```bash
tmux attach -t manimorph-setup
```

The setup script now:

1. Stages the three universal wheels absent from Alliance CVMFS.
2. Verifies each staged wheel against PyPI's published SHA256 digest.
3. Creates or resumes the virtual environment.
4. Installs dependencies from CVMFS and `$SCRATCH/wheelhouse` with no package
   index access during installation.
5. Installs ManiMorph editable without dependency resolution.
6. Runs `pip check` and exact base-version checks.
7. Writes `requirements.freeze.txt` and `.manimorph-ready` only after success.

Do not delete a slow installation. Narval's Lustre filesystem can spend several
minutes extracting large packages such as Torch. A disconnected foreground
shell kills the setup, but rerunning the script resumes the existing usable
environment.

## 5. Verify The Environment

Run on Narval from the repository:

```bash
VENV="$SCRATCH/venvs/manimorph-icra27-py311"
source "$VENV/bin/activate"

test -f "$VENV/.manimorph-ready"
python -m pip check

python - <<'PY'
from importlib.metadata import version

for package in (
    "gym", "lxml", "mujoco", "numpy", "pynput", "PyYAML",
    "python-xlib", "robosuite", "scipy", "tensorboard", "torch", "wandb",
):
    print(f"{package}={version(package)}")
PY
```

The verified base versions are:

| Package | Version |
| --- | --- |
| Python | 3.11.5 |
| gym | 0.17.1 |
| lxml | 5.3.1 |
| MuJoCo | 3.3.0 |
| NumPy | 1.26.4 |
| pynput | 1.8.1 |
| PyYAML | 6.0.2 |
| python-xlib | 0.33 |
| robosuite | 1.4.1 |
| SciPy | 1.15.2 |
| TensorBoard | 2.19.0 |
| Torch | 2.2.0 |
| W&B | 0.27.2 |

Alliance packages may append `+computecanada`; the scripts compare base
versions deliberately.

## 6. Authenticate W&B Once

Never place the W&B API key in the repository, a Slurm script, shell history,
or this runbook. Run this interactively once on Narval:

```bash
source "$SCRATCH/venvs/manimorph-icra27-py311/bin/activate"
wandb login --relogin
chmod 600 "$HOME/.netrc"
stat -c 'netrc mode=%a' "$HOME/.netrc"
```

Paste the complete API key at the hidden prompt, not its Key ID. The resulting
mode must be `600`. The launcher checks only that a protected `api.wandb.ai`
credential exists. The training process performs the real online validation
through its single `wandb.init()` call. This avoids repeated `wandb.login()`
calls leaving a `wandb-core` process alive on a login node.

Narval compute nodes do not have direct outbound HTTPS access. Online jobs load
the site-provided `httpproxy/1.0` module and test the W&B endpoint before model
startup. Do not hardcode proxy hostnames; the module supplies the supported
settings.

The proxy permits the W&B API used for live metrics but rejects W&B's signed
Google Cloud Storage file uploads. Cluster jobs therefore ignore all automatic
W&B file uploads and disable console/code capture. W&B remains the live scalar
dashboard; source config, checkpoints, frozen requirements, logs, and full
provenance remain authoritative under `$SCRATCH/manimorph-runs`.

## 7. Validate And Preview The Matrix

Run on Narval from the repository:

```bash
source "$SCRATCH/venvs/manimorph-icra27-py311/bin/activate"

python tools/validate_cluster_matrix.py

bash scripts/cluster/launch_all.sh \
  --dry-run \
  --wandb-mode online
```

The validator must report 14 configs, seven methods by two controllers, and the
preview must end with:

```text
Jobs in matrix: 84
No jobs submitted.
```

## 8. Submit One End-To-End Smoke Job

Before spending allocation on a matrix, validate one online run:

```bash
RUN_ID="icra27-e2e-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$RUN_ID" | tee "$SCRATCH/manimorph-last-e2e.txt"

bash scripts/cluster/launch_all.sh \
  --smoke \
  --method manimorph \
  --seed 1409 \
  --controller osc \
  --start-spacing-minutes 1 \
  --wandb-mode online \
  --run-id "$RUN_ID"
```

The launcher should report `Jobs in matrix: 1`. Get the job ID and monitor it:

```bash
RUN_ID=$(cat "$SCRATCH/manimorph-last-e2e.txt")
cat "logs/submissions/${RUN_ID}.tsv"
squeue -u "$USER"

JOB_ID=$(awk 'NR == 2 {print $1}' "logs/submissions/${RUN_ID}.tsv")
sacct -j "$JOB_ID" \
  --format=JobID,State,ExitCode,Elapsed,Timelimit,AllocTRES%60
```

Inspect logs and markers:

```bash
tail -100 "logs/icra27-ManiMorphAvg-OSC-s1409-${JOB_ID}.out"
tail -100 "logs/icra27-ManiMorphAvg-OSC-s1409-${JOB_ID}.err"

OUT="$SCRATCH/manimorph-runs/$RUN_ID/osc/manimorph/seed_1409"
find "$OUT" -maxdepth 2 -type f -printf '%P\n' | sort
cat "$OUT/exit_status.txt"
test -f "$OUT/COMPLETED"
test ! -f "$OUT/FAILED"
```

Also verify that the run appears in the configured W&B project. Passing means:

- Slurm state is `COMPLETED` with exit code `0:0`.
- The output directory contains provenance, config, frozen requirements,
  metrics/checkpoint output, and `COMPLETED`.
- No `FAILED` marker exists.
- W&B contains the correctly named smoke run and live metrics.

## 9. Submit The 14-Job Smoke Matrix

Only after the single smoke passes:

```bash
SMOKE_ID="icra27-smoke-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$SMOKE_ID" | tee "$SCRATCH/manimorph-last-smoke.txt"

bash scripts/cluster/launch_all.sh \
  --smoke \
  --start-spacing-minutes 1 \
  --wandb-mode online \
  --run-id "$SMOKE_ID"
```

This submits all seven methods for seed 1409 under OSC, followed by the same
seven methods under JNT. The first job is the Slurm start anchor; later jobs
become eligible one minute apart through `after:<anchor>+N` dependencies. The
dependency is recorded in the submission manifest and run provenance. Check
completion with:

```bash
SMOKE_ID=$(cat "$SCRATCH/manimorph-last-smoke.txt")
SMOKE_DIR="$SCRATCH/manimorph-runs/$SMOKE_ID"

echo "Completed: $(find "$SMOKE_DIR" -name COMPLETED -type f | wc -l)"
echo "Failed:    $(find "$SMOKE_DIR" -name FAILED -type f | wc -l)"
find "$SMOKE_DIR" -name FAILED -type f -print

MANIFEST="logs/submissions/${SMOKE_ID}.tsv"
JOB_IDS=$(tail -n +2 "$MANIFEST" | cut -f1 | paste -sd, -)
sacct -X -j "$JOB_IDS" --format=JobID,JobName%40,State,ExitCode,Elapsed

echo "Weights:    $(find "$SMOKE_DIR" -name Robosuite-v0.pt -type f | wc -l)"
echo "Results:    $(find "$SMOKE_DIR" -name Robosuite-v0_results.json -type f | wc -l)"
echo "Provenance: $(find "$SMOKE_DIR" -name provenance.env -type f | wc -l)"

# Expected output: no matching lines.
find "$SMOKE_DIR" \
  -path '*/wandb/*/logs/debug-internal.log' \
  -type f \
  -exec grep -HnE 'storage\.googleapis\.com|Forbidden|upload.*fail' {} +
```

The go condition is exactly 14 Slurm `COMPLETED/0:0` jobs, 14 completed
markers, 14 weights/results/provenance records, zero failed markers, and no W&B
file-transfer retry lines.

## 10. Submit The Full 84-Job Matrix

Only after the 14-job smoke matrix passes:

```bash
FULL_ID="icra27-full-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$FULL_ID" | tee "$SCRATCH/manimorph-last-full.txt"

bash scripts/cluster/launch_all.sh \
  --gres gpu:a100:1 \
  --cpus-per-task 16 \
  --start-spacing-minutes 1 \
  --wandb-mode online \
  --run-id "$FULL_ID"
```

The launcher submits one command-driven 84-job matrix. One-minute start
dependencies preserve eligibility order relative to the first job, while lower
`nice` values prioritize earlier matched seed/controller batches over later
seeds. The last job becomes eligible 83 minutes after the first starts, but
training overlaps; this does not serialize three-day runs. Slurm still decides
the exact start time from resource availability.

Do not replace `gpu:a100:1` with the 10 GB smoke MIG resource. Full training
uses 32 environments, while `VECENV.IN_SERIES=2` creates 16 environment worker
processes. The 16-CPU request avoids oversubscribing those workers, and the full
A100 provides 40 GB VRAM for the full batch.

Monitor without keeping an SSH session open:

```bash
squeue -u "$USER"

FULL_ID=$(cat "$SCRATCH/manimorph-last-full.txt")
FULL_DIR="$SCRATCH/manimorph-runs/$FULL_ID"
echo "Completed: $(find "$FULL_DIR" -name COMPLETED -type f | wc -l)"
echo "Failed:    $(find "$FULL_DIR" -name FAILED -type f | wc -l)"
find "$FULL_DIR" -name FAILED -type f -print
```

## 11. Retrieve Weights And Results

Scratch is not archival storage. After a useful campaign finishes, create a
checksum manifest on Narval:

```bash
RUN_ID=$(cat "$SCRATCH/manimorph-last-full.txt")
RUN_DIR="$SCRATCH/manimorph-runs/$RUN_ID"

cd "$RUN_DIR"
find . -type f \
  \( -name '*.pt' -o -name '*.json' -o -name '*.yaml' -o -name '*.env' \) \
  -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
```

Run the transfer from the local workstation, not a compute node:

```bash
RUN_ID='<campaign-id>'
LOCAL_ROOT="$HOME/manimorph-cluster-results"
mkdir -p "$LOCAL_ROOT/$RUN_ID"

rsync -avh --info=progress2 \
  "ali62@narval.alliancecan.ca:/scratch/ali62/manimorph-runs/${RUN_ID}/" \
  "$LOCAL_ROOT/$RUN_ID/"

cd "$LOCAL_ROOT/$RUN_ID"
sha256sum --check SHA256SUMS
```

For many large campaigns, use the Alliance Globus collection instead of
interactive `rsync`. W&B is only the scalar dashboard in this workflow; local
weights and provenance under the campaign directory are the authoritative
artifacts.

## Failure History And Rationale

### Private GitHub clone failed with `Permission denied (publickey)`

The repository is private. Narval needs its own GitHub-authorized SSH key; a
local workstation key is not automatically available on the cluster.

### `wandb==0.22.3` rejected the new API key length

The old client expected legacy 40-character keys. Current identity keys use a
different format. Alliance provides W&B 0.27.2, which supports the current key,
so the cluster requirements now use that version.

### Exact wheels were missing from Alliance CVMFS

Alliance did not provide the requested lxml 5.3.2, pip-installed MuJoCo 3.3.1,
pynput, python-xlib, robosuite, or W&B 0.22.3 combination. The resolved setup
uses Alliance lxml 5.3.1, module-provided MuJoCo 3.3.0, Alliance W&B 0.27.2, and
checksum-verified universal PyPI wheels only for pynput, python-xlib, and
robosuite.

### Official manylinux wheels were reported as incompatible

Alliance's patched Python/pip advertised `linux_x86_64` compatibility tags but
not normal manylinux tags. Compiled PyPI wheels for lxml, MuJoCo, and W&B were
therefore not a reliable installation path. CVMFS packages and the MuJoCo module
avoid that incompatibility.

### Installation appeared frozen and SSH disconnected

Large wheel extraction and metadata operations can block on Narval's Lustre
filesystem. The foreground SSH disconnect killed the first setup. The setup is
now resumable, avoids heavyweight imports on the login node, and should be run
inside `tmux` with a `tee` log.

### Compute-node imports spent minutes in Lustre I/O waits

The second smoke reached the correct repository, then spent over ten minutes in
the kernel's `cl_sync_io_wait` while reading thousands of dependency files from
the shared virtual environment. This was cold Python import I/O, not model
training. Slurm jobs set `PYTHONDONTWRITEBYTECODE=1` to avoid additional cache
writes. A simultaneous 14-job diagnostic reproduced the pressure: one job
completed, while 13 jobs accumulated almost no CPU time and were canceled after
about 15 minutes. Their stale `RUNNING` markers correctly did not count as
success.

The clean matched smoke used one-minute Slurm start offsets. Its first five jobs
still took 6:23 to 9:59 while caches were cold, then the remaining jobs completed
in 23 seconds to 4:32. Every configuration exited `0:0`; no environment archive
or simulator change was needed. Smoke jobs retain a two-hour default, and the
full matrix uses the same start staggering. The redundant preflight import
process was removed so each job imports and exercises the stack once.

### The first 60M campaign requested a smoke-sized GPU

Campaign `icra27-full60m-20260814T035401Z` was submitted with the launcher's old
default, `gpu:a100_2g.10gb:1`, even though the 32-environment full workload needs
at least 32 GB VRAM. All 84 jobs were canceled immediately after the mismatch
was noticed. Only anchor job `889340` had started, and it ran for one minute;
the other 83 were pending. The campaign ID and manifest remain as an aborted
audit record and must not be reused.

The launcher now uses mode-aware defaults: full jobs request `gpu:a100:1` and
16 CPUs, while explicit `--smoke` jobs retain the 10 GB MIG and eight CPUs.
Both values are written to the submission manifest and per-run provenance. The
full command also states both resource requests explicitly. Non-smoke launches
now fail before `sbatch` if they request fewer than 16 CPUs or a known 5, 10, or
20 GB MIG resource.

### Reusing a campaign ID replaced its submission manifest

Run output directories already refused overwrite, but an accidental second
launcher invocation with the same campaign ID replaced the TSV manifest before
the duplicate job failed on its existing output directory. The launcher now
checks both the manifest and campaign output root before calling `sbatch` and
requires a new run ID if either exists.

### A cancelled smoke was incorrectly marked complete

The original generic `EXIT` trap observed shell exit code zero during Slurm
cancellation and wrote `COMPLETED`, despite `sacct` reporting `CANCELLED`. The
job now uses an explicit training-finished sentinel and signal handlers.
`COMPLETED` can only be written after the training command succeeds. A handled
cancellation writes `FAILED`; if Slurm kills the process group before cleanup,
the job deliberately remains `RUNNING` and must be classified using `sacct`.

### W&B initialization timed out on the compute node

Login nodes could reach W&B, but a direct compute-node HTTPS probe timed out
before connecting. Narval provides `httpproxy/1.0`; with that module loaded, the
same probe reached `api.wandb.ai` in under a tenth of a second. Online Slurm jobs
now load the module and fail fast if the endpoint is unreachable.

### W&B metrics worked but final file sync never ended

W&B's metric filestream reached `api.wandb.ai`, but automatic files such as
`wandb-metadata.json`, `requirements.txt`, and `config.yaml` were uploaded to
signed `storage.googleapis.com` URLs. Narval's supported proxy rejected those
requests, causing indefinite retries after training had finished. Jobs now set
`WANDB_IGNORE_GLOBS=*`, disable W&B console/code capture, close vector workers,
and call `Run.finish()` exactly once. Experiment files remain in the run output
directory instead of being duplicated into W&B.

### Repeated W&B preflight hung after reporting success

Calling `wandb.login()` in both the launcher and job created a redundant
`wandb-core` process that did not exit. Authentication is now stored once in
`~/.netrc`; the launcher performs a fast credential-file check, and the actual
training `wandb.init()` is the only online runtime validation.

### The first Slurm smoke could not find its config

Slurm executes a copied script from its spool directory. The original job
script derived the repository from `BASH_SOURCE`, so it looked for
`configs/cluster/manimorph.yaml` relative to the spool and failed before
training. The launcher now exports the canonical repository path as
`MANIMORPH_REPO_ROOT`, and the job validates that path before changing into it.
Do not invoke the job script through raw `sbatch`; use `launch_all.sh`.

### robosuite warned that private macros were unavailable

The warning is nonfatal unless private robosuite macros are explicitly needed.
Do not treat the warning alone as a failed environment; the compute smoke job
is the authoritative import, environment, CUDA, and runtime test.

### Runtime emitted Gym and attention-mask warnings

Gym 0.17.1 warned about float32 box-bound conversion, including invalid values
when casting unbounded limits. PyTorch also warned that mixed
`key_padding_mask` and `attn_mask` types are deprecated. These warnings appeared
in successful OSC and JNT smoke jobs and did not stop reset, rollout, PPO update,
checkpoint saving, or W&B logging. They remain technical debt; do not silently
promote them to validated numerical equivalence without a separate audit.

## Security And Operational Rules

- Never commit or paste API keys, passwords, `.netrc`, or private SSH keys into
  configs, logs, manifests, or documentation.
- Never submit from modified tracked source.
- Never reuse a run ID whose manifest or output directory already exists.
- Do not infer success from `sbatch`; require Slurm exit `0:0`, `COMPLETED`, no
  `FAILED`, expected files, and a live W&B run.
- Do not submit all 84 jobs until the one-job and 14-job smoke gates pass.
- Preserve the submission manifest and output provenance for every paper plot.
