# Experiment continuity

The memory CLI runs from the caller's directory. Replace `<skill_dir>` with the installed skill path. Keep the project root specific to one experiment family. Store only reusable observations and decisions.

## Read before planning

```sh
python3 -I -B -S <skill_dir>/scripts/memory.py recall
python3 -I -B -S <skill_dir>/scripts/memory.py recall --hint 'Orchid'
python3 -I -B -S <skill_dir>/scripts/memory.py history --project Orchid --limit 5
```

The deepest registered parent wins for a directory lookup. A hint must match a unique name or alias and agree with any directory match. Pass only a short identifier and quote it safely. For an explicit project switch, use its exact registered `--project`. An empty result means no safe match. Never fall back to another project's history.

Recall shows the latest dated entry of each kind, including a failed or inconclusive control even after a good result. To retrieve older attempts, page through history with `--before ID` using the last ID on the previous page. History is ordered by insertion, with the newest first.

## Update only when continuity is enabled

For a new ongoing study, register the dedicated project directory once. Avoid registering a home directory, shared desktop, global chat folder, or temporary SSH cache. Prefer distinctive aliases. Check any registration conflict before proceeding.

```sh
python3 -I -B -S <skill_dir>/scripts/memory.py init --project Orchid --root "$PWD" --goal 'Test the new sampler at equal cost' --alias orchid-study
python3 -I -B -S <skill_dir>/scripts/memory.py snapshot --project Orchid ./runs --metric eval_loss
python3 -I -B -S <skill_dir>/scripts/memory.py record --project Orchid --kind setback --basis measured --text 'The baseline used twice as many steps. The comparison is inconclusive.' --source 'Step counts' --file runs/baseline/metrics.csv --file runs/candidate/metrics.csv
python3 -I -B -S <skill_dir>/scripts/memory.py record --project Orchid --kind next --basis discussion --text 'Check both runs at step 500 before extending the budget.' --source 'Lab discussion'
```

- Use `result` for observations, `setback` for failed attempts and weak controls, `decision` for a documented choice or boundary, and `next` for pending work. State what changed, the comparison and its limitation. Record an updated next step when the old one is complete or withdrawn.
- Choose `measured` for directly checked evidence, `document` for file claims, `discussion` for conversation summaries, and `hypothesis` for conjecture. Attribute suggestions to their author. Plans do not count as completed runs. Supply `--as-of YYYY-MM-DD` for older notes.
- Include a short source and up to five project-relative `--file` arguments. Changed or missing files set `stale`. Files up to 8 MiB use SHA-256, larger files use size and modification time. Unlinked claims have no freshness check.
- Snapshot is a point-in-time sample of supported logs. It stores up to three ranked runs and three diagnostic examples. Recall checks size and modification time across candidate inputs and directories, including lower ranks. Above 512 paths it reports `unchecked` to bound startup work. Re-scan for current status. Use a specific log directory without symlinks or nested registered projects. For custom schemas, verify the underlying evidence separately and record a concise result.
- Never copy raw prompts, transcripts, credentials or model weights. Keep sensitive paths and data out of shared files. Skip writes when the task is read-only or the user opts out. If a write fails, say that the update was not saved.

## Storage and opt-out

The local database defaults to `~/.trainlens/memory.sqlite3`. Set `TRAINLENS_HOME` to a dedicated private location outside projects to isolate an account or test. Read operations never initialize a store. For automatic Codex recovery, install the skill under `~/.codex/skills/trainlens` and merge the block in `assets/codex-memory.md` once into the active global Codex instructions. Removing that block disables automatic use and leaves local history intact.
