# Contributing

How the five of us change code without stepping on each other. Read this once; keep the
[README](README.md#how-we-work-with-git) short version handy.

## One-time setup

1. Accept the GitHub invitation to `EigenTrace/cs682-vdr-localization` (check your email).
2. Tell Git who you are (use the email of your GitHub account):
   ```bash
   git config --global user.name "Your Name"
   git config --global user.email "you@example.com"
   ```
3. Clone and install:
   ```bash
   git clone https://github.com/EigenTrace/cs682-vdr-localization.git
   cd cs682-vdr-localization
   python -m venv .venv && source .venv/bin/activate
   make install           # editable install + dev tools + pre-commit hooks
   vdrloc smoke           # must print "Smoke test passed"
   ```
   Private repo over HTTPS asks for a password: use a **personal access token**, not your GitHub
   password (GitHub → Settings → Developer settings → Fine-grained tokens → this repo only,
   *Contents: Read and write*). Or set up SSH and clone `git@github.com:EigenTrace/cs682-vdr-localization.git`.

## The workflow, step by step

### 1. Pick or open an issue

Each task in [docs/TASKS.md](docs/TASKS.md) can become a GitHub issue (template: *Task*). Assign
yourself, so nobody duplicates work.

### 2. Branch from an up-to-date `main`

```bash
git switch main
git pull --rebase
git switch -c d/attribution-methods        # <member letter>/<short-topic>
```

Keep branches small: one idea, one PR, ideally merged within 1–2 days. Long-lived branches are
where merge conflicts come from.

### 3. Make the change

- Put logic in `src/vdrloc/`, not in notebooks. Notebooks only call package functions.
- Add or update a test in `tests/` for every new function (see [docs/TESTING.md](docs/TESTING.md)).
- New experiment settings go in a YAML file under `configs/`, not hard-coded numbers.

### 4. Check locally

```bash
make format    # auto-format + auto-fix lint
make check     # lint + unit tests (what CI runs)
vdrloc smoke   # if you touched the pipeline
```

### 5. Commit

```bash
git status
git add -p                      # review each hunk; avoids committing stray files
git commit -m "feat(localization): add argmax_smooth heatmap method"
```

The pre-commit hooks run on every commit (formatting, lint, large files, notebook outputs). If a
hook changes files, the commit stops: `git add` the changes and commit again.

**Commit message format:** `<type>(<area>): <what, in the imperative>`

| type | for |
|---|---|
| `feat` | new functionality |
| `fix` | bug fix |
| `exp` | experiment configs or result tables in `results/summary/` |
| `test` | tests only |
| `docs` | documentation only |
| `refactor` | restructuring without behavior change |
| `chore` | tooling, CI, dependencies |

### 6. Push and open a pull request

```bash
git push -u origin d/attribution-methods
```

On GitHub click **Compare & pull request**, fill in the template, and request **one reviewer**
(rotate: the PR author picks someone who is not the area owner when possible, so knowledge spreads).
Link the issue with `Closes #12`.

### 7. Keep up with `main`

If `main` moved and GitHub reports conflicts (or just to stay current):

```bash
git fetch origin
git rebase origin/main
# conflict? edit the marked files, then:
git add <file> && git rebase --continue      # repeat until done (git rebase --abort to give up)
make check
git push --force-with-lease                  # safe force: refuses if someone else pushed to your branch
```

Prefer rebase on your own branch. Never rebase `main` or a branch someone else is working on.

### 8. Review and merge

- Reviewer: read the diff, run it if it touches results, use the checklist below, then
  **Approve** or **Request changes**. Aim to review within 24 hours.
- Author: address comments with new commits (no force-push during review, so the reviewer sees
  what changed).
- Merge with **Squash and merge** once there is one approval and CI is green. Delete the branch.

```bash
git switch main && git pull --rebase && git branch -d d/attribution-methods
```

## Review checklist

- [ ] The change does one thing, and the PR description says what and why.
- [ ] Tests cover the new behavior; `make check` passes; CI is green.
- [ ] No data, embeddings, weights, tokens or large outputs committed.
- [ ] Settings live in `configs/`; results that the report will use go to `results/summary/`.
- [ ] Docs updated (`docs/`, docstrings) if behavior or commands changed.
- [ ] Any decision that changes the plan is logged in `docs/DECISIONS.md`.

## Code style

- Python ≥ 3.10, type hints on public functions, docstrings that say *what* and *why*.
- `ruff` formats and lints (line length 100). Run `make format`; do not hand-format.
- Ids in runs and metrics are strings (`"157"`); ids in data records are ints.
- Randomness: pass a `seed` and use `np.random.default_rng(seed)`.
- Prefer small pure functions (easy to test) and keep I/O in `pipeline.py` / `cli.py`.

## Working from Colab

You can commit from Colab, but it is easier to **edit code locally, push, and `git pull` in Colab**
to run it. If you do commit from Colab, see [docs/COLAB.md](docs/COLAB.md#committing-from-colab).

## Protecting `main` (repo admin, one-time)

GitHub → Settings → Branches → *Add branch ruleset* for `main`: require a pull request with 1
approval, require the `CI` status check, block force pushes. Private repos need GitHub Pro for
this, which is free with the GitHub Student Developer Pack. Without it, we follow the rules by
convention.

## Getting help

Stuck for more than 30 minutes? Post in the team chat with the command, the full error, and what
you tried. For bugs in shared code, open an issue with the *Bug* template.
