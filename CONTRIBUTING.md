# Contributing

This repository was built by a five-person team for a course project (see the
[team table](README.md#team)). The project is finished, but issues and pull requests are welcome:
a bug report, a reproduction that disagrees with our numbers, or a new retriever run through the
same evaluation. Outside contributors: fork the repository, follow steps 2–6 below on your fork,
and open a pull request against `main`. The rest of this page is the workflow the team used.

## The short version

```bash
git switch main && git pull --rebase          # 1. start from an up-to-date main
git switch -c b/bm25-baseline                 # 2. one branch per task: <member letter or name>/<topic>
make check                                    # 3. lint + format check + unit tests, same as CI
git add -p && git commit -m "feat(retrieval): BM25 baseline over page markdown"   # 4. small commits
git push -u origin b/bm25-baseline            # 5. open a pull request, request one reviewer
git fetch origin && git rebase origin/main    # 6. main moved? rebase, re-check, then
make check && git push --force-with-lease     #    push again
```

Rules: never push directly to `main`; every pull request needs one approving review and a green CI
run; never commit data, embeddings, model weights or tokens (`.gitignore` and the pre-commit hooks
guard against the common cases). The rest of this page explains each step.

## One-time setup

1. Tell Git who you are (use the email of your GitHub account, or GitHub's `noreply` address if
   you would rather not publish your email in the commit history):
   ```bash
   git config --global user.name "Your Name"
   git config --global user.email "you@example.com"
   ```
2. Clone and install (the repository is public, so cloning needs no sign-in):
   ```bash
   git clone https://github.com/EigenTrace/cs682-vdr-localization.git
   cd cs682-vdr-localization
   python -m venv .venv && source .venv/bin/activate
   make install           # editable install + dev tools + pre-commit hooks
   vdrloc smoke           # must print "Smoke test passed"
   ```
   Pushing does need a sign-in. Over HTTPS, use a **personal access token**, not your GitHub
   password (GitHub → Settings → Developer settings → Fine-grained tokens → this repository only,
   *Contents: Read and write*), or set up SSH and use `git@github.com:EigenTrace/cs682-vdr-localization.git`.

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

GitHub → Settings → Rules → Rulesets → *New branch ruleset* for `main`: require a pull request
with 1 approval, require the `CI` status check, block force pushes. Rulesets are free on public
repositories.

## Getting help

Team members: stuck for more than 30 minutes? Post in the team chat with the command, the full
error, and what you tried. Everyone else: open an issue with the *Bug* template, including the
command, the full error, and your Python, PyTorch and `colpali-engine` versions.
