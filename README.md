# search-mark

Can an AI coding agent answer *"why is our code like this?"* better with
[`entire search`](https://entire.io) than with everything git offers?

We asked two identical agents 9 real engineering-history questions —
incidents, design decisions, "why does this config exist" — 10 runs each
(Claude Sonnet 4.6). Both had every relevant repo cloned with full git
history, `git log`/`git log -S`, and the GitHub CLI. One also had Entire
Search.

## Results

| | repos + git history + gh | + Entire Search |
|---|---:|---:|
| Correct answers | 70/90 | **81/90** |
| Tokens per question (mean) | 547K | **262K — 2.1× fewer** |
| Cost per question (mean) | $0.38 | **$0.23** |
| Agent steps (median) | 14 | **7** |
| Deepest-history question | 0/10 correct, 407s + a timeout | **10/10 correct, 35s** |

Agents reached for Search unprompted in 90 of 90 runs — because the answers
to "why" live in commits, sessions, and agent transcripts, not in the code.

Seven of nine tasks tie at 10/10: git archaeology answers them, at double the
tokens and steps. The gap concentrates where history runs deep — on the
KEDA-autoscaler question the git-history arm produced plausible-but-wrong
adjacent stories in all 10 runs (p50 407s, one timeout) while the search arm
went 10/10 in 35s. One task (`region-error-misclass`) turned out to be
ambiguous — several real incidents match its wording — and both arms fail it
(0/10 vs 1/10); it is kept and disclosed rather than dropped.

## Why These Tasks

This is **not** a general-purpose public benchmark: the questions target our
own org's history, because that's the point — `entire` searches the agent
sessions, checkpoints, and commits of *your* org, which no public corpus has.
We publish the harness, tasks, grading, and raw per-run results so the
methodology is inspectable and so you can rerun it against your own org.

## Design

Each run launches a headless Claude Code agent (`claude -p`) in a fresh
workspace (600s timeout) with one question from `tasks_provenance.jsonl`.
Two arms:

| arm | tools |
|---|---|
| `grep` | full-history clones of the relevant repos, grep/ripgrep, `git log`/`git show`/`git log -S`, `gh` (PRs, issues); the `entire` CLI is blocked |
| `search` | same tools **plus** the `entire` CLI |

Grading: a run scores 1.0 if the agent's final answer contains any acceptable
gold fact (case-insensitive substring). Gold facts state the *answer*
(mechanism, decision, root cause) and never repeat words from the question, so
restating the question cannot score. The lists were hand-audited in both
directions against the full run transcripts: question-echo and micro-token
golds were removed (they let wrong answers pass), and answer-phrase variants
were added (correct answers in unexpected words were failing).

`results/20260828-112720/results.jsonl` carries every run's full final answer
plus wall clock, turns, tokens, and cost, so
`python3 summarize.py results/20260828-112720/results.jsonl` reproduces the
table above from published data alone. Full stream-json transcripts are
captured per run for tool-usage audits but are **not published** (they contain
our org's session content); the audit result: the search arm called `entire`
in 90/90 runs (its first tool call in 66/90).

## Caveats

- Tasks were authored by us over our own org's history: task-selection bias
  applies.
- Our commit messages are unusually detailed (largely agent-written), which
  strengthens the git-history baseline beyond what a typical org would see —
  for most teams the gap should be wider.
- Two candidate tasks were dropped during validation because the knowledge
  was never captured in any committed session: search only knows what got
  checkpointed.
- The search arm keeps all local tools; this measures "agent with search
  added", not "search alone".
- n=10 per cell, one model, wall clock includes API variance. Grading is
  substring-based and hand-audited; one ambiguous task is disclosed above.

## Running It against Your Own Org

Requirements: `claude` CLI, `git`/`gh` access to your org, and the `entire`
CLI logged in. Edit `ANCHOR_REMOTE` in `run.py` to any repo in your org and
write your own `tasks_provenance.jsonl` (question + `gold_facts` per line;
keep gold facts answer-stating, never question words).

```
python3 run.py --selftest                       # harness sanity check, no API calls
python3 run.py --tasks-file tasks_provenance.jsonl --arms grep,search \
  --warm-repos you/repo-a,you/repo-b --runs 10 --workers 5
python3 summarize.py                            # tables from the latest results
```

Transcripts land in `results/<ts>/transcripts/` for your own audits; they are
gitignored because they contain your session content — review before sharing.
`run.py` also supports the earlier code-localization experiments (cold/warm
cross-repo, single-repo, forced search-only); see its docstring.
