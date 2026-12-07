# Answer Key

**Grading causal methods against a fundraising experiment.**
Team 7 final project for ADSP 32029 Causal Models in Data Science (University of Chicago, Fall 2026).

Karlan and List (2007) randomized a matching-grant offer across 50,083 past donors, so we know the true effect of the offer. We hide the randomization by sampling observational-looking data from the experiment (OSRCT), run the course's DoWhy, EconML and CausalML estimators on it, and grade each one against the true effect. The result is our pre-registered answer to "which methods would be our go-to methods for causal effect estimation in real life?".

- **Spec:** [`docs/spec.md`](docs/spec.md) is the source of truth for scope, methods, rules and schedule.
- **Working on a ticket:** [`AGENTS.md`](AGENTS.md).
- **Deliverables:** a 12-minute talk on Zoom on Tue 2026-12-08, plus the PPT and the HTML of one notebook on Canvas.

## Team

| Member | GitHub | Stream |
|---|---|---|
| Ryan (PM) | [@RyanChenJung](https://github.com/RyanChenJung) | A: answer key and integration |
| Adi | [@asingh49-cmd](https://github.com/asingh49-cmd) | B: structure and checks |
| Hoon | [@jhoonyum](https://github.com/jhoonyum) | D: heterogeneity and deck |
| Yuta | [@yutakoba120](https://github.com/yutakoba120) | C: benchmark |

## Setup (macOS, Apple silicon)

1. Install [uv](https://docs.astral.sh/uv/) (`brew install uv`) and the GitHub CLI 2.94 or later (`brew install gh` or `brew upgrade gh`).
2. Clone and install the locked environment:
   ```bash
   gh repo clone RyanChenJung/causal-answer-key
   cd causal-answer-key
   UV_COMPILE_BYTECODE=1 uv sync --frozen
   ```
3. Check your machine and post the full output on the onboarding issue:
   ```bash
   uv run python scripts/check_env.py
   ```
4. Install the pre-commit hook (it strips notebook outputs) and use your GitHub noreply email for commits in this repo:
   ```bash
   uv run pre-commit install
   git config user.email "<id>+<login>@users.noreply.github.com"
   ```
   Your noreply address is under GitHub Settings → Emails.

Python 3.12 is required; uv installs it. EconML 0.17.1 has no prebuilt wheel for Intel Macs, so an Intel Mac needs the Colab fallback (spec §13).

## Layout

See spec §12.1. In short: `src/answerkey/toolkit.py` holds the shared code, `notebooks/` holds one notebook per section, `scripts/assemble_notebook.py` builds the single submitted notebook, and `results/` holds the cached benchmark draws, key numbers and figures.

## Contributions

Filled in before submission from the closed issues and merged PRs.

| Member | Main contributions |
|---|---|
| Ryan | Stream A lead and PM; review partner: Hoon; speaker 1 (slides 1 to 3). Wrote, locked and amended the spec (#5, #74, #81); repo setup. Sections 2 and 3: data and answer key (#57, #64, #67, #77). Section 4.2: graph refutation (#78). Benchmark: sampler, nuisance helpers, E8 to E12, draw diagnostics (#59 to #63), fixes to Adi's C3 code (#88), smoke test (#89), metrics and go-to rule (#76, #90), production run (#94). Sections 8 to 10: go-to verdict, limitations and references (#82, #93); intro and assembly (#56); numbers freeze (#92, #102); export fixes (#100, #103). Reviewed 10 PRs, 9 of them Hoon's. |
| Adi | Stream B lead; review partner: Yuta; speaker 3 (slides 7 to 9) and backup screen sharer. Section 4.1: nine-node DAG, DoWhy identification, scenario C's true and convenient graphs, fig03 and fig04 (#68). Toolkit: reference rows R0 to R2 and DoWhy estimators E1 to E4, guarding against DoWhy's reused propensity scores (#9; written in #80, merged in #88). Section 6: refuters for E1, E8 and E9 (#95); diagnostics cross-tab, fig06, opening question and conclusion (#101). Reviewed 1 PR: approved Yuta's sensitivity analysis after rerunning it (#99). |
| Hoon | Stream D lead and deck lead; review partner: Ryan; speaker 4 (slides 10 and 11) and screen sharer. Section 5: EconML S, T and X learners (#69); benchmark loop with run modes, parallel units and resume (#70); OSRCT diagram, overlap figures and slide-5 numbers (#72); scoreboard tables, fig05, cross-package agreement and CI audit (#84); failure annotations and final fig05 (#97). Section 7: red versus blue and simple policy (#71); ML targeting contrast and power (#73); section 8.2 references (#96). Deck template and outline (#17). Reviewed 17 PRs, all Ryan's, one change request (#78). |
| Yuta | Stream C lead; review partner: Adi; speaker 2 (slides 4 to 6). Section 5: bridge cells that rebuild FWL, DML and AIPW by hand and match the library estimates (#85); RCT smoke test and the section 5.3 RCT table (#91), then its CarPricing columns and section 5's opening question and conclusion (#86). Section 6.2: sensitivity analysis on C draw 0, with sensitivity_C0.csv, fig07 and the robustness-value keys (#99). Integrator-backup assembly dry run (#45). Reviewed 2 PRs: approved spec amendments #74 and #81. |

## AI use

See [`AI_DISCLOSURE.md`](AI_DISCLOSURE.md).

## License and data

Code: MIT (see [`LICENSE`](LICENSE)). Data: CC0 1.0, from Harvard Dataverse (see [`data/README.md`](data/README.md)).
