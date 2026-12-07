# AI disclosure

The course syllabus requires each submitted assignment to list the AI tools used, by product name and version. This file holds each member's disclosure. The submitted notebook (section 0) and the closing slide each carry a one-line summary that links here.

Each member adds or updates their own section by PR, by Sat 2026-12-05.

For each tool, say:
- **Tool and version:** the product name and model version.
- **Used for:** what you used it for (for example code drafting, debugging, writing, slide text).
- **How the output was verified:** for example "all numbers reproduced by running the code ourselves", "every API call checked against the installed package".

## Ryan

*Covers my work through the final export on 2026-12-07. The Canvas upload and the `submission` tag follow it (#55).*

- **Tool and version:**
  - Claude Code 2.1.330 to 2.1.335 in the Claude desktop app 6.28899.6 to 18.35363.2 (macOS), with Claude Opus 5.5 (`claude-opus-5-5`) for all main work and every review agent.
  - During planning, Claude Code also ran three short helper agents on smaller models: one on Claude Sonnet 5.5 (a web search on package versions) and two on Claude Haiku 5.5 (reading dataset web pages).
  - From 11-29 on, Claude Code also read the shared deck through the desktop app's Google Drive connector (read only). From 12-05 on, it built my slides with a local python-pptx script.
  - On 12-03, Claude Code also made one read-only search of my Outlook calendar, and on 12-05 one of my Teams chat, through the desktop app's Microsoft 365 connector.
  - I used no AI tool other than Claude.
- **Used for:**
  - **Planning.** Claude summarized the course lectures and compared candidate datasets, which led to Karlan and List (2007).
    - In a question-and-answer session, Claude put each design question to me with a recommended answer. I chose the answers, usually its recommendation, and it wrote them into the spec (`docs/spec.md`).
    - Claude agents then audited the spec for gaps and contradictions.
    - Claude split the spec into GitHub tickets with estimates and dependencies, and set up the repo: CI, the pre-commit hook and the notebook checks.
  - **Code, tests and text.**
    - Notebook sections 0, 2, 3.1, 3.2 and 3.4.
    - The data-file provenance check (#58).
    - The toolkit's benchmark helpers: the OSRCT sampler, the nuisance models, the EconML and CausalML candidates, and the draw diagnostics (#59 to #64).
    - From 11-29 to 12-06: the metrics and go-to rule (#76, #90), section 3.3's factorial analysis (#77), the graph refutation and BIC comparison (#78), the section 3 conclusion (#79), limitations and references (#82), the fixes to the DoWhy estimators after my review of Adi's #80 (#88), the smoke test and nuisance quality (#89), the key check `scripts/check_keys.py` (#92), section 8 (#93), the production run (#94), and the fixes from the export rehearsal (#44, PR #100).
    - On 12-07: the numbers freeze (#37, PR #102), which ran the production export, added 162 keys with `record_key` so that every number on the deck has a key or follows from keys or spec constants (603 keys in all), and tagged `results-v1`; the text-only fixes before the final export (#103), including the E1 default-CI cell that §6.7 asks for; and the final export (#55).
  - **Slides and talk.** My slides 1 to 3 and a draft of the talk script. The script that builds the slides reads most of their numbers from `results/key_numbers.csv`, and Claude Code checked every number on them against that file.
  - **Reviews** of Hoon's pull requests as his review partner: #69 to #73, #83, #84, #96 and #97. Also my review of Adi's #80, which led to #88.
  - **Writing.** Pull-request descriptions, issue comments, spec amendments (#74, #81), PM check-ins and team messages.
- **How the output was verified:**
  - **Numbers.** Claude Code reran every notebook section I own on my Mac.
    - Each number matches the value the spec records: the §3 answer key, the §6.3 scenario table, and the §4.2 and §4.4 pilot values, which Claude also produced while drafting the spec.
    - The dollars per letter match the paper's Table 2A.
    - At setup, `scripts/validate_karlan_list.py` checked our data against the paper's Tables 1 and 2A, and #58 showed that the file is byte-identical to the Dataverse original.
  - **Tests.**
    - Every pull request that added toolkit code (#56, #59 to #64, #67, #76 and #88 to #90) added unit tests. A1's notebook code is checked by asserts in the notebook and by `tests/test_data.py`.
    - For #59 to #64 and #67, a Claude review agent also planted faults one at a time and checked that a test failed.
  - **Reviews before merging.**
    - Before #59 to #64 and #67, three or four Claude agents each reviewed the change from one angle (spec, statistics, notebook conventions, planted faults). A skeptic agent tried to refute each finding, and Claude Code fixed the ones that held up.
    - For Hoon's pull requests, one agent per pull request reviewed and reran it, and a second tried to refute each finding. I read the reviews before posting them.
  - **The production run and the export rehearsal.**
    - The 50-draw production cache (#94) was checked against the 12-03 rehearsal run: every estimate and interval is bit-identical.
    - On 12-06, Claude Code ran the full export in `RUN_MODE=cache` on the production Mac, once on `main` and once with the open pull requests merged locally. Four review agents then checked the HTML, every number on the deck against `key_numbers.csv`, the figures, and the merge state; a second agent tried to refute each finding.
  - **The numbers freeze and the final export (12-07).**
    - The freeze ran the full export three times on the production Mac. The second and third runs only added keys: every earlier value, `refuters.csv`, `sensitivity_C0.csv` and all 12 figures are byte-identical across the three.
    - Claude Code then read the shared deck as it stood at the freeze and checked all 495 numbers in its slides, speaker notes and fig07: each one has a key, follows from keys, or is a spec constant, with 0 mismatches.
    - For #103, four review agents checked the diff and the new HTML, and skeptic agents tried to refute their findings. After the final export, every file under `results/` is byte-identical to `results-v1`.
  - **CI and partner review.**
    - CI (GitHub Actions) runs the tests and notebook checks on every pull request and every push to main, and it must pass before a merge.
    - Hoon reran and approved seven of my pull requests (#57 and #59 to #64), using Claude Code with Claude Opus 5.5 himself.
    - #56, #58, #66 and #67 merged without a partner approval. Of these, only #67 (power and dollars) feeds the final numbers.
    - Later, Hoon approved #76 to #79, #82, #93 and #94, and Hoon and Yuta approved the spec amendments #74 and #81. #75 (this file), #88, #89, #90 and #92 merged with no partner review; all but #75 and #92 (the key check) feed the final numbers, and each had the multi-agent review described above.
    - On 12-07, #100 and #102 merged with no partner review: #100 after its 12-hour window (§13) passed, and #102 at the 10:45 CST deadline I set when I opened it at 09:41, so that `results-v1` was tagged in time for the deck. Both feed the final numbers, and each had the multi-agent review described above. Hoon approved #103.
  - **Oversight.**
    - I chose every ticket and design decision, and I gave the go-ahead for every merge except #56.
    - On 12-07, as PM, I merged four teammates' pull requests (#97, #99, #86 and #101) before the freeze run, because §16 gives an unmerged core item to the PM. #97 had my approval and #99 had Adi's; #86 and #101 had no partner review, and before merging I checked that each merged cleanly and passed the tests.
    - Within a ticket, Claude Code ran in auto mode: it committed, pushed, opened pull requests and posted routine comments without asking each time.
    - From my reviews of Hoon's pull requests (11-29) on, every review, amendment and team decision was posted only on my go-ahead, almost always after I read the draft.

## Adi

*Covers my work through 2026-12-05. I will update it before the 12-07 deck freeze.*

- **Tool and version:**
  - Claude Code extension 2.1.332 in VS Code 1.141.0 (macOS), with Claude Sonnet 5.5 (`claude-sonnet-5-5`).
  - I used no AI tool other than Claude.
- **Used for:**
  - **Setup.** Installing the Python environment, GitHub CLI and OpenMP library on my Mac (#2).
  - **Code, tests and notebook text.**
    - The causal graphs, identification checks and figures in notebook section 2 (#22, PR #68).
    - The DoWhy estimators and reference rows R0 to R2 and E1 to E4 in `toolkit.py`, with their tests (#9, PR #80). Ryan's review found a bug in that code, and his PR #88 carries the fix.
    - The refuter code and table in notebook section 4 (#23, PR #95).
  - **Explanations.** Claude explained modelling choices to me (for example, which edges the DAG should have). I made the choices.
  - **Writing.** Ticket plans, pull-request descriptions and issue comments.
- **How the output was verified:**
  - **Numbers.** I reran the notebooks I touched with `RUN_MODE=dev`. Seeded runs give identical numbers when repeated. Draw-0 estimates for R0 to R2 and E1 to E4 were checked against hand computations in the tests.
  - **Tests.**
    - `uv run pytest -q` and `scripts/check_notebooks.py` pass. CI runs the same checks on every pull request.
    - For #9, tests compare each estimator with a hand calculation, with DoWhy's own output column, and with the DAG's backdoor set.
    - While building #9 we found a DoWhy behaviour that the spec's Appendix B does not list: a reused model keeps and reuses its propensity-score column. The code now builds a fresh model for each call, and a test covers it. I raised this with Ryan on PR #80.
  - **API calls.** Claude read the installed package source for the DoWhy refuters and checked each call against it.
  - **Oversight.**
    - I chose each ticket and design decision.
    - I told Claude when to push, open a pull request and merge. PR #68 was merged on my instruction. I closed PR #80 in favour of Ryan's #88.
    - Neither of us changed `docs/spec.md`.

## Hoon

*Covers my work through 2026-12-01. I will update it before the 12-07 deck freeze.*

- **Tool and version:**
  - Claude Code 2.1.333 (macOS terminal), with Claude Opus 5.5 (`claude-opus-5-5`) for all main work.
  - Claude Code also ran review and checking agents, each on Claude Opus 5.5.
  - I used no AI tool other than Claude.
- **Used for:**
  - **Code, tests and text** of my stream D and C tickets:
    - the EconML S, T and X learners (#69, C4a) and the benchmark loop with its run modes, parallel units and resume (#70, C7), each with unit tests;
    - the red-versus-blue analysis (#71, D1), the ML targeting contrast (#73, D2) and the OSRCT figures and slide-5 numbers (#72, D3);
    - the deck template and slide outline (#17, D5a).
  - **Fixes after review.** Claude Code made the changes Ryan asked for on #69 to #73 and resolved the merges between my stacked branches and main.
  - **Reviews** of my teammates' pull requests: #57, #59 to #64, #74, #76 to #79, #81 and #82. For each, review agents reran the code and recomputed the numbers, and Claude Code drafted the review.
  - **Writing.** Pull-request descriptions, review replies and issue comments.
- **How the output was verified:**
  - **Numbers.** Every notebook section I own was rerun in dev mode, and every number in its text, figures and `key_numbers.csv` comes from that run. Statements that rest on a library's behaviour (DoWhy, EconML, CausalML) were checked against the installed package's source.
  - **Tests and planted faults.**
    - The toolkit code in #69 and #70 has unit tests, and CI runs them on every pull request.
    - For #69 and #70, Claude Code planted faults one at a time and checked that a test failed, then removed each one. Every planted fault turned a test red. The one fault that was not planted, because no test could catch it, is named in the #70 commit message.
    - #71 to #73 have no unit tests. Their checks are asserts in the notebook, `scripts/check_notebooks.py` and a rerun of each section.
  - **Reviews of teammates' work.** The review agents recomputed key numbers with their own code and planted faults in the code under review. Claude Code checked each finding it posted against the code before posting.
  - **Partner review and CI.** Ryan reviewed and reran all five of my pull requests (#69 to #73) before approving, and CI must pass before a merge.
  - **Oversight.**
    - I chose to have Claude Code fix the review findings, post my reviews and merge my approved pull requests after CI. It reported each step to me, and I pushed every branch myself.
    - The design decisions are the team's and the spec's. Where Claude Code had to choose (for example the wording of a caveat), it said so in the pull request.

## Yuta

*Covers my work through 2026-12-03. I will update it before the 12-07 deck freeze.*

- **Tool and version:**
  - Claude Code 2.1.334 (VS Code extension, macOS), with Claude Opus 5.5 (`claude-opus-5-5`).
  - I used no AI tool other than Claude.
- **Used for:**
  - **Environment setup and troubleshooting** for onboarding (#4):
    - installing uv;
    - two local fixes on macOS 14. LightGBM and XGBoost now load scikit-learn's bundled libomp. The venv moved out of the iCloud-managed Desktop, whose File Provider hid the `.pth` files Python 3.12 needs.
    - Nothing from these fixes is committed.
  - **Code, tests and text** of my stream C tickets:
    - the bridge cells in `03_benchmark` (#85, CBR);
    - the RCT unit-test table and `tests/test_rct_smoke.py` (#86, C6).
  - **Reviews** of the spec amendments #74 and #81. Claude Code checked each claim against the code and the installed DoWhy 0.14, and drafted the approval text.
  - **Writing.** Issue comments, pull-request descriptions, my check-in message and this paragraph.
- **How the output was verified:**
  - **Numbers.** Each hand computation in the bridge cells is asserted against the library number it rebuilds:
    - FWL against OLS to 1e-10;
    - the hand DML θ against `LinearDML` to 1e-12;
    - the hand AIPW against E8 to 1e-9 pp.

    The section was rerun top to bottom with `RUN_MODE=dev`, and the RCT values quoted in #86 come from running the code.
  - **Tests and CI.** `uv run pytest -q` and `scripts/check_notebooks.py` pass locally, and CI must pass before a merge. The RCT smoke test checks every registered estimator against the answer key within the tie band.
  - **API facts.** Statements about DoWhy and EconML behaviour were checked against the installed packages, for example how `LinearDRLearner` clips the propensity.
  - **Oversight.**
    - I chose the tickets and approved each step that others see: comments, reviews and pull requests.
    - The design decisions are the team's and the spec's. Where Claude Code had to choose, it said so in the pull request, for example which draw the bridge cells use.
