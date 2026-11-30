# AI disclosure

The course syllabus requires each submitted assignment to list the AI tools used, by product name and version. This file holds each member's disclosure. The submitted notebook (section 0) and the closing slide each carry a one-line summary that links here.

Each member adds or updates their own section by PR, by Sat 2026-12-05.

For each tool, say:
- **Tool and version:** the product name and model version.
- **Used for:** what you used it for (for example code drafting, debugging, writing, slide text).
- **How the output was verified:** for example "all numbers reproduced by running the code ourselves", "every API call checked against the installed package".

## Ryan

*Covers my work through 2026-11-29. I will update it before the 12-07 deck freeze.*

- **Tool and version:**
  - Claude Code 2.1.330 in the Claude desktop app 6.28899.6 (macOS), with Claude Opus 5.5 (`claude-opus-5-5`) for all main work and every review agent.
  - During planning, Claude Code also ran three short helper agents on smaller models: one on Claude Sonnet 5.5 (a web search on package versions) and two on Claude Haiku 5.5 (reading dataset web pages).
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
  - **Reviews** of Hoon's five pull requests (#69 to #73), as his review partner.
  - **Writing.** Pull-request descriptions, issue comments, spec amendments and team messages.
- **How the output was verified:**
  - **Numbers.** Claude Code reran every notebook section I own on my Mac.
    - Each number matches the value the spec records: the §3 answer key, the §6.3 scenario table, and the §4.2 and §4.4 pilot values, which Claude also produced while drafting the spec.
    - The dollars per letter match the paper's Table 2A.
    - At setup, `scripts/validate_karlan_list.py` checked our data against the paper's Tables 1 and 2A, and #58 showed that the file is byte-identical to the Dataverse original.
  - **Tests.**
    - Every pull request that added toolkit code (#56, #59 to #64 and #67) added unit tests. A1's notebook code is checked by asserts in the notebook and by `tests/test_data.py`.
    - For #59 to #64 and #67, a Claude review agent also planted faults one at a time and checked that a test failed.
  - **Reviews before merging.**
    - Before #59 to #64 and #67, three or four Claude agents each reviewed the change from one angle (spec, statistics, notebook conventions, planted faults). A skeptic agent tried to refute each finding, and Claude Code fixed the ones that held up.
    - For Hoon's pull requests, one agent per pull request reviewed and reran it, and a second tried to refute each finding. I read the reviews before posting them.
  - **CI and partner review.**
    - CI (GitHub Actions) runs the tests and notebook checks on every pull request and every push to main, and it must pass before a merge.
    - Hoon reran and approved seven of my pull requests (#57 and #59 to #64), using Claude Code with Claude Opus 5.5 himself.
    - #56, #58, #66 and #67 merged without a partner approval. Of these, only #67 (power and dollars) feeds the final numbers.
  - **Oversight.**
    - I chose every ticket and design decision, and I gave the go-ahead for every merge except #56.
    - Within a ticket, Claude Code ran in auto mode: it committed, pushed, opened pull requests and posted routine comments without asking each time.
    - From my reviews of Hoon's pull requests (11-29) on, every review, amendment and team decision was posted only after I read the draft.

## Adi

<!-- To be filled by Adi. -->

## Hoon

<!-- To be filled by Hoon. -->

## Yuta

<!-- To be filled by Yuta. -->
