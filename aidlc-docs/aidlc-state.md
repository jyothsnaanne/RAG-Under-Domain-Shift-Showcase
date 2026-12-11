# AI-DLC state

- **Intent:** Does RAG survive a domain shift? (`ideation/intent.md`)
- **Current phase:** Construction → **Gate 3 pending** (human review, then Operation)
- **Walk:** unit-major, solo

| Phase | Stage | Status |
|---|---|---|
| Ideation | 1.1 Intent, 1.3 Feasibility, 1.4 Scope, 1.7 Approval | [x] |
| Inception | 2.3 Requirements, 2.4 Stories, 2.6 Domain design (ADRs), 2.7 Units, 2.9 Delivery plan | [x] |
| Inception | 2.1 Reverse engineering, 2.5 Mockups, 2.8 Contracts | [S] skipped: greenfield, no UI |
| Construction | U1, U2: design + code + tests + **run on real data** | [x] |
| Construction | U3–U7: design + code + tests | [x] code · [x] U3 readers trained locally (B3, 2026-11-20) · [x] B4 deployed + KB indexed (us-east-2, 2026-11-21) · [x] B5 RAG + Exp 1/2 runs (2026-11-21) · [x] U5 agent evaluated locally (B6 Part A, 2026-11-22) · [x] U6 BERTScore, significance and error analysis (B8, 2026-11-21) · [x] AgentCore deploy + API linked (B6 Part B, 2026-11-22) · [x] B9 demo fixed and checked (2026-11-22) · [x] B9 teardown (2026-11-22; three log groups kept at the owner's choice) · [x] Final notebook in assignment format built and run (2026-11-22) · [ ] Student's own closing paragraphs, name, Dec 2 talk, Dec 7 submission |
| Construction | 3.6 Build and test (30 tests), 3.7 CI pipeline | [x] |
| Operation | 4.2 Provision, 4.3 Deploy, 4.4 Observability, 4.7 Cost and feedback | [ ] deployment guide steps 4–9 |

## Continue with the official AI-DLC tooling (optional)
AWS publishes AI-DLC as open-source workflows that run inside coding assistants:
<https://github.com/awslabs/aidlc-workflows>. Install them, open this repo in your assistant and run
`/aidlc` to keep working with the same phases and approval gates. The artifacts here follow its
phase and stage names, so you can pick up where this left off.
