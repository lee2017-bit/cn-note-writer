# Note writer — changes from the starter

Base: haiwen-li/competition-starter-writer (Apache-2.0). Model: Grok via xAI API (web + X search).

Pipeline per run (all rules apply to every post; no per-note human involvement):
1. Fetch eligible posts (optionally several pages; deeper pages are older posts, useful in test mode).
2. Skip posts already processed, flagged `possibly_sensitive`, or matching sensitive-topic patterns (`src/guard.py`).
3. One Grok call per post: decide WRITE NOTE / NO NOTE NEEDED / NOT ENOUGH EVIDENCE / SKIP SENSITIVE, with confidence.
   Requesters' suggestions and suggested links are given as unverified hints. Low confidence -> skip.
4. Text checks: <=280 chars, at least one URL, no hashtags/emojis, no X/Twitter links; every URL must return HTTP 200.
5. `POST /2/evaluate_note`; submit only if claim_opinion_score > `MIN_CLAIM_OPINION` (default 0).
6. Submit within the daily quota (`GET /2/notes/quota` in live mode, `TEST_MAX_PER_DAY` in test mode) and the per-run cap.

Spend caps (`src/ledger.py`, state kept in the Actions cache): Grok $4/day and $190 total, X API (estimated) $450 total.
A run that hits a cap exits quietly.

Repository variables (optional): `TEST_MODE` (set to `false` only after admission), `MIN_CLAIM_OPINION`,
`GROK_DAILY_CAP_USD`, `GROK_TOTAL_CAP_USD`, `X_TOTAL_CAP_USD`, `TEST_MAX_PER_DAY`.
