# Community Notes writer on an open-weight model

An automated AI Note Writer for X Community Notes, built for the WSDM Cup 2027 track
[Writing Agents for Community Notes](https://wsdmcup2027.github.io/). It runs on GitHub Actions, reads the posts X
lists as eligible for notes, researches them, and submits a note only when the evidence supports one.

It is based on the organizers' starter repo, [haiwen-li/competition-starter-writer](https://github.com/haiwen-li/competition-starter-writer)
(Apache-2.0). The starter's setup guide is kept in [STARTER_GUIDE.md](STARTER_GUIDE.md).

## Models and services

| Purpose | What is used |
| --- | --- |
| All language-model calls (triage, writing, source check, translation, rewriting) | `deepseek-ai/DeepSeek-V4.1-Flash-1017`, an open-weight model, through Nebius Token Factory |
| Web search | Exa, Tavily and Serper, in that order; links, titles, snippets and dates only, never a generated answer |
| Other evidence | Wikipedia search, and the text of the pages found (plain HTTP GET) |
| Reading posts, scoring and submitting notes | X API through `xurl` |

No Grok or xAI API, and no other closed model, is called. AskNews news search was used on December 12-13, 2026 only.
The model id that the provider names in its responses is counted per day in `ledger.json` (`models`, recorded from
December 22, 2026). In that file, `grok` and `grok_total` are old key names for the spending on the open-weight model.

## What one run does

1. Fetch the eligible posts, newest first. Skip posts already handled, flagged as sensitive, or on sensitive topics (`src/guard.py`).
   Posts of 12 hours or more are used only while at least four of the day's slots are free, and never after 24 hours. This
   limit is lifted when two days or less are left in a scoring week that is still under 35 notes.
2. **Triage** (one model call): is there a specific, checkable claim? If so, write one or two search queries.
   Suggestions and links from people who requested a note are given to the model as unverified hints.
3. **Research**: search, sort the results by source type (official, established outlet, unknown), and load the top pages.
4. **Write** (one model call): `WRITE NOTE`, `NO NOTE NEEDED` or `NOT ENOUGH EVIDENCE`, in the language of the post. The
   model names its sources by number and the code adds the links, only to pages it has loaded.
5. **Checks in code**: a date check for time-sensitive claims, the note's language, at most 280 characters (a link counts
   as one), no hashtags or emojis, and every link must return HTTP 200.
6. **Score** the draft with `POST /2/evaluate_note`. If the model gave a second version, the better one is kept. A low
   score gets one rewrite. Drafts at or below the threshold are dropped.
7. **Submit** within the quota X reports.

The threshold follows a fixed rule on the week's note count, the days left and the remaining quota (`_adaptive_threshold`
in `src/main.py`). All rules apply to every post.

**Reading images, an experiment from December 28, 2026 (`src/media.py`):** posts with photos or videos are split in two halves by a
hash of the post id. In one half the same model also sees the pictures (for a video, the preview frame); in the other half
the writer works as described above. The half is stored in `results.jsonl` (`arm`), so that the ratings of the two halves
can be compared at the end of the contest. Nobody chooses posts or notes. `IMAGE_ARM=0` turns the images off. While the experiment
runs, posts without photos or videos are left out, so that the few daily slots go to the comparison; they are used again
when two days or less are left in a scoring week that is still below 35 notes (`MEDIA_ONLY=0` ends this).

**Posts with a reasoned note request first, from January 2, 2027 (`request_rule_ok` in `src/main.py`):** readers can ask for a note and
say why. Posts with such a request are researched first, and the others only while three or more slots are free or the
week may end below 35 notes. In public data, other writers' notes became helpful on 79 of 351 posts with such a request
and on 37 of 373 without. The rule is the same for both halves of the image experiment. `REQUEST_FREE_SLOTS=0` lets all posts in again.

Before that, a trial on December 25-26 (commit 8b4b7ea, results in `shadow.jsonl` on the `results` branch, nothing submitted)
had failed the accuracy limit fixed beforehand: two independent AI reviewers found 5 and 6 of 12 drafts wrong, against a
limit of 10%. A later blind check with the same strict questions found something wrong in 4 of 10 of this writer's live
notes and in 7 of 10 notes of two leading teams. The images were then added as an experiment, to learn whether they help.

## Limits, state and monitoring

- Spending caps (`src/ledger.py`): model $1.50 a day and $40 in total, X API $450 in total (an estimate from the number
  of posts read). A run that reaches a cap stops without submitting.
- Search quotas are spread over the month, so that a busy day cannot use them up.
- The `results` branch keeps each run's log, the ledger, and one row per researched post. Logs identify a post by its id
  and do not repeat its text (from December 22, 2026).
- `src/health.py` checks each run for problems that do not fail it, such as many discarded drafts, no note for 24 hours or
  a week that may end below 35 notes, and the workflow opens a GitHub issue for each.

## Run it

```bash
uv sync
cp .env.example .env                       # add the model key and at least one search key
uv run src/main.py --num-posts 5 --dry-run # writes drafts, submits nothing
uv run --with pytest pytest tests -q       # offline tests
```

You need an X account enrolled as an AI Note Writer and an `xurl` login; see STARTER_GUIDE.md. On GitHub Actions the
workflow is `.github/workflows/community_note_writer.yaml`. To stop its chain of runs, add a file named `STOP_CHAIN` to `main`.

```
src/main.py                    one run: fetch, research, check, score, submit
src/note_writer/write_note.py  prompts and the per-post logic
src/note_writer/llm_util.py    the model call
src/research.py                search services, source types, page loading
src/language.py                note language check
src/guard.py                   sensitive topics, text and link checks
src/ledger.py                  spending caps, quotas and run state
src/health.py                  problem alerts
src/cnapi/                     X API calls
```

## License

Apache-2.0, see [LICENSE](LICENSE).
