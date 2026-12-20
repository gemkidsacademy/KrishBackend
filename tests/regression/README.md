# Regression tests

Re-run these whenever the chatbot code, prompt, model, website or shared
Google Doc changes.

| What | Command | Cost |
| --- | --- | --- |
| Offline tests (no network, no OpenAI) | `pytest tests --ignore=tests/regression` | free |
| Live guest chatbot checks | `RUN_LIVE_TESTS=1 pytest tests/regression -v` | a few US cents |

The live checks also run from GitHub: **Actions → Regression tests → Run workflow**,
after every change to `main` (5 minutes later, once Railway has deployed),
and every 5 days at 7:00 am Sydney time (summer) / 6:00 am (winter).

## Adding a case
Add an entry to `guest_chatbot_cases.py`: the question, the facts that must
appear (`all_of` / `any_of`) and anything that must never appear (`none_of`).
Give dated facts (camp dates, prices) a `valid_until` so they stop running
after the event. Add a case for every bug found, so it can't come back.
