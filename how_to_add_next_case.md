# How to add the next case study

## Where it goes
- **Page:** `docs/cases/<case-slug>/index.html` in this repo. It is served by GitHub Pages at
  `https://sillyfellow21.github.io/Flyrank/cases/<case-slug>/`.
- **Index:** add one line linking to the new page under "More case studies" at the bottom of `docs/index.html`.
- **Work:** notebooks go in `work/notebooks/`, named `case<NN>_<slug>.ipynb`.

## Steps (one Claude conversation, about 1 hour)
1. Open the same Claude Project (see "Build context" below) and say: "New case: <one-line question>. Use the three-beat shape and the paper's page style."
2. Fill in the Week 2 three-beat shape:
   - **Problem:** 2 sentences covering the decision supported and the starting baseline.
   - **What I did:** 3–5 bullets covering the data slice, the baseline, the model, and the validation (grouped/time split, leakage check).
   - **What came of it:** 2 sentences giving the metric vs. baseline and base rate, and the decision it changes, in "observed / suggests" language.
3. Copy the `<style>` block from `docs/index.html` into the new page, then fill in the three beats.
4. Run a privacy scan: no client names, domains, URLs, raw queries or tokens.
5. Commit and push, wait about 2 minutes, then open the URL in a private window.

## Next real piece of work
**Case 02 — Growth/momentum prediction with a clean future window.** Use the full Hugging Face warehouse (DuckDB over `hf://`). Build features from weeks 1–8 and label pages by their sessions trend in weeks 9–12, using a time-aware split plus a client-grouped holdout. Compare against the stale-and-visible rule at the same k. This closes the capstone's biggest gap: no temporal validation.

## Reminder
- Calendar file: [`reminders/next-case.ics`](reminders/next-case.ics). It sets "Add Case 02 to portfolio" every 2 weeks on Fridays at 10:00 (Asia/Dhaka), 3 times, starting **2026-12-11**, with a 1-day alert.
- Import it once: Google Calendar → Settings → Import & export → Import → choose the file. Take a screenshot of the event as evidence.

## Build context (keep it)
- Keep the Claude Project used for this track (voice, stack, identity kit). Don't delete or archive it.
- Its project knowledge should contain `docs/index.html`, this note, and `skills/README.md`.
- This repo is the code context: Claude Code reads `CLAUDE.md` → `skills/README.md` automatically.
