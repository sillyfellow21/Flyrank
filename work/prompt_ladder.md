# Prompt ladder: "Explain this data" → a reusable data-review prompt

**Track:** FlyRank ML / Search Intelligence · **Model used for every run:** Claude Haiku in a fresh context with no memory, tools or files · **Date:** 2026-11-28

**Input data (identical in all six runs):** aggregate stats from the anonymized FlyRank starter table. No page, client or query-level data.

```
pages: 30000 | clients: 32 | window: trailing 90 days
column, mean, median
impressions_90d, 5200.4, 731
clicks_90d, 16.1, 1
ctr, 0.511, 0.07
avg_position, 16.3, 10.8
days_since_last_update, 46.1, 20
engagement_rate, 2.535, 0.0
trend_direction share: down 0.542, stable 0.199, up 0.146, new 0.075, flat 0.038
pages with days_since_last_update>=180 AND impressions_90d>=500: 17
```

Each version adds **one** layer to the previous one. Full prompts and full outputs are in the Appendix.

---

## V0: Baseline: `Explain this data`

**Output excerpt:** "Impressions and clicks are heavily skewed… CTR… if it is a percentage, the median page is at 0.07%… Takeaways: 1. Results are dominated by a few high-performing pages…"

- **What was wrong:** a tour of every column in turn. Reasonable statistics, but it supports no decision. The one actionable fact (17 stale-but-visible pages) is buried in the middle. It had to guess CTR units.
- **Next:** say what decision the answer is for.

## V1: + Clear goal ("…so I can decide which pages to review for a content refresh first this week")

- **What changed in the prompt:** added the decision.
- **What improved in the output:** it ended with a **prioritized work order**: the 17 pages first, then "down + high impressions + position 8–20", then "high impressions + low CTR". It finished with a concrete next step ("pull the page-level list for the 17"). The baseline gave none of this.
- **What still failed:** it started **overclaiming cause**: "pages where a refresh is most likely to pay off", "a refresh can recover them". A single snapshot can't support either. It still listed every column.
- **Next:** a constraint against causal language.

## V2: + Constraints (no causal claims; base rate next to every share)

- **What changed in the prompt:** observational-only rule, plus "state the base rate".
- **What improved in the output:** the causal promises disappeared. It wrote "17 pages (**0.06% of 30,000**)" and called "down 54.2%" "a share of all pages", the first time size was given for context.
- **What still failed (worse):** the reply got **longer and defensive**: a whole opening paragraph of disclaimers. It also made a **new factual error**: "CTR median 0.07 (**about 7%**)". The real figure is 0.07%. The constraint made it careful about claims but did nothing for accuracy.
- **Next:** give it the real column definitions instead of letting it guess.

## V3: + Real context (column definitions from the data dictionary)

- **What changed in the prompt:** defined `ctr` (already ×100), `avg_position` (0 = no data, 1,205 rows), `engagement_rate` and `trend_direction`.
- **What improved in the output:** CTR became correct (**0.07%**). It caught that the **1,205 zero positions (4.0%) bias the position mean and median**, something no earlier version could see. It added a real insight: "down is common, use it as a filter, not as a ranking". It also proposed how to actually test a refresh: compare refreshed pages with similar unrefreshed ones over 30 days.
- **What still failed:** it **contradicted itself**: it gave "median position 10.8 among pages with data", then later said the zeros might be included. It was still 418 words, an analyst memo rather than something an editor can act on.
- **Next:** fix the output shape and length.

## V4: + Output format (≤200 words; "Review this week" / "What the data says" / "Check first")

- **What changed in the prompt:** a three-part template with a word cap.
- **What improved in the output:** the first answer an editor can act on directly. Each priority group came with the **exact filter to pull it** (`trend_direction = "down" AND impressions_90d >= 500`). The memo shrank to about half its length, and the self-contradiction went away.
- **What still failed:** it ran to **219 words, over the 200 cap**. It followed the constraint mechanically: "This is associated with more pages losing visibility than gaining it" says nothing. Group 2 had no page count, and its reason was weak ("decline is the most common trend"). CTR dropped out completely.
- **Next:** show it what a strong item looks like.

## V5: + Example of a good item. ⚠️ This made it worse

- **What changed in the prompt:** one example priority item (an "under-clicked pages" filter), marked "style only, do not copy its content".
- **What improved in the output:** it learned the habit of stating a count or saying "count needs a query". Reasons got sharper ("lost impressions versus the prior 30 days; check whether the drop is recent").
- **What got worse:** it **copied the example almost word for word** as item #2, including the thresholds I made up (`impressions_90d >= 2,000 AND ctr < 0.05`). The output now recommends a filter nobody validated, and it ignored "do not copy". Length grew again to **228 words**. It also produced new filler ("only 17… suggests the stale-and-visible group is small").
- **Lesson:** with a small model and a tight format, one concrete example acts as content, not style. State the quality rules as rules instead. That is what the final prompt does.

---

## Side by side

| Run | Layer added | Words | Acts on a decision? | Factual errors | Causal overclaim |
|---|---|---|---|---|---|
| V0 | — | 314 | No | CTR units guessed | No |
| V1 | Goal | 446 | Yes, ordered list | — | **Yes** |
| V2 | Constraints | 518 | Yes | **CTR "about 7%"** | No |
| V3 | Context | 418 | Yes | Self-contradiction on position | No |
| V4 | Format | 219 | **Yes, with filters** | — | No (but filler) |
| V5 | Example | 228 | Yes | **Copied made-up thresholds** | No |

**Which layers earned their place:** the goal (it made the answer a decision), the context (it fixed the facts and surfaced the zero-position issue) and the format (it made the answer usable). The constraints were needed but cost length. The example hurt.

---

## Final reusable prompt

Replace the `[brackets]`. It works for any summary table, not only this one.

```text
I need to decide [THE DECISION — e.g. which pages to review for a content refresh first this week].
Explain the data below only as far as it helps that decision.

Context — column definitions:
[One line per column: what it measures, its units, and any special values
 — e.g. "ctr = clicks/impressions x 100, so 0.07 means 0.07%";
 "avg_position: 0 means no data, not rank 0".]

Rules:
- This is observational data. Do not claim an action will cause an outcome;
  use "associated with" / "suggests" only where it adds meaning.
- Put the base rate or the total next to every share or count you cite.
- Use only numbers from the data. If a count is not in the data, write "needs a query" —
  never invent thresholds or counts.

Output — max 200 words, exactly three parts:
1. "Do this first" — numbered groups in priority order. Each: the exact filter,
   the count (or "needs a query"), and a one-line reason naming the problem and the first fix.
2. "What the data says" — 3 bullets, each one a fact that changes the priority order.
3. "Check first" — up to 2 data-quality issues that could change the answer.

Before replying, check: under 200 words, no invented numbers, no causal claims.

Data:
[PASTE SUMMARY TABLE]
```

**Why it's built this way:** it keeps V1's goal, V2's constraints, V3's context and V4's format. It replaces V5's example with written quality rules ("never invent thresholds", "reason names the problem and the first fix"). It also adds a self-check line aimed at the word-cap overruns in V4 and V5.

---

## Appendix: full prompts and outputs

### V0 prompt

```text
Explain this data

pages: 30000 | clients: 32 | window: trailing 90 days
column, mean, median
impressions_90d, 5200.4, 731
clicks_90d, 16.1, 1
ctr, 0.511, 0.07
avg_position, 16.3, 10.8
days_since_last_update, 46.1, 20
engagement_rate, 2.535, 0.0
trend_direction share: down 0.542, stable 0.199, up 0.146, new 0.075, flat 0.038
pages with days_since_last_update>=180 AND impressions_90d>=500: 17
```

### V0 output

> Here is what the summary shows.
> 
> Scope: 30,000 pages across 32 clients, looking at the trailing 90 days.
> 
> Impressions and clicks are heavily skewed. Mean impressions are about 5,200 but the median is 731, so a small number of high-traffic pages pull the average up. Clicks are similar: mean 16.1, median 1. Most pages get almost no clicks.
> 
> CTR has the same pattern: mean 0.511 but median 0.07. Check the units before reading these. If CTR is a percentage, the median page is at 0.07%, and the mean is pulled up by outliers. If it is a fraction, 0.07 would be 7%, which would be an unusually high median, so the percentage reading is more likely.
> 
> Average position is 16.3 by mean and 10.8 by median, so the typical page ranks around the top of page two, with a tail of weaker pages.
> 
> Freshness: the median page was last updated 20 days ago, but the mean is 46.1, so some pages have gone a long time without updates. 17 pages have not been updated in 180+ days and still get at least 500 impressions. Those are the most useful refresh candidates.
> 
> Engagement rate has a median of 0.0 with a mean of 2.535. Most pages record no engagement, and a minority carry the average. Treat this metric with caution unless you confirm how it is defined and collected.
> 
> Trend direction across pages: down 54.2%, stable 19.9%, up 14.6%, new 7.5%, flat 3.8%. These shares sum to 100%. More than half of pages are trending down, which is the main concern in this summary.
> 
> Takeaways:
> 1. Results are dominated by a few high-performing pages. Use medians when describing typical performance.
> 2. Most of the portfolio is declining, and the 17 stale, still-visible pages are a concrete place to start.
> 3. Confirm the units for CTR and the definition of engagement_rate before using them in decisions.


### V1 prompt

```text
Explain this data so I can decide which pages to review for a content refresh first this week.

pages: 30000 | clients: 32 | window: trailing 90 days
column, mean, median
impressions_90d, 5200.4, 731
clicks_90d, 16.1, 1
ctr, 0.511, 0.07
avg_position, 16.3, 10.8
days_since_last_update, 46.1, 20
engagement_rate, 2.535, 0.0
trend_direction share: down 0.542, stable 0.199, up 0.146, new 0.075, flat 0.038
pages with days_since_last_update>=180 AND impressions_90d>=500: 17
```

### V1 output

> Here is how I'd read this, and where to start this week.
> 
> What the numbers say
> 
> The data covers 30,000 pages across 32 clients over the trailing 90 days. The mean and median are far apart for almost every column, so the averages are being pulled up by a small group of very large pages. Use the medians to describe a typical page.
> 
> - Impressions: median 731, mean 5,200. Most pages get few impressions; a minority get a lot.
> - Clicks: median 1, mean 16. Most pages get almost no clicks.
> - CTR: median 0.07, mean 0.511. The units aren't labeled here, so confirm whether this is a percent before comparing it to anything.
> - Average position: median 10.8, mean 16.3. A typical page ranks on page one, but the tail ranks much lower.
> - Days since last update: median 20, mean 46. The typical page was updated recently; a long tail has gone stale.
> - Engagement rate: median 0.0, mean 2.5. Most pages show no engagement, and the average comes from a few outliers.
> - Trend: 54% of pages are trending down, 20% stable, 15% up, 8% new, 4% flat. Across the set, more pages are losing ground than gaining it.
> 
> Where to start
> 
> Your filter already gives a useful first batch: 17 pages have not been updated in 180+ days and still get at least 500 impressions over 90 days. That is a small set you can finish this week, and they are the pages where a refresh is most likely to pay off. They are stale but still visible, so people are finding them.
> 
> After those 17, I'd work through these groups in order:
> 1. Pages with high impressions, a trend of "down", and a position between about 8 and 20. These are close to page one and slipping, so a refresh can recover them.
> 2. Pages with high impressions and low CTR. They rank but don't get clicked, so the title and description may be the problem.
> 3. Stale pages with lower impressions. Lower priority, since fewer people see them.
> 
> Caveats
> 
> - These are summary statistics only. I can't see which pages are in the 17 or which clients they belong to, so I can't name specific pages from this.
> - The mean-vs-median gap means a few very large pages drive most of the totals. Check whether any single client or page dominates before deciding on resource allocation.
> - Engagement rate has a median of 0.0, so it may not be tracked consistently. Don't use it to rank pages until you've checked the definition.
> 
> Next step: pull the page-level list for the 17 stale, high-impression pages, sorted by impressions, and start there.


### V2 prompt

```text
Explain this data so I can decide which pages to review for a content refresh first this week.

Constraints: this is one observational snapshot, so do not claim that refreshing will cause recovery or traffic gains; use 'associated with' / 'suggests' language. Put the base rate next to any share you cite (e.g. 54% of pages are trending down).

pages: 30000 | clients: 32 | window: trailing 90 days
column, mean, median
impressions_90d, 5200.4, 731
clicks_90d, 16.1, 1
ctr, 0.511, 0.07
avg_position, 16.3, 10.8
days_since_last_update, 46.1, 20
engagement_rate, 2.535, 0.0
trend_direction share: down 0.542, stable 0.199, up 0.146, new 0.075, flat 0.038
pages with days_since_last_update>=180 AND impressions_90d>=500: 17
```

### V2 output

> Here is how I'd read this snapshot, and a suggested order for this week's content refresh.
> 
> **What the data covers.** This is one observational snapshot of 30,000 pages across 32 clients, using a trailing 90-day window. It shows where pages stand, not what a refresh would do. Any link between updating pages and later results would be associated with the refresh at best, not caused by it, so I'd treat the pattern below as a guide for where to look, not as proof of an effect.
> 
> **Trend direction (base = all 30,000 pages).**
> - Down: 54.2% of pages. This is the largest group, and it's the main reason to look at refresh candidates.
> - Stable: 19.9%
> - Up: 14.6%
> - New: 7.5%
> - Flat: 3.8%
> 
> The shares sum to 100%. The 54.2% down figure is a share of all pages, so it doesn't tell us how many of the down pages are worth fixing.
> 
> **Skew matters more than the averages.** Most metrics have a mean far above the median, which means a small group of very large pages pulls the averages up:
> - Impressions (90d): mean 5,200 vs. median 731
> - Clicks (90d): mean 16.1 vs. median 1
> - CTR: mean 0.511 vs. median 0.07 (about 7%)
> - Average position: mean 16.3 vs. median 10.8
> - Days since last update: mean 46.1 vs. median 20
> 
> So a typical page gets about one click in 90 days. Use medians, or rank pages directly, rather than quoting the means.
> 
> **Staleness.** The median page was updated 20 days ago, but the mean is 46 days, so a tail of older pages exists. Only 17 pages (0.06% of 30,000) are both 180+ days since their last update and have at least 500 impressions in 90 days. That is a small, reviewable set, and it's the one group where staleness and visibility overlap.
> 
> **Suggested order for this week:**
> 1. Review the 17 pages that are 180+ days stale and have 500+ impressions. This is a short list, and each page has real search exposure, so a refresh has a clear chance to be useful. Check each one by hand before editing.
> 2. Next, pull the pages that are trending down and have high impressions. Rank them by impressions, and check whether their average position sits in the 11 to 20 range, where small improvements can move a page up. The snapshot doesn't break down position by trend, so this step needs one more query.
> 3. Leave the low-impression pages (median 731 impressions, and many pages are far below that) for later. Their median of 1 click means a refresh there is unlikely to show up in the numbers.
> 
> **Caveats:**
> - The engagement_rate median is 0.0, so that field may be sparse or defined differently than expected. Confirm its definition before ranking pages by it.
> - The 17-page count is a snapshot. Re-running the same filter next week may return a different number.
> - Nothing here says which pages to refresh will improve. It only says these pages have visibility and haven't been touched recently, which makes them a reasonable place to start reviewing.


### V3 prompt

```text
Explain this data so I can decide which pages to review for a content refresh first this week.

Constraints: this is one observational snapshot, so do not claim that refreshing will cause recovery or traffic gains; use 'associated with' / 'suggests' language. Put the base rate next to any share you cite (e.g. 54% of pages are trending down).

Context (column definitions): one row per page. ctr = clicks/impressions x 100, so 0.07 means 0.07%. avg_position = mean Google Search Console position, lower is better, and 0 means "no position data" (1,205 rows). engagement_rate = engaged sessions / sessions x 100 (0-100). trend_direction compares last-30-day vs previous-30-day impressions: down = below -20%, up = above +20%.

pages: 30000 | clients: 32 | window: trailing 90 days
column, mean, median
impressions_90d, 5200.4, 731
clicks_90d, 16.1, 1
ctr, 0.511, 0.07
avg_position, 16.3, 10.8
days_since_last_update, 46.1, 20
engagement_rate, 2.535, 0.0
trend_direction share: down 0.542, stable 0.199, up 0.146, new 0.075, flat 0.038
pages with days_since_last_update>=180 AND impressions_90d>=500: 17
```

### V3 output

> Here is what this snapshot shows and where I would start this week. It is one observational snapshot, so it can point to pages worth reviewing, but it cannot show that a refresh will cause recovery or traffic gains.
> 
> **What the data covers**
> - 30,000 pages across 32 clients, trailing 90-day window, one row per page.
> - trend_direction compares the last 30 days with the previous 30 days of impressions (down = below -20%, up = above +20%).
> 
> **Headline numbers (with base rates)**
> - Trend: 54.2% of pages are down, 19.9% stable, 14.6% up, 7.5% new, 3.8% flat. Down is the largest group, so "down" on its own is common. Use it as a filter, not as a ranking.
> - Staleness: median 20 days since last update, mean 46.1. The mean sits well above the median, so a long tail of pages has not been updated for months.
> - Search volume: median impressions 731 and median clicks 1 over 90 days. Median CTR is 0.07% (mean 0.511%). Most pages get very little search traffic, and a small share carries most of the volume (the mean far above the median suggests this).
> - Position: median 10.8 among pages with data.
> - Only 17 pages (about 0.06% of the 30,000) are both stale (180+ days since update) and have 500+ impressions over 90 days.
> 
> **Suggested order for this week's review**
> 1. Start with the 17 stale, high-impression pages. That list is small enough to review by hand, and a refresh there is an easy first test. Nothing in the snapshot says a refresh would change their traffic.
> 2. Next, pull pages that are trend "down" and have high impressions, sorted by days since last update. The snapshot gives only the marginal counts, not this intersection, so this needs a query against the underlying table.
> 3. Leave "new" and "flat" for later. New pages have no meaningful trend baseline yet.
> 
> **Checks before relying on this**
> - avg_position: 1,205 rows (4.0%) have 0, which means no data. If the reported mean (16.3) and median (10.8) include those zeros, both are biased. Recompute excluding them.
> - engagement_rate: the median is 0.0, so at least half of pages show zero engagement. Confirm whether that reflects real behavior or missing session data before using engagement to rank pages.
> - Any link between refreshing and later traffic is associated with the snapshot, not established by it. To measure a refresh, compare refreshed pages with similar stale pages that were not refreshed, over the following 30 days.


### V4 prompt

```text
Explain this data so I can decide which pages to review for a content refresh first this week.

Constraints: this is one observational snapshot, so do not claim that refreshing will cause recovery or traffic gains; use 'associated with' / 'suggests' language. Put the base rate next to any share you cite (e.g. 54% of pages are trending down).

Context (column definitions): one row per page. ctr = clicks/impressions x 100, so 0.07 means 0.07%. avg_position = mean Google Search Console position, lower is better, and 0 means "no position data" (1,205 rows). engagement_rate = engaged sessions / sessions x 100 (0-100). trend_direction compares last-30-day vs previous-30-day impressions: down = below -20%, up = above +20%.

Output format: max 200 words. Exactly three parts: (1) 'Review this week' - a numbered list of page groups in priority order, each with the filter to pull it and one reason; (2) 'What the data says' - 3 bullets; (3) 'Check first' - up to 2 data-quality bullets.

pages: 30000 | clients: 32 | window: trailing 90 days
column, mean, median
impressions_90d, 5200.4, 731
clicks_90d, 16.1, 1
ctr, 0.511, 0.07
avg_position, 16.3, 10.8
days_since_last_update, 46.1, 20
engagement_rate, 2.535, 0.0
trend_direction share: down 0.542, stable 0.199, up 0.146, new 0.075, flat 0.038
pages with days_since_last_update>=180 AND impressions_90d>=500: 17
```

### V4 output

> **Review this week**
> 1. Stale, visible pages: `days_since_last_update >= 180 AND impressions_90d >= 500` (17 pages). Reason: old content that still gets meaningful impressions, the smallest and clearest set to start with.
> 2. Declining, visible pages: `trend_direction = "down" AND impressions_90d >= 500`. Reason: decline is the most common trend, so this narrows it to pages with enough volume to matter.
> 3. Near-page-one pages: `avg_position > 10 AND avg_position <= 20 AND impressions_90d >= 500`. Reason: these sit just off the first page, which suggests a possible refresh opportunity.
> 
> **What the data says**
> - 54.2% of pages are trending down (base: all 30,000 pages), versus 14.6% trending up. This is associated with more pages losing visibility than gaining it.
> - Impressions are highly skewed: median 731 versus mean 5,200 per 90 days, so a small share of pages carries most of the visibility.
> - Median days since last update is 20, but the mean is 46, suggesting a long tail of stale pages. Only 17 of 30,000 (0.06%) are both stale and visible.
> 
> **Check first**
> - avg_position uses 0 for no data (1,205 rows, 4.0% of pages). Exclude these before filtering on position, since they pull the mean down.
> - engagement_rate has a median of 0.0. Confirm whether 0 means no engagement or missing data before relying on it.


### V5 prompt

```text
Explain this data so I can decide which pages to review for a content refresh first this week.

Constraints: this is one observational snapshot, so do not claim that refreshing will cause recovery or traffic gains; use 'associated with' / 'suggests' language. Put the base rate next to any share you cite (e.g. 54% of pages are trending down).

Context (column definitions): one row per page. ctr = clicks/impressions x 100, so 0.07 means 0.07%. avg_position = mean Google Search Console position, lower is better, and 0 means "no position data" (1,205 rows). engagement_rate = engaged sessions / sessions x 100 (0-100). trend_direction compares last-30-day vs previous-30-day impressions: down = below -20%, up = above +20%.

Output format: max 200 words. Exactly three parts: (1) 'Review this week' - a numbered list of page groups in priority order, each with the filter to pull it and one reason; (2) 'What the data says' - 3 bullets; (3) 'Check first' - up to 2 data-quality bullets.

Example of a good priority item (style only, do not copy its content): "2. Visible but under-clicked: impressions_90d >= 2,000 AND ctr < 0.05 (~N pages - state the count or say it needs a query). Why: seen often, rarely clicked; review title and meta first."

pages: 30000 | clients: 32 | window: trailing 90 days
column, mean, median
impressions_90d, 5200.4, 731
clicks_90d, 16.1, 1
ctr, 0.511, 0.07
avg_position, 16.3, 10.8
days_since_last_update, 46.1, 20
engagement_rate, 2.535, 0.0
trend_direction share: down 0.542, stable 0.199, up 0.146, new 0.075, flat 0.038
pages with days_since_last_update>=180 AND impressions_90d>=500: 17
```

### V5 output

> **Review this week**
> 
> 1. Stale but still visible: days_since_last_update >= 180 AND impressions_90d >= 500 (17 pages). Why: old content that still gets search demand; the clearest refresh candidates.
> 2. Visible but under-clicked: impressions_90d >= 2,000 AND ctr < 0.05 (count needs a query). Why: seen often, rarely clicked; review title and meta first.
> 3. Declining with volume: trend_direction = down AND impressions_90d >= 500 (count needs a query; 54.2% of all pages are down). Why: lost impressions versus the prior 30 days; check whether the drop is recent.
> 
> **What the data says**
> 
> - 54.2% of pages are trending down, against 14.6% up, 19.9% stable, 7.5% new and 3.8% flat.
> - Median clicks_90d is 1 and median ctr is 0.07%, against means of 16.1 and 0.511%, so a small set of pages appears to carry most clicks.
> - Median days_since_last_update is 20 but the mean is 46.1, and only 17 pages are both stale and visible, which suggests the stale-and-visible group is small.
> 
> This is one snapshot, so these filters show where to look first, not what a refresh will cause.
> 
> **Check first**
> 
> - 1,205 rows have avg_position = 0 (no data, about 4.0% of 30,000). Exclude them from position filters rather than reading them as rank 0.
> - Median engagement_rate is 0.0, so many pages may lack sessions or analytics. Confirm before using engagement as a filter.

