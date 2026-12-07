# Data card: Commerce LLM Lab synthetic store

## Summary

A fully synthetic online store: a product catalog with customer reviews, grounded customer questions with
cited answers, review summaries, and search queries with graded product relevance labels. It was built to
fine-tune and evaluate a small language model as a shopping assistant. Products, brands, customers and
reviews are fictional; real brand names appear only as comparisons or compatibility notes (see Known issues).

| Item | Count |
|---|---|
| Products | 1,994 (10 categories, 200 product types) |
| Reviews | 15,775 (2-14 per product, median 55 words) |
| Q&A items (verified) | 11,675 of 11,964 generated |
| Review summaries | 1,994 |
| Search queries | 995 |
| Query-product pairs (labels agreed) | 18,437 of 19,870 |

Exact statistics: [`results/data_stats.json`](results/data_stats.json).

## How it was made

All generation used **Kimi-K2.6** (Modified MIT license; its terms put no restriction on outputs), served
on Azure AI Foundry, in December 2026. Every call is cached on disk, so re-running the scripts with the same
cache reproduces the data exactly; the cache itself is not published. Code: `src/commerce_llm_lab/data/` and `scripts/generate_*.py`.

1. **Catalog.** Ten fixed categories; 20 product types per category proposed by the model; 10 product briefs
   per type with an assigned price tier; then one product page (attributes, description) with its reviews.
   Real brand names are rejected by a blocklist, and near-duplicate titles are dropped.
2. **Reviews.** The code, not the model, draws each product's latent quality, review count, star ratings
   (J-shaped, by quality), review lengths, reviewer personas and noise from a fixed seed. Noise includes
   typos, off-topic reviews (shipping, seller), reviews that contradict a listed spec, and reviews that
   mention details not on the page. Outputs that miss the requested ratings or lengths are re-sampled.
3. **Q&A.** For each product, six questions of code-chosen types: answerable from the listing, from
   reviews, from both, overall opinion, conflict (only when a review contradicts the listing), and
   unanswerable. Answers cite their sources (`listing` or review ids). A second, independent call answers
   the same questions without seeing the first answers; an item is kept only if both agree on
   answerability and share a citation (agreement 99-100% for most types, 90% for unanswerable).
4. **Summaries.** One review summary per product, with a bracketed review id after each claim.
5. **Relevance.** Five queries per product type (broad, attribute, use case, budget, misspelled). Each
   query has 20 candidates (its own type, other types in the same category, other categories), labeled
   exact / substitute / complement / irrelevant twice by independent calls; only agreeing labels are kept
   (93%).

## Splits

Product types are split 16/2/2 per category (train/val/test), and everything follows the product type:
products, their Q&A items and summaries, and the search queries with their candidates, which are drawn only
from products of the same split. No product type, product, review or query appears in two splits, in any
task, so the test split measures generalization to product types never seen in training.

| Split | Products | Q&A | Relevance queries |
|---|---|---|---|
| train | 1,594 | 9,328 | 795 |
| val | 200 | 1,176 | 100 |
| test | 200 | 1,171 | 100 |

## Known issues

- **Summaries are imperfect.** An LLM judge rates the generated test-split reference summaries 3.94/5 on faithfulness:
  they sometimes miscount star ratings and overgeneralize from one review ("most reviewers", "consistently").
  The fine-tuned model learned this; preference optimization later fixed most of it.
- **Complement labels are rare** (2% of agreed pairs, 18 in the test split), so per-label results for that class are noisy.
- **Citation choices reflect the generator.** Citation F1 against these references measures agreement with
  the generator's citation habits, not correctness.
- **Real brand names in reviews and specs.** Brand names are blocked for the fictional products themselves,
  but some reviews compare a product with a real one ("my last IKEA board", "the Bose ANC was smoother")
  and some specs list compatibility ("works with Nespresso OriginalLine pods"). These comparisons are
  invented, not real product experiences.
- **Synthetic style.** Text is fluent model output; real reviews are messier than even the injected noise.
- **English only.**

## Intended use

Research and teaching on grounded question answering, summarization with citations, product relevance and
small-model post-training. Not for training systems that make claims about real products.
