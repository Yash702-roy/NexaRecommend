# Offline recommendation evaluation

Measured model outputs from a chronological holdout. No superiority is claimed unless supported by the reported test metrics.

- Reviews: 701,528; users: 631,986; `parent_asin` products: 112,565.
- Split pairs: `{"test": 8409, "train": 18604, "validation": 8409}`; users excluded for insufficient history: 623,835.
- Effective partition pair fractions: `{"test": 0.23739483936536615, "train": 0.5252103212692677, "validation": 0.23739483936536615}`; short histories make these differ from the requested 80/10/10.
- Histories shorter than 10 interactions cannot receive a literal 80/10/10 per-user split while retaining at least one validation and test pair. Each eligible user receives at least one pair in all three partitions; this produces the measured global proportions above.
- Ranking metric sample: validation 500, test 500; relevant threshold: rating >= 4.
- Macro metrics omit users with no relevant products in the evaluated holdout; those users are counted.

## Test ranking metrics

| Model | Precision@5 | Recall@10 | NDCG@10 | MAP@10 | Precision@20 | Recall@20 | NDCG@20 | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | 0.000541 | 0.002703 | 0.001164 | 0.000676 | 0.000135 | 0.002703 | 0.001164 | 0.000195 |
| content_based | 0.002162 | 0.013514 | 0.009779 | 0.008559 | 0.000811 | 0.016216 | 0.010470 | 0.077147 |
| collaborative | 0.000541 | 0.002911 | 0.001233 | 0.000574 | 0.000270 | 0.002911 | 0.001205 | 0.003650 |
| svd | 0.000541 | 0.002703 | 0.002703 | 0.002703 | 0.000270 | 0.005405 | 0.003364 | 0.005826 |
| hybrid_baseline | 0.002162 | 0.016216 | 0.007867 | 0.005228 | 0.000946 | 0.018919 | 0.008558 | 0.029852 |
| hybrid_tuned | 0.002703 | 0.016216 | 0.010881 | 0.009170 | 0.000811 | 0.016216 | 0.010881 | 0.047944 |

## Test candidate availability and hits

The candidate-availability counts below show where held-out relevant products were lost. They distinguish unavailable products from candidates that ranked outside top K.

| Candidate generator / ranking | Users with relevant candidate | Relevant-hit users @5 | @10 | @20 |
|---|---:|---:|---:|---:|
| popularity | 7 | 1 | 1 | 1 |
| content_based | 9 | 4 | 5 | 6 |
| collaborative | 3 | 1 | 2 | 2 |
| svd | 10 | 1 | 1 | 2 |
| hybrid_baseline | 25 | 4 | 6 | 7 |
| hybrid_tuned | 25 | 5 | 6 | 6 |

Per-user relevant products, candidate intersections, candidate counts, and top-5/10/20 hits are available in `evaluation_report.json` under `sampled_test_user_diagnostics.users`.


## Hybrid tuning

- Tuning status: selected_on_validation.
- Baseline weights: `{"collaborative": 0.3, "content_based": 0.25, "popularity": 0.15, "svd": 0.3}`.
- Validation candidates: `{"hybrid_balanced": 0.020039557634546772, "hybrid_baseline": 0.016536340630302272, "hybrid_collaborative_svd_emphasis": 0.01101817490469363, "hybrid_content_emphasis": 0.029979232123263116, "hybrid_popularity_emphasis": 0.010724010815231222}`.
- Selected candidate: content_emphasis.
- Baseline test NDCG@10: 0.007867.
- Tuned selected test NDCG@10: 0.010881.

## Rating prediction

- SVD supported pairs: 226; unsupported: 311; MAE: 1.125701; RMSE: 1.304157.
- Other recommenders have no explicit held-out rating prediction method, so no rating error is reported for them.

## Cold start

- User history groups: `{"five_or_more_interactions": 681, "one_interaction": 5242, "two_to_four_interactions": 2228, "users_without_usable_training_history_in_full_dataset": 623835}`.
- Metadata products without training interactions: 102,195.
- Test products absent from training interactions: 4,586.
- Popularity fallback used for 0 sampled test users.

## Limitations

- Only users with at least three distinct user-product pairs can populate train, validation, and test partitions.
- Ranking metrics are macro averages over the configured deterministic user sample, not every eligible user.
- Candidate-based recommendation models cannot rank products absent from their candidate generation support; unavailable test products are counted.
- Content uses full-catalog metadata, which is assumed available at recommendation time; it does not use held-out ratings.
- Weight selection is limited to the configured finite candidate grid and validation user sample.
- SVD rating predictions use its existing explicit predict_rating interface and only supported test pairs.
