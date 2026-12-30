# Content-based recommendation report

These are item-to-item similarity recommendations, not evaluation results and not personalized user recommendations.

## Dataset and text diagnostics

- Metadata products: 112,590.
- Products with usable text: 112,588.
- Products without usable text: 2.
- Products with nonzero TF-IDF vectors: 112,560.
- Selected text fields: title, description, features, store.
- Configured fields absent from metadata: (none).
- Candidate fields absent from metadata: brand.

### Field quality counts

| Field | Null | Blank string | Literal missing string | Empty list | Usable value |
|---|---:|---:|---:|---:|---:|
| `title` | 0 | 12 | 0 | 0 | 112,578 |
| `description` | 0 | 0 | 0 | 93,428 | 19,162 |
| `features` | 0 | 0 | 0 | 95,213 | 17,377 |
| `store` | 11,331 | 0 | 5 | 0 | 101,254 |
| `categories` | 0 | 0 | 0 | 112,590 | 0 |

## TF-IDF and sparse storage

- Vocabulary size: 200,000.
- Matrix shape: `[112590, 200000]`.
- Nonzero entries: 4,902,363.
- CSR storage: 59,278,720 bytes (data 39,218,904, indices 19,609,452, indptr 450,364).
- Vectorizer configuration: `{"lowercase": true, "max_df": 0.98, "max_features": 200000, "min_df": 2, "ngram_range": [1, 2], "norm": "l2", "stop_words": "english", "sublinear_tf": true}`.
- Similarity is computed for one source row at a time; no dense all-pairs matrix is built.

## Sample similar products

### `0005946468` — Patanjali Moisturizer Cream - Pack of 2

| Rank | parent_asin | Title | Cosine similarity |
|---:|---|---|---:|
| 1 | `B07JMM93FG` | PATANJALI Saundarya Swarn Kanti Fairness Cream, 15gm (Pack of 1) | 0.607016 |
| 2 | `B078NCVFHK` | Patanjali Body Cleanser - Haldi Chandan Kanti, 150 gm (Pack Of 5) | 0.546109 |
| 3 | `B07PR77ZBS` | Patanjali Herbal Mehandi 100 gm (pack of 5) | 0.540193 |
| 4 | `B07BZ696RL` | Patanjali Herbal Kajal (3 Grams) | 0.522005 |
| 5 | `B00KVOJJKW` | Patanjali Divya Badam Rogan 60ml | 0.516778 |

### `0123034892` — Yardley Lace Satin Deodorant Spray for women 150 ml (Pack of 2)

| Rank | parent_asin | Title | Cosine similarity |
|---:|---|---|---:|
| 1 | `9977113351` | Yardley London Lace Deodorant Spray - for Women (150 ml) | 0.787340 |
| 2 | `9932877034` | Yardley Red Rose Deodorant Bottle for Women, 150 ml (Pack of 2) - HerbalStore_247 | 0.382850 |
| 3 | `B01MZF9W9B` | Axe Men's Deodorant, Body Spray Mature 150 ML (Pack Of 2) | 0.370716 |
| 4 | `B002EOX2I2` | Hair Spray Logona 150 ml Spray | 0.347831 |
| 5 | `B083WTWQGB` | Eva Flirty Moves Deodorant Spray For Women - Pack of 2 | 0.343434 |

### `0124784577` — WOW Organics Apple Cider Vinegar Shampoo - 300 mL

| Rank | parent_asin | Title | Cosine similarity |
|---:|---|---|---:|
| 1 | `B079GX4KDC` | FABEYA Apple Cider Vinegar Gel, 340 millilitre | 0.613720 |
| 2 | `B01N1FTX77` | TrueCider Gentle Cleansing Kit with Organic Apple Cider Vinegar | 0.447028 |
| 3 | `B0BG6WX4DH` | AG Care Natural Remedy Apple Cider Vinegar Leave On Mist | 0.440068 |
| 4 | `B08N2FLVSD` | Pure Biology Apple Cider Vinegar Clay Face Mask, Exfoliate & Cleanse, Anti Aging Skin Care for Men & Women | 0.411294 |
| 5 | `B0779LXFPJ` | Creme Of Nature Argan Oil Apple Cider Vinegar Rinse 15.5 Ounce (460ml) (2 Pack) | 0.351842 |

## Reproduction inputs

- Metadata input: `C:\Users\Yash Kumar Roy\Desktop\NexaRecommend\data\processed\metadata.parquet` (SHA-256 `b2778e4db958fba52e824d96406c00f6d3240ddf324f91b0b7b3fcd7edf31373`).
- Configuration: `configs\content_based.json` (SHA-256 `36209a7dfe11790981e6ccaaa4f19278d4dfa1c2a6f42e988a1c97bca29b526e`).
