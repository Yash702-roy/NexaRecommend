# Popularity recommender report

Reproducible report generated from the configured processed training reviews and metadata.
No train/test split has been performed in this milestone; all rows in the configured processed review file are used.

## Model configuration

- Global training rating mean: 3.960245.
- Prior weight: 10.0.
- Reviews used: 701,528.
- Products ranked: 112,565.
- Formula: `(v * R + m * C) / (v + m)`.
- Rationale: A prior weight of 10 gives the global training mean the same score weight as ten reviews. It moderates small-sample ratings while still allowing well-supported product ratings to dominate; it is a Bayesian smoothing strength, not a review-count cutoff or percentile threshold.

## Top recommendations

| Rank | parent_asin | Title | Training reviews | Mean rating | Popularity score |
|---:|---|---|---:|---:|---:|
| 1 | `B00H3WGN9K` | Organic Luxury Handmade 4 Bar Soap Gift Set by KEOMI NATURALS - Gift Boxed & Ready to Give - 100% Pure Essential Oils - PAMPER THEM w/LUXURY WHILE LIFTING THEIR SPIRITS | 117 | 4.9402 | 4.863011 |
| 2 | `B01N47XMWS` | 1.5" Heart Shape Kraft Paper Thank You Adhesive Label, 500 Stickers per Roll, Love Shape, 1-1/2 Inch | 212 | 4.9009 | 4.858570 |
| 3 | `B07C97XHJH` | Unicorn Hair Ties and Bracelet Party Favors - 8 Pack (16 pieces) – Girls Birthday Party - Premium Quality and Unique Design | 106 | 4.9245 | 4.841400 |
| 4 | `B0C9CWKY9G` | Picoway 20 Pack Mouse Ears Solid Black and Red Bow Headband | 1,153 | 4.8456 | 4.838007 |
| 5 | `B07M6MXTH2` | Beinou Hair Bow Holder Unicorn Headband Holder Hair Clips Organizer Metal Hoop Hairbow Hanger Alligater Clips Hair Accessories Storage Hair Barrettes Organizer (Hot Pink) | 96 | 4.9271 | 4.835872 |
| 6 | `B07DT5FHY4` | 100 Pcs Disposable Eyelash Mascara Brushes Wands Applicator Makeup Kits | 84 | 4.9286 | 4.825558 |
| 7 | `B00KL0HV56` | Shea Butter -100% Pure RAW Unrefined African Shea Butter - FREE E-Book! - 16 Oz. Ivory - From Ghana | 217 | 4.8618 | 4.822037 |
| 8 | `B01I5MFUZ4` | Suavecito Men's 5 PC Hair Kit - Original & Firme (Strong) Hold Medium Shine Pomade, Reworkable Hair Cream and Grooming Spray, Large Deluxe Comb | 102 | 4.9020 | 4.817879 |
| 9 | `B07P6TN5RF` | NEWTGAN 20 PCS Mouse Ears for Birthday Party Theme Park Costume Play Celebration for Boys and Girls … | 226 | 4.8496 | 4.811875 |
| 10 | `B093GRLKB9` | LAVONE Toy | 61 | 4.9508 | 4.811302 |

## Data quality and join checks

- Input review rows: 701,528; used: 701,528.
- Null ratings excluded and counted: 0.
- Reviewed products without metadata: 0; retained with null titles.
- Metadata products without training reviews: 25.
- Metadata rows with duplicate `parent_asin`: 0.
- Products with null title after the validated join: 0.
- Catalog `average_rating` and `rating_number` are not score inputs.

## Reproduction inputs

- Config: `configs\popularity.json` (SHA-256 `852587e9e8e879a6cab975c8ef79f011a82722bf821357b46574e0966fdf4085`).
- Training reviews: `C:\Users\Yash Kumar Roy\Desktop\NexaRecommend\data\processed\reviews.parquet` (SHA-256 `7c170a6a8d82258aa9f8aeb0885566f85f96cce765758ecedced36de570e2e10`).
- Metadata: `C:\Users\Yash Kumar Roy\Desktop\NexaRecommend\data\processed\metadata.parquet` (SHA-256 `b2778e4db958fba52e824d96406c00f6d3240ddf324f91b0b7b3fcd7edf31373`).
