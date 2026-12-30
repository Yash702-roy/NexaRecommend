# All_Beauty dataset inspection

Generated deterministically from the configured source Parquet files.

## Sources

- **reviews:** `C:\Users\Yash Kumar Roy\Desktop\NexaRecommend\data\raw\raw_review_All_Beauty\full-00000-of-00001.parquet` (139089758 bytes; SHA-256 `b40ae565f1073e0b4960e2f424fe0c82f3d270b7c4d00bc9272ddd6a8b7411d7`)
- **metadata:** `C:\Users\Yash Kumar Roy\Desktop\NexaRecommend\data\raw\raw_meta_All_Beauty\full-00000-of-00001.parquet` (59671570 bytes; SHA-256 `47bcde071b266bebe22d115b826608e91cceb85cf3c2766aed148fa7bbd2482f`)

## Dataset dimensions and key checks

- Reviews: 701,528 rows.
- Metadata: 112,590 rows.
- Distinct review `asin`: 115,709.
- Distinct review `parent_asin`: 112,565.
- Review parent IDs without metadata: 0.
- Metadata parent IDs without reviews: 25.
- Rows before/after left join: 701,528/701,528.

## Per-column quality counts

Counts keep null, blank string, empty list, and literal `None` separate.

| Dataset | Column | Null | Blank string | Empty list | Literal `None` |
|---|---|---:|---:|---:|---:|
| reviews | `rating` | 0 | 0 | 0 | 0 |
| reviews | `title` | 0 | 0 | 0 | 51 |
| reviews | `text` | 0 | 720 | 0 | 30 |
| reviews | `images` | 0 | 0 | 641,844 | 0 |
| reviews | `asin` | 0 | 0 | 0 | 0 |
| reviews | `parent_asin` | 0 | 0 | 0 | 0 |
| reviews | `user_id` | 0 | 0 | 0 | 0 |
| reviews | `timestamp` | 0 | 0 | 0 | 0 |
| reviews | `helpful_vote` | 0 | 0 | 0 | 0 |
| reviews | `verified_purchase` | 0 | 0 | 0 | 0 |
| metadata | `main_category` | 0 | 0 | 0 | 0 |
| metadata | `title` | 0 | 12 | 0 | 0 |
| metadata | `average_rating` | 0 | 0 | 0 | 0 |
| metadata | `rating_number` | 0 | 0 | 0 | 0 |
| metadata | `features` | 0 | 0 | 95,213 | 0 |
| metadata | `description` | 0 | 0 | 93,428 | 0 |
| metadata | `price` | 0 | 0 | 0 | 94,886 |
| metadata | `images` | 0 | 0 | 0 | 0 |
| metadata | `videos` | 0 | 0 | 0 | 0 |
| metadata | `store` | 11,331 | 0 | 0 | 3 |
| metadata | `categories` | 0 | 0 | 112,590 | 0 |
| metadata | `details` | 0 | 0 | 0 | 0 |
| metadata | `parent_asin` | 0 | 0 | 0 | 0 |
| metadata | `bought_together` | 112,590 | 0 | 0 | 0 |
| metadata | `subtitle` | 112,590 | 0 | 0 | 0 |
| metadata | `author` | 112,590 | 0 | 0 | 0 |

## Rating and timestamp summary

- Rating counts: `{"1.0": 102080, "2.0": 43034, "3.0": 56307, "4.0": 79381, "5.0": 420726}`.
- Timestamp range (milliseconds since Unix epoch): 973052658000 to 1694219976666.

## Notes

- `asin` and `parent_asin` are distinct fields and remain distinct through preprocessing.
- Empty `categories` lists remain empty. No category replacement value is inferred.
- The report validates a many-to-one left join and records whether all review rows survive.
