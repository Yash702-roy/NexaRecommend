# All_Beauty preprocessing report

## Row preservation and join validation

- Review rows: 701,528 before, 701,528 after.
- Metadata rows: 112,590 before, 112,590 after.
- Left join matched review rows: 701,528; unmatched: 0.
- Metadata products without reviews retained: 25.

## Transformations and consequences

- Metadata literal `None` prices converted to null: 94,886.
- Added `review_datetime` in UTC from source millisecond timestamps; original `timestamp` remains.
- Empty categories remain empty; no replacement category is invented.
- Blank strings, other nulls, and empty lists are preserved as provided.
- `asin` and `parent_asin` remain separate columns.
- Review rows dropped: 0. Metadata rows dropped: 0.

## Reproduction

Configuration: `configs\preprocessing.json` (SHA-256 `b4a705725cad8de78f830e6260b905781427465535425613834e88370545895d`).
