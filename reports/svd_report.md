# SVD matrix factorization report

These are model outputs, not evaluation results.
TruncatedSVD is uncentered sparse matrix factorization, not conventional centered-mean SVD and not Surprise SVD.

## Data and quality

- Input review rows: 701,528.
- Valid rows before duplicate aggregation: 701,528.
- Aggregated interactions: 693,929.
- Unique users: 631,986; unique `parent_asin` products: 112,565.
- Unique `asin` values: 115,709; it remains distinct from `parent_asin`.
- Unique user-product pairs: 693,929; duplicate excess rows: 7,599; policy: `mean`.
- Null user IDs: 0; null product IDs: 0; null ratings: 0; invalid ratings: 0.
- Rating distribution: `{"1.0": 102080, "2.0": 43034, "3.0": 56307, "4.0": 79381, "5.0": 420726}`.
- Users without usable interactions: 0; products without metadata: 0.
- User history summary: `{"max": 164, "median": 1.0, "min": 1, "p90": 1.0, "p99": 3.0}`.
- Product history summary: `{"max": 1952, "median": 2.0, "min": 1, "p90": 11.0, "p99": 72.0}`.

## Sparse matrix and factorization

- User-item matrix: `[631986, 112565]`; nonzeros: 693,929; sparsity: 99.99902455%.
- CSR storage: 8,079,380 bytes; equivalent dense float32 allocation avoided: 284,558,016,360 bytes.
- Requested/actual components: 32/32.
- Explained variance ratio sum: 0.04706785.
- Global output offset calibration: True; offset: 3.77909994. This calibrates the mean reconstructed observed training rating and does not center the input matrix.
- Training duration: 14.424 seconds.
- Dense factor storage: 95,302,528 bytes (user factors [631986, 32], product factors [32, 112565]).

## Prediction coverage

- Users with prediction support: 631,986.
- Products with prediction support: 112,565.
- Eligible Cartesian user-product combinations by configured support thresholds: 71,139,504,090.
- Prediction clipping to [1, 5]: True.

## Example recommendations

Sample user IDs are omitted. Examples are model outputs, not evaluation results.

### Single Interaction (history size 1)

| Rank | parent_asin | Title | Predicted rating |
|---:|---|---|---:|
| 1 | `B012Q9NGE4` | Moroccan Argan Oil Shampoo, 8 Fl Oz - Smooths and Repairs - Sulfate Free - Natural - Imported from Morocco by Pure Body Naturals | 3.843291 |
| 2 | `B09FFQT1KK` | Sun Labs Self Tanning Mitt Applicator - 1 Sunless Tanning Mitt for Sun Tanning Lotion | 3.814372 |
| 3 | `B07G19ZXWB` | EmaxDesign Makeup Brushes 17 Pieces Premium Synthetic Foundation Brush Powder Blending Blush Concealer Eye Face Liquid Powder Cream Cosmetics Brushes Kit (Rose Gold) | 3.808781 |
| 4 | `B01BJCLNIA` | Organic Castor Oil - Boost Hair Growth for Hair, Eyelashes & Eyebrows. USDA Certified Organic, 100% Pure, Cold Pressed, Hexane Free. Eyelash Growth Serum & Brow Treatment with Applicator Kit | 3.807609 |
| 5 | `B000FEF1V4` | Philips Norelco T980 Turbo Vacuum Trimmer | 3.804494 |
| 6 | `B005IYYF5E` | Shower Cap - Blue Dot Pattern, Vinyl material, elastic band, extra large, large, won’t fall off your head, | 3.797619 |
| 7 | `B01DUYNJL4` | Listerine Pump for 1.5 or 1 Liter Bottles (1 Pump) | 3.795650 |
| 8 | `B074KD4PX2` | Electric Portable Bidet | 3.792449 |
| 9 | `B06Y44MMT6` | Segbeauty empty bottle 082 | 3.789346 |
| 10 | `B0881Y9BLS` | byAlegory Acrylic Medium Eyeshadow Palette Makeup Organizer W/ Removable Dividers Designed To Stand & Lay Flat | 8 Space Organization Container Storage - Fits Standard Size Palettes - Clear | 3.782845 |

### Two To Four Interactions (history size 2)

| Rank | parent_asin | Title | Predicted rating |
|---:|---|---|---:|
| 1 | `B000FEF1V4` | Philips Norelco T980 Turbo Vacuum Trimmer | 3.797955 |
| 2 | `B07MD79GK8` | xo, Fetti Dinosaur Temporary Tattoos for Kids - 40 styles | Birthday Party Supplies, Dinosaur Party Favors, T-rex Decorations | 3.780036 |
| 3 | `B09R9336BK` | (2 Packs) Rice Water Hair Growth Treatment Scalp Spray Infused with Biotin Caffeine for Thinning Hair and Hair Loss - with Castor Oil Rosemary Oil, Hair Growth and Enhancer 3.4 Fl. oz (2 Packs) | 3.779930 |
| 4 | `B011JG1K3E` | Eyelash Growth Serum for Long Eyelashes From Uptown Cosmeceuticals Contains Stem Cell & Myristoyl Pentapeptide-17, Dermatologist Lab Tested Lash & Eyebrow Growth Formula, 4 Months Supply, 3.5ml | 3.779766 |
| 5 | `B08RNQNFW1` | Blackhead Remover Vacuum Blackhead removal tool Blackhead Vacuum,USB Rechargeable Face Vacuum Acne Comedone Extractor Tool Pore vacuum Cleanser Suction Tool with LED Display-Suction Force for All Skin | 3.779737 |
| 6 | `B06VWPZN56` | DMSO Cream With Aloe Vera - Lavender Scented, Made With 99.9% Pure Pharmaceutical grade DMSO - 70% DMSO/30% Aloe Vera, Made in USA for Live Better Naturals 4 oz | 3.779722 |
| 7 | `B01GS7QKQQ` | Argan Oil Shampoo and Conditioner Set - Sulfate Free All Natural Hair Repair Treatment, Clarifying Volumizing & Moisturizing, Color Safe, Gentle for Curly & Color Treated Hair Gift Set (2x 8oz) | 3.779579 |
| 8 | `B0BV1FPZY6` | SAUCE BEAUTY Guacamole Whip Hair Mask - Deep Conditioning Hair Mask for All Hair Types w/Avocado, Honey & Argan Oil - 12 Fl Oz Hair Mask for Dry, Damaged & Frizzy Hair (Guacamole) | 3.779567 |
| 9 | `B079NV9PBG` | Yes To Face Wipes for Women and Men, Sensitive Facial Cleansing Wipes for use as a Make Up Remover, Cleaning, Soothing, Cucumbers Aloe Vera (Pack of 2) | 3.779549 |
| 10 | `B08CKCV9HD` | Poly Nail Gel Kit Nail Extension Gel Builder, Poly Nail Gel Enhancement System For Nail Art, 6 Crystal Basic Colors Poly Gel 15mL/Each | 3.779471 |

### Five Or More Interactions (history size 16)

| Rank | parent_asin | Title | Predicted rating |
|---:|---|---|---:|
| 1 | `B08F4Q8ZBR` | YMHPRIDE 4 Pieces Stretch Jersey Turban Head Wrap Knit Headwraps Urban Hair Scarf Solid Color Extra Long Hair Scarf Urban African Head Wrap Head Band Ultra Breathable Soft Turban Tie for Women | 3.783023 |
| 2 | `B07G19ZXWB` | EmaxDesign Makeup Brushes 17 Pieces Premium Synthetic Foundation Brush Powder Blending Blush Concealer Eye Face Liquid Powder Cream Cosmetics Brushes Kit (Rose Gold) | 3.781872 |
| 3 | `B06Y44MMT6` | Segbeauty empty bottle 082 | 3.781756 |
| 4 | `B08RNQNFW1` | Blackhead Remover Vacuum Blackhead removal tool Blackhead Vacuum,USB Rechargeable Face Vacuum Acne Comedone Extractor Tool Pore vacuum Cleanser Suction Tool with LED Display-Suction Force for All Skin | 3.781685 |
| 5 | `B074KD4PX2` | Electric Portable Bidet | 3.781291 |
| 6 | `B000GBMYC0` | Braun 8000 360 Complete Foil/Cutter Block for Models 8995, 8985, 8975 | 3.781021 |
| 7 | `B000FEF1V4` | Philips Norelco T980 Turbo Vacuum Trimmer | 3.780268 |
| 8 | `B01DUYNJL4` | Listerine Pump for 1.5 or 1 Liter Bottles (1 Pump) | 3.780177 |
| 9 | `B01I2MU2JQ` | Sky Organics Fractionated Coconut Oil for Body & Face, 100% Pure to Condition, Soften & Smooth, 16 fl. Oz | 3.780132 |
| 10 | `B07TLMZL3T` | Segbeauty empty bottle 290 | 3.780069 |

## Limitations

- Unknown users and products have no latent factors and are not assigned fallback predictions.
- Users with one interaction are supported by the configured default but their latent factors are weakly informed.
- Products without observed interactions cannot receive latent factors.
- These samples are model outputs, not evaluation results.

## Reproducibility

- Reviews SHA-256: `7c170a6a8d82258aa9f8aeb0885566f85f96cce765758ecedced36de570e2e10`.
- Metadata SHA-256: `b2778e4db958fba52e824d96406c00f6d3240ddf324f91b0b7b3fcd7edf31373`.
- Config SHA-256: `f951fdc0a95b703f0c652516f7a79b251dd4b4b8517d804358c4aba5658034c6`.
