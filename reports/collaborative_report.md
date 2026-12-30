# Collaborative filtering report

These are personalized item-based collaborative filtering model outputs, not evaluation results.
Sample user IDs are deliberately omitted.

## Interaction data

- Review rows: 701,528.
- Unique users: 631,986.
- Unique `parent_asin` products: 112,565.
- Unique `asin` values: 115,709 (kept distinct from `parent_asin`).
- Unique user-product pairs: 693,929.
- Duplicate user-product excess rows: 7,599; aggregation: `mean`.
- Null user IDs: 0; null product IDs: 0; null ratings: 0.
- Invalid non-null ratings: 0; null ratings excluded: 0.
- Rating distribution: `{"1.0": 102080, "2.0": 43034, "3.0": 56307, "4.0": 79381, "5.0": 420726}`.
- Interactions per user summary: `{"max": 165, "median": 1.0, "min": 1, "p90": 1.0, "p99": 3.0}`.
- Interactions per product summary: `{"max": 1962, "median": 2.0, "min": 1, "p90": 11.0, "p99": 73.0}`.
- Users without usable interactions: 0.
- Products without metadata: 0; these products remain valid candidates with null titles.

## Sparse matrix and memory

- User-item matrix shape: `[631986, 112565]`; nonzero entries: 693,929.
- Matrix sparsity: 99.99902455%.
- User-item CSR storage: 8,079,380 bytes.
- Dense float32 user-item estimate: 284,558,016,360 bytes.
- Dense float32 full item-item estimate: 50,683,516,900 bytes.
- Blockwise size: 64 item rows; two dense-upper-bound block products would be 115,266,560 bytes.
- Similarity computation strategy: `full sparse products after memory preflight`.
- Item-neighbour graph retains 14,869 directed relationships and uses 569,216 CSR bytes.
- Sparse preflight selects full sparse products when the conservative storage bound is below budget; otherwise it uses item-row blocks. No dense user-item or full item-item similarity matrix is built.

## Similarity and scoring

- Parameters: `{"max_neighbors": 50, "min_common_users": 2, "min_user_history": 1, "similarity_block_size": 64, "similarity_shrinkage": 10.0, "top_n": 10}`.
- Similarity: cosine(item rating vectors) * common_users / (common_users + similarity_shrinkage).
- Candidate score: similarity-weighted mean of this user's ratings for neighbouring products; already-rated products are excluded.
- Product catalog `average_rating`, `rating_number`, and review text are not inputs.

## Sample recommendation outputs

### Sample user 1 (history size 164)

| Rank | parent_asin | Title | Recommendation score |
|---:|---|---|---:|
| 1 | `B00DT4757A` | Fleece Ear Warmers Headband for Men & Women, Thermal Polar Ear Muffs Warmers Keep You Warm and Cozy for Daily Wear, Sports, Running, Skiing and More | 5.000000 |
| 2 | `B00FNTAR3I` | Sublime AGELESS LINE SMOOTHER with Hyacare Filler CL, 1 oz. Topical DERMAL FILLER to Reduce, Relax & Fill Wrinkles. Includes Matrixyl and Argireline. 100% Moneyback Guarantee. | 5.000000 |
| 3 | `B00GPDRFPO` | Virgin Moroccan Argan Oil. Pure, Certified Organic, Cold Pressed. Anti-Aging Benefits for Hair, Skin and Nails. Mix into Your Face Mask, Shampoo, Conditioner, or Hair Treatment Products. | 5.000000 |
| 4 | `B00J2D80W6` | 2.5% Retinol Cream with Hyaluronic Acid Serum - 97% Natural | 5.000000 |
| 5 | `B00JNI1DZQ` | Eyelash Curler by Bella and Bear - Your New Lash Curlers Include a Storage Bag and Extra Refill Pads - Curl and Shape Your Eyelashes Without Pinching or Pulling | 5.000000 |
| 6 | `B00K58HQRM` | Miracalis - Best Face Cream Moisturizer With Advanced Anti Aging Wrinkle Formula. Clinically Proven To Reduce Wrinkle Depth, Smooth Fine Lines & Soften Skin. Cruelty Free, Hypoallergenic | 5.000000 |
| 7 | `B00K5RZIKA` | Magnetic lashes-magnetic eyelashes, Reusable Natural Full Eye Deluxe Ultra Thin Magnetic eyelashes，one Eyelash Tweezers two Fake Lashes Storage Box -8pcs lashes | 5.000000 |
| 8 | `B00KECQ8BY` | Dr Song 10% Benzoyl Peroxide Acne Treatment (6oz) | 5.000000 |
| 9 | `B00L4HJX7O` | OZNaturals Facial Mask - This Moisturizing Face Mask Contains Rosehip Oil, Pro Vitamin B5 & Amino Acids - This Anti Aging Mask Deeply Hydrates Dry Skin For A Healthy Youthful Glow! | 5.000000 |
| 10 | `B00MGAJ5GM` | Flat Top Foundation Brush Kabuki Set + Free Cleansing Tool for Makeup Brushes & Face! 4 Piece Purple Professional Set For Liquid, Cream, and Powders. Includes: Flat Top Foundation Brush, Angled Blending, Angled Brow, and Spoolie ~ Altair Beauty | 5.000000 |

### Sample user 2 (history size 145)

| Rank | parent_asin | Title | Recommendation score |
|---:|---|---|---:|
| 1 | `B005HJHPCA` | CONTROL CORRECTIVE Clear Med 5% Acne Treatment Lotion. 2.5 Oz - Kills Acne Bacteria, Helps Clear & Control Breakouts, Benzoyl Peroxide, 3% Sulfur To Improve Efficacy And Dry Up Blemishes, Penetrates | 5.000000 |
| 2 | `B00B9V956O` | Pantene Pro-V Ultimate 10 BB Conditioner - 24 fl oz | 5.000000 |
| 3 | `B01M1OBRBQ` | Real Techniques Bold Metals: Diamond Sponge, Create Shadow or Highlighting, Multi Surfaced for Variety of Application, Synthetic Materials, Latex Free | 5.000000 |
| 4 | `B01MQDGB54` | Pantene Pro-v Ultimate 10 Bb Conditioner With Pump, 28.9 Fluid Ounce | 5.000000 |
| 5 | `B06ZYWVSZY` | Alteya Organics Sunscreen Rose Face Cream Spf 30, 50 ML | 5.000000 |
| 6 | `B0765N3MX8` | Simply Dana Foot Restoration Cream Menthol, Eucalyptus, Coconut Oil & Shea Butter 2 oz (60g) | 5.000000 |
| 7 | `B077YR3333` | Anti-Aging Hydrating Serum with Natural Mango Micro-beads, Vitamins E and C, Natural and Organic Plant Extracts, Paraben-Free, 30 ml, Made in France, Phytema | 5.000000 |
| 8 | `B07D5FBFQ4` | Zeitun Natural Anti Cellulite Body Scrub - Organic Coffee Body Scrub Exfoliator With Robusta & Dead Sea Salt - Cinnamon, Ginger And Moisturizing Oils, 7 oz | 5.000000 |
| 9 | `B07GDBN9LB` | Butecare Eyelash Growth Enhancer & Brow Serum for Long - Amazon Vine | 5.000000 |
| 10 | `B07KXM94BT` | Makeup Blender Sponge Set - 4 Pack Latex Free Q-Soft Makeup Beauty Foundation Blending Sponge Flawless Smooth Brush for Liquid Foundation BB Creams Powders Concealer (4 Pack) | 5.000000 |

### Sample user 3 (history size 115)

| Rank | parent_asin | Title | Recommendation score |
|---:|---|---|---:|
| 1 | `B005AL5H9S` | Besame Cosmetics | Forever Red Lipstick - 1925 | Classic Color Lipstick | Vintage Makeup | Long Lasting Lipstick | Semi Matte Lipstick for Women | Moisturizing Lipstick for Sensitive Skin | 5.000000 |
| 2 | `B00FQD0LNW` | AGPtEK Handmade Natural Fashion Long False Eyelashes For Makeup (10 Pairs) | 5.000000 |
| 3 | `B015A5DGG4` | 12ML Refillable Perfume Atomizer Bottle for Travel Spray Scent Pump Case Pack of 5 | 5.000000 |
| 4 | `B01KJPFO9W` | Lagunamoon Gel Nail Polish, Soak Off UV LED Nail Manicure Color Gel Polish Varnish Set 6PCS 8ML - Love Spectrum | 5.000000 |
| 5 | `B01M24DUXH` | Spanature Olive Hand & Body Lotion Travel Size Selection, 4 Pack, Revitalizing Moisturizer for Rough and Dry Skin, Nourishing and Gentle for All Skin Types, Made In Korea - 75 ml/2.53oz | 5.000000 |
| 6 | `B01N5SHGS0` | Somaluxe Collagen Moisturizer with 3 Types of Collagen Peptides and Hyaluronic Acid, 2 oz | 5.000000 |
| 7 | `B06ZYWVSZY` | Alteya Organics Sunscreen Rose Face Cream Spf 30, 50 ML | 5.000000 |
| 8 | `B0713VF172` | Magnesium Serum For Kids - All Natural Rub for Kids and Babies, Toxic Free + Free Magnesium Chart PDF | 5.000000 |
| 9 | `B07DKRK8ZW` | CESTLV Bamboo Charcoal Toothbrush + Toothpaste Kit (10 Pack Bulk), Hotel Amenities for Guest & Travel, BPA Free, Individually Boxed Dental Kits, Recyclable | 5.000000 |
| 10 | `B07DPMKDVH` | PARWIN PRO Pro Hair Straightener Flat Iron 1 Inch - Ceramic Flat Iron for All Hair Styles with PTC Heating Auto Off Salon Hair Ion Straightener for Short Hair Black | 5.000000 |

## Reproducibility

- Reviews SHA-256: `7c170a6a8d82258aa9f8aeb0885566f85f96cce765758ecedced36de570e2e10`.
- Metadata SHA-256: `b2778e4db958fba52e824d96406c00f6d3240ddf324f91b0b7b3fcd7edf31373`.
- Config SHA-256: `32c131cd99bbdc83d3aab4f3cd77035933d5465247b8cffad7efab341c7e538a`.
