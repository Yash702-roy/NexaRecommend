# Hybrid recommendation report

These are model outputs, not evaluation results.

- Weights: `{"collaborative": 0.3, "content_based": 0.25, "popularity": 0.15, "svd": 0.3}`.
- Normalization: `candidate_minmax`; constant lists map to 0.5.
- Candidate limits: `{"collaborative": 100, "content_based": 50, "popularity": 100, "svd": 100}`.
- Review rows: 701,528; users: 631,986; `parent_asin` products: 112,565.
- Per-product hybrid score is the weighted sum of available component scores; missing component scores are omitted, not imputed. A one-model candidate therefore keeps only that model's configured weight.
- Candidate-list min-max scores are request-relative, not calibrated probabilities; candidate limits can change them.
- Data/availability warnings: `["589163 users have only one distinct observed product; personalized predictions for them have limited history.", "Candidate-list min-max normalization is request-relative and not probability calibration."]`.

## Sample recommendations

### single_interaction (history size 1)

Candidate counts: `{"collaborative": 3, "content_based": 50, "popularity": 100, "svd": 100}`; merged unique: 244; fallback used: False.

| Rank | parent_asin | Title | Hybrid | Popularity | Content | Collaborative | SVD | Contributing models |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | `B012Q9NGE4` | Moroccan Argan Oil Shampoo, 8 Fl Oz - Smooths and Repairs - Sulfate Free - Natural - Imported from Morocco by Pure Body Naturals | 0.450000 | — | — | 0.500000 | 1.000000 | collaborative, svd |
| 2 | `B002T5NMGS` | Black Peel off Mask,Charcoal Blackhead Remover Mask 80 gram | 0.277893 | 0.525989 | 0.795980 | — | — | popularity, content_based |
| 3 | `B011MGAZ3C` | Black MasK Peel Off Mask Blackhead Remover Mask Charcoal Mask, Bamboo Activated Charcoal Face Mask, Deep Pore Cleansing Mask For Face Nose and Acne Treatment With Free Mask Brush 100g | 0.250000 | — | 1.000000 | — | — | content_based |
| 4 | `B06XTCRYVG` | Blackhead Remover Mask, Peel Off Blackhead Mask, Blackhead Remover - Deep Cleansing Black Mask, Bamboo Activated Charcoal Peel-Off Mask | 0.249886 | — | 0.999543 | — | — | content_based |
| 5 | `B09FFQT1KK` | Sun Labs Self Tanning Mitt Applicator - 1 Sunless Tanning Mitt for Sun Tanning Lotion | 0.240995 | 0.509792 | — | — | 0.548420 | popularity, svd |
| 6 | `B076BNCBWV` | Black Mask, Blackhead Remover Mask, Purifying Peel Off Mask, Charcoal Face Mask for Face Nose Acne Treatment By BigHouse | 0.191467 | — | 0.765868 | — | — | content_based |
| 7 | `B07F3J3DBJ` | (NEW) Blackhead Remover Mask - Blackhead Peel Off Mask - Activated Charcoal Blackhead Remover –Face Mask, Blackhead Mask - Black Mask Deep Cleaning Facial Mask for Face Nose | 0.182886 | — | 0.731546 | — | — | content_based |
| 8 | `B01G5YXKOM` | Black Mask Peel Off Mask Purifying Blackhead Remover Mask Deep Pore Cleansing Activated Charcoal Mask for Face Nose, Acne Treatment Oil Control | 0.182877 | — | 0.731507 | — | — | content_based |
| 9 | `B01L79J68Y` | Black Mask Peel Off Mask Purifying Blackhead Remover Mask Deep Pore Cleansing Activated Charcoal Mask for Face Nose, Acne Treatment Oil Control | 0.182877 | — | 0.731507 | — | — | content_based |
| 10 | `B071WBXXSR` | Charcoal Mask, Black Mask, Blackhead Remover Mask, Purifying Peel Off Mask, Natural Activated Charcoal Remover Blackhead/Acne Treatment/Oil-Control Deep Cleansing Face Mask Blackhead Mask | 0.178457 | — | 0.713828 | — | — | content_based |

### two_to_four_interactions (history size 2)

Candidate counts: `{"collaborative": 1, "content_based": 100, "popularity": 100, "svd": 100}`; merged unique: 293; fallback used: False.

| Rank | parent_asin | Title | Hybrid | Popularity | Content | Collaborative | SVD | Contributing models |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | `B000FEF1V4` | Philips Norelco T980 Turbo Vacuum Trimmer | 0.450000 | — | — | 0.500000 | 1.000000 | collaborative, svd |
| 2 | `B0001HYKBM` | Philips Norelco 7735X Cool Skin Lotion Dispensing Shaver | 0.250000 | — | 1.000000 | — | — | content_based |
| 3 | `B000B16AVQ` | Philips Norelco 7745X Cool Skin Lotion Dispensing Cordless Rechargeable Shaver | 0.194522 | — | 0.778089 | — | — | content_based |
| 4 | `B00H3WGN9K` | Organic Luxury Handmade 4 Bar Soap Gift Set by KEOMI NATURALS - Gift Boxed & Ready to Give - 100% Pure Essential Oils - PAMPER THEM w/LUXURY WHILE LIFTING THEIR SPIRITS | 0.150000 | 1.000000 | — | — | — | popularity |
| 5 | `B01N47XMWS` | 1.5" Heart Shape Kraft Paper Thank You Adhesive Label, 500 Stickers per Roll, Love Shape, 1-1/2 Inch | 0.146007 | 0.973382 | — | — | — | popularity |
| 6 | `B07C97XHJH` | Unicorn Hair Ties and Bracelet Party Favors - 8 Pack (16 pieces) – Girls Birthday Party - Premium Quality and Unique Design | 0.130574 | 0.870497 | — | — | — | popularity |
| 7 | `B0C9CWKY9G` | Picoway 20 Pack Mouse Ears Solid Black and Red Bow Headband | 0.127524 | 0.850163 | — | — | — | popularity |
| 8 | `B07M6MXTH2` | Beinou Hair Bow Holder Unicorn Headband Holder Hair Clips Organizer Metal Hoop Hairbow Hanger Alligater Clips Hair Accessories Storage Hair Barrettes Organizer (Hot Pink) | 0.125605 | 0.837369 | — | — | — | popularity |
| 9 | `B0007VW9HO` | Philips Norelco 7775X Cool Skin Lotion Dispensing Shaver | 0.119785 | — | 0.479139 | — | — | content_based |
| 10 | `B07DT5FHY4` | 100 Pcs Disposable Eyelash Mascara Brushes Wands Applicator Makeup Kits | 0.116334 | 0.775561 | — | — | — | popularity |

### five_or_more_interactions (history size 16)

Candidate counts: `{"collaborative": 100, "content_based": 756, "popularity": 100, "svd": 100}`; merged unique: 1046; fallback used: False.

| Rank | parent_asin | Title | Hybrid | Popularity | Content | Collaborative | SVD | Contributing models |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | `B08LCB741R` | Microfiber Hair Towel Two Layers Turban Wrap YANJIE Super Absorbent Shower Head Towel Hair Caps with 2 Buttons,Quick Dryer Hat,Bathing Wrapped Cap for Women Girls Mom Daughter(Blue&Purple) | 0.343228 | — | 0.172911 | 1.000000 | — | content_based, collaborative |
| 2 | `B08LZLBXYT` | Hair Drying Towels, METLUCK 3 Pack Hair Wrap Towels Super Absorbent Microfiber Hair Towel with Button Design to Dry Hair Quickly (Gray/Brown/Stripe) | 0.337349 | — | 0.149394 | 1.000000 | — | content_based, collaborative |
| 3 | `B07FPS2VFK` | C'est Moi Vanilla Vibes Sugar Balm Body Scrub | Invigorating & Hydrating Exfoliant, Clinically Tested Non-Toxic Ingredients feat. Organic Shea Butter, Coconut Oil & Avocado Oil, EWG Verified, 6 oz | 0.300000 | — | — | 1.000000 | — | collaborative |
| 4 | `B07HMTLNWH` | Maynice Soft Nature 3D Mink Stripe Lashes WIth Package 1 pair Y50 | 0.300000 | — | — | 1.000000 | — | collaborative |
| 5 | `B07NKXCGHK` | LAPCOS 24K Gold Foil Hydrogel Eye Mask (1 Pack) Under Eye Patches for Dark Circles, Puffiness, Fine Lines & Wrinkles - Anti-Aging Korean Eye Patches to Firm & Smooth Under Eye Skin | 0.300000 | — | — | 1.000000 | — | collaborative |
| 6 | `B07SLFWZKN` | Keratin Secrets Do It Yourself Home Keratin System | 0.300000 | — | — | 1.000000 | — | collaborative |
| 7 | `B07XVNJFNF` | 100pcs Premium Quality Hair Clips, 20 Glossy Colors Snap Hair Clips, 2 Inch Hair Barrettes with Perfect Grip, Durable Colorful Hair Clips with Smooth Edges for Kids, Girls, Women | 0.300000 | — | — | 1.000000 | — | collaborative |
| 8 | `B082MDFNZM` | Baasha 4 Pcs Paddle Brush Set, Detangling Brush and Hair Comb Set, Thick Hair Brush Set for Men & Women, No More Tangle Hairbrush Comb Set, Hair Care Gift Set Hair Brush Comb Set | 0.300000 | — | — | 1.000000 | — | collaborative |
| 9 | `B0839FY8JG` | AIKIMUSE 10 Piece Nude Matte Pigmented Lipstick Set,Gifts for Women,Velvet Lip Kit Gift Set With Moisturizer Smooth,Waterproof Long Lasting Beauty Cosmetics Makeup Liquid Lipstick Set,8.8 oz | 0.300000 | — | — | 1.000000 | — | collaborative |
| 10 | `B084WT433X` | Think Nature Orange Blossom Shampoo, No Sulfate Paraben, All hair types16.9fl.oz(500ml) | 0.300000 | — | — | 1.000000 | — | collaborative |

## Availability and limitations

- Component fit status: `{"collaborative": "ready", "content_based": "ready", "popularity": "ready", "svd": "ready"}`.
- Component fit errors: `{}`.
- Fallback: If no candidate is returned by any personalized model, return normalized popularity candidates labeled popularity_fallback; fallback scores are not represented as personalized model scores.
- The initial weights are engineering defaults, not optimized through evaluation.
- Candidate-list normalization can make relative scores sensitive to candidate limits and does not establish that recommendations outperform component models.
