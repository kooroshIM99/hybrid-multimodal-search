# Stage 0 Data Preparation Summary

Generated on: 2026-07-25

## Inputs

- Frozen catalog: `data/catalog_subset.parquet`
- Query file: `data/queries.jsonl`
- Image archive: `data/AIR_Phase3_stage1_images.zip`
- Extracted small images: `data/raw/images/small`

The large original-image archive, 360-degree image archive, and 3D model archive were not used.

## Filtering Summary

- Raw products scanned: 147,702
- Products with English title: 122,734
- Products with main image id: 122,274
- Products in home/furniture/household categories: 12,249
- Products after item-id deduplication: 12,208
- Products after image metadata join: 12,208
- Placeholder images found: 14
- Products dropped due to placeholder images: 371
- Products after placeholder filtering: 11,837
- Product types before sampling: 177
- Products dropped due to missing extracted image: 0
- Per-type sample cap: 80
- Final max products: 2,000
- Random seed: 42

## Final Catalog Quality

- Final products: 2,000
- Unique product types: 177
- Missing title rate: 0.0
- Missing local image rate: 0.0
- Average `product_text` length: 690.47 characters
- Median `product_text` length: 690.5 characters
- All `product_id` values are unique.
- All rows have non-empty `title`, `product_text`, and `image_path`.
- All local image paths exist under `data/raw/images/small`.

## Top Product Types

- `BED`: 30
- `DESK`: 30
- `CABINET`: 30
- `CHAIR`: 30
- `DRINKING_CUP`: 29
- `STORAGE_HOOK`: 29
- `BENCH`: 29
- `FOOD_SERVICE_SUPPLY`: 29
- `HOME_LIGHTING_AND_LAMPS`: 29
- `SWATCH`: 29
- `DRESSER`: 29
- `BED_FRAME`: 29
- `JANITORIAL_SUPPLY`: 29
- `VASE`: 29
- `BASKET`: 29

## Example Products

| product_id | product_type | title |
|---|---|---|
| `B07B51H7B1\|amazon.com` | `BED` | Amazon Brand - Rivet Fisher Rustic Wood Queen Bed Frame Platform with Headboard, 63"W, Reclaimed-Look Rustic Wood |
| `B07H8SSY4F\|amazon.co.uk` | `CABINET` | Amazon Brand - Movian Moselle 3-Drawer 2-Door Sideboard Storage Cabinet, 165 x 78 x 50cm, Light Brown Oak-Effect/White |
| `B07HYYJKMD\|amazon.com` | `CHAIR` | Amazon Brand - Stone & Beam Clayton Reclining Contemporary Fabric Living-Room Chair, 30"W, Latte |
| `B07QF9X1LH\|amazon.com` | `DESK` | Amazon Brand - Ravenna Home Sullivan Modern Bookcase, 41.4"W, White |
| `B07J4TXJC5\|amazon.in` | `DRINKING_CUP` | Amazon Brand - Solimo Alina Juice Glass Set, 245ml, Set of 6, Transparent |
| `B07G4Q2PHS\|amazon.com.au` | `FLAT_SHEET` | AmazonBasics Sateen Fitted Sheet, 200 x 200 cm, Anthracite |
| `B07WG2MHC7\|amazon.in` | `FURNITURE` | Amazon Brand - Solimo Buda Fabric 1 seater Sofa (Blue) |
| `B07K772HXR\|amazon.co.uk` | `FURNITURE_COVER` | UMI by Amazon Velvet Removable Chair Slipcover Washable Spandex Chair Covers Stretch Chair Covers Chair Seat Protector for Dinning Room Navy Blue Set of 4 |
| `B07QBQD6RC\|amazon.co.uk` | `HEADBOARD` | Stone & Beam Merrill King Headboard with Decorative Nailhead Trim, 92" W, Charcoal |
| `B003QP2ZD6\|amazon.ca` | `HOME` | Pinzon Hotel Banded 100-Percent Egyptian Cotton Sateen 20-By-36-Inch King Sham, Apple Green |

## Stage 0 Acceptance Test Result

`python src/tests.py --stage 0 --catalog data/catalog_subset.parquet`

Result: 8 passed, 0 failed, 0 skipped.
