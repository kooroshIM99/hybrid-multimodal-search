# Stage 3 - Reranking Summary

- Run name: `hybrid_cross_encoder_fusion`
- Reranker model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Reranker type: `text_cross_encoder_with_visual_preserving_fusion`
- Reranker input format: text query paired with compact product metadata text; image and image+text queries retain visual evidence through dense multimodal retrieval-score fusion.
- Reranking depth: 100
- Score normalization method: per-query z-score for cross-encoder, dense, and sparse scores.
- Fusion weights: {'text': {'ce': 0.65, 'dense': 0.2, 'sparse': 0.15}, 'image': {'ce': 0.2, 'dense': 0.8, 'sparse': 0.0}, 'image_text': {'ce': 0.3, 'dense': 0.55, 'sparse': 0.15}}
- Runtime environment: Tesla T4
- Query counts: {'text': 10, 'image': 5, 'image_text': 5}
- Top-1 changed after reranking for 8 queries.
- Runtime seconds: 35.93

## Notes

- The reranker is applied only to the Stage 2 candidate pool, not to the full catalog.
- For image-only queries, sparse evidence is absent and visual evidence is preserved through the dense multimodal score.
- For image+text queries, the text cross-encoder handles the textual constraint while dense multimodal evidence preserves reference-image similarity.

## Before/After Examples

### q001 (text)

- Query text: gray fabric sofa for a small living room, not leather
- Query image: None
- Top results before reranking:
  - rank=1 product_id=B086B5MRFB|amazon.in type=SOFA prefusion=1.0328 title=Solimo - 3 Seater Sofa Cum Bed with Storage
  - rank=2 product_id=B07B4MRLT8|amazon.com type=FURNITURE_COVER prefusion=0.8768 title=Amazon Brand – Stone & Beam Bartow Living Room Sectional Sofa Couch with Slipcover, 95.5"W, Grey
  - rank=3 product_id=B07QJXW4JR|amazon.com type=SOFA prefusion=0.8251 title=Amazon Brand – Stone & Beam Elizabeth Contemporary Loveseat Sofa, 65"W, Light Grey
  - rank=4 product_id=B073G8Q656|amazon.com type=FURNITURE_COVER prefusion=0.8115 title=Amazon Brand – Stone & Beam Carrigan Modern Sofa Couch with Slipcover, 88.5"W, Grey Taupe
  - rank=5 product_id=B07K2JGTDN|amazon.com type=SOFA prefusion=0.8036 title=Rivet Marble (Light Grey) Swatch, Rivet
- Top results after reranking:
  - rank=1 product_id=B07B4MRLT8|amazon.com type=FURNITURE_COVER ce=3.6460 final=1.3973 title=Amazon Brand – Stone & Beam Bartow Living Room Sectional Sofa Couch with Slipcover, 95.5"W, Grey
  - rank=2 product_id=B086B5MRFB|amazon.in type=SOFA ce=3.0613 final=1.3785 title=Solimo - 3 Seater Sofa Cum Bed with Storage
  - rank=3 product_id=B07QJXW4JR|amazon.com type=SOFA ce=2.8455 final=1.2691 title=Amazon Brand – Stone & Beam Elizabeth Contemporary Loveseat Sofa, 65"W, Light Grey
  - rank=4 product_id=B07B4D88DY|amazon.com type=SOFA ce=2.9048 final=1.1776 title=Amazon Brand – Rivet Edgewest Low Back Modern Right Chaise Sofa Sectional, 115"W, Charcoal Grey
  - rank=5 product_id=B07HPNBTHF|amazon.co.uk type=SOFA ce=1.7113 final=1.0629 title=Amazon Brand - Alkove Porto Hand-Crafted Leather Sofa, 3 Seater, 97 x 210 x 90cm, Mineral

### q003 (text)

- Query text: black office chair with armrests, not a dining chair
- Query image: None
- Top results before reranking:
  - rank=1 product_id=B07SSHYD2Z|amazon.co.uk type=HOME_FURNITURE_AND_DECOR prefusion=1.0328 title=AmazonBasics Swivel Office Chair with Medium Back and Armrest, Mesh Back, Black
  - rank=2 product_id=B081HWKWN6|amazon.co.uk type=ACCESSORY_OR_PART_OR_SUPPLY prefusion=0.8881 title=UMI. by Amazon - Ergonomic office chair, Swivelling Mesh Computer Chair with Adjustable Lumbar Support and PU Armrests, 
  - rank=3 product_id=B081HX9SRM|amazon.co.uk type=ACCESSORY_OR_PART_OR_SUPPLY prefusion=0.8477 title=UMI. by Amazon - Ergonomic office chair, Breathable High-Back Mesh Desk Chair with Adjustable Lumbar Support, 3D Armrest
  - rank=4 product_id=B07QLGRVPN|amazon.in type=CHAIR prefusion=0.7787 title=AmazonBasics Mid-Back Black Mesh Chair (Renewed)
  - rank=5 product_id=B075Z6S94K|amazon.com type=CHAIR prefusion=0.5113 title=Amazon Brand – Rivet Mid-Century Swope Curved Arm Swivel Office Chair, 26"W, Aqua
- Top results after reranking:
  - rank=1 product_id=B07SSHYD2Z|amazon.co.uk type=HOME_FURNITURE_AND_DECOR ce=4.2080 final=2.6310 title=AmazonBasics Swivel Office Chair with Medium Back and Armrest, Mesh Back, Black
  - rank=2 product_id=B081HX9SRM|amazon.co.uk type=ACCESSORY_OR_PART_OR_SUPPLY ce=2.7404 final=2.2319 title=UMI. by Amazon - Ergonomic office chair, Breathable High-Back Mesh Desk Chair with Adjustable Lumbar Support, 3D Armrest
  - rank=3 product_id=B081HWKWN6|amazon.co.uk type=ACCESSORY_OR_PART_OR_SUPPLY ce=2.4398 final=2.1886 title=UMI. by Amazon - Ergonomic office chair, Swivelling Mesh Computer Chair with Adjustable Lumbar Support and PU Armrests, 
  - rank=4 product_id=B07QLGRVPN|amazon.in type=CHAIR ce=2.1499 final=2.0742 title=AmazonBasics Mid-Back Black Mesh Chair (Renewed)
  - rank=5 product_id=B07R41343J|amazon.co.uk type=FURNITURE_COVER ce=1.6043 final=1.7750 title=UMI by Amazon 2 PCS Stretch Dining Chair Covers Melange Velvet Removable Chair Protector Elastic Slipcovers Black

### q005 (text)

- Query text: floor lamp for living room, not a table lamp
- Query image: None
- Top results before reranking:
  - rank=1 product_id=B07DBCMTPB|amazon.com type=LAMP prefusion=1.0328 title=Amazon Brand – Ravenna Home Clear Ribbed Glass Cylinder Living Room Floor Lamp with LED Bulb - 64.25 Inches, Brushed Nic
  - rank=2 product_id=B0742DNY41|amazon.sg type=LAMP prefusion=0.8506 title=Rivet Marble and Brass Floor Lamp, Avery, 63"H, With Bulb
  - rank=3 product_id=B0825CXG8H|amazon.com type=LAMP prefusion=0.8317 title=Amazon Brand – Rivet Mid-Century Modern Metal Starburst Table Lamp, LED Bulb Included, 24.5"H, Antique Gold
  - rank=4 product_id=B07B4ZK8BR|amazon.com type=LAMP prefusion=0.8128 title=Amazon Brand – Rivet Mid-Century Modern Floor Lamp with Wireless USB Port Charging Wood Table, 59"H, Light Bulb Included
  - rank=5 product_id=B075X2YJHZ|amazon.com type=LAMP prefusion=0.7957 title=Amazon Brand – Stone & Beam Vintage Industrial Spotlight Tripod Floor Lamp With LED Light Bulb - 25.5 x 25.5 x 60 Inches
- Top results after reranking:
  - rank=1 product_id=B07DBCMTPB|amazon.com type=LAMP ce=3.2080 final=2.0028 title=Amazon Brand – Ravenna Home Clear Ribbed Glass Cylinder Living Room Floor Lamp with LED Bulb - 64.25 Inches, Brushed Nic
  - rank=2 product_id=B0742DNY41|amazon.sg type=LAMP ce=2.9618 final=1.8639 title=Rivet Marble and Brass Floor Lamp, Avery, 63"H, With Bulb
  - rank=3 product_id=B0825CXG8H|amazon.com type=LAMP ce=2.9172 final=1.8555 title=Amazon Brand – Rivet Mid-Century Modern Metal Starburst Table Lamp, LED Bulb Included, 24.5"H, Antique Gold
  - rank=4 product_id=B07B51946F|amazon.com type=LAMP ce=1.8792 final=1.6375 title=Amazon Brand – Rivet Mid Century Modern Industrial Fan Table Desk Lamp With 3 Edison Light Bulbs - 16.5 x 8 x 17.25 Inch
  - rank=5 product_id=B07B4ZK8BR|amazon.com type=LAMP ce=1.1709 final=1.5715 title=Amazon Brand – Rivet Mid-Century Modern Floor Lamp with Wireless USB Port Charging Wood Table, 59"H, Light Bulb Included

### q016 (image_text)

- Query text: similar style, but in black and not for dining
- Query image: data/raw/images/small/3e/3ed459ef.jpg
- Top results before reranking:
  - rank=1 product_id=B07YZT1DGN|amazon.com type=UMBRELLA prefusion=0.5664 title=AmazonBasics Outdoor Market Patio Steel Umbrella - 9 Foot, Taupe Brown
  - rank=2 product_id=B008U4QI18|amazon.com type=OUTDOOR_LIVING prefusion=0.5448 title=Strathwood Rhodes Market Umbrella
  - rank=3 product_id=B07BK4P5PX|amazon.co.uk type=UMBRELLA prefusion=0.5388 title=AmazonBasics Outdoor Patio Umbrella, 2.74 Meters, Striped Dark Blue and White
  - rank=4 product_id=B07YZV1Z5M|amazon.com type=UMBRELLA prefusion=0.5365 title=AmazonBasics Outdoor Market Patio Steel Umbrella - 9 Foot, White
  - rank=5 product_id=B07XZK5XB9|amazon.ca type=UMBRELLA prefusion=0.4909 title=AmazonBasics Adjustable Patio Hanging Umbrella with Cantilever and Steel Frame - 10 Foot, Taupe Brown
- Top results after reranking:
  - rank=1 product_id=B07Y5XQ2LS|amazon.in type=FLATWARE ce=-6.7595 final=0.8925 title=AmazonBasics Heavy-Weight Plastic Cutlery Set, Black 1440-Pack (720 forks, 480 spoons, 240 knives)
  - rank=2 product_id=B008U4QI18|amazon.com type=OUTDOOR_LIVING ce=-10.4864 final=0.3917 title=Strathwood Rhodes Market Umbrella
  - rank=3 product_id=B00GBVDYRS|amazon.com type=OUTDOOR_LIVING ce=-10.1986 final=0.3783 title=Strathwood Whidbey Cast-Aluminum 8 ft. Market Umbrella
  - rank=4 product_id=B07YZT1DGN|amazon.com type=UMBRELLA ce=-10.7171 final=0.3675 title=AmazonBasics Outdoor Market Patio Steel Umbrella - 9 Foot, Taupe Brown
  - rank=5 product_id=B07YZV1Z5M|amazon.com type=UMBRELLA ce=-10.7000 final=0.3357 title=AmazonBasics Outdoor Market Patio Steel Umbrella - 9 Foot, White

## Negation Example

Queries such as q001 (`not leather`), q003 (`not a dining chair`), and q005 (`not a table lamp`) are included in the before/after examples above. The text cross-encoder can inspect product metadata for these constraints; dense visual evidence is still retained in the final fused score.

## Image+Text Example

Query q016 is included above as an image+text example. Its final score combines cross-encoder text matching with dense multimodal visual evidence from Stage 2.
