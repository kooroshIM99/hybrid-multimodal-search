# Stage 3 - Reranking Summary

- Run name: `hybrid_multimodal_reranker_fusion`
- Reranker model: `jinaai/jina-reranker-m0`
- Reranker type: `multimodal_reranker_with_dense_sparse_fusion`
- Backend: `jina_multimodal`
- Reranker input format: text, image, and image+text queries are paired with compact product metadata and product images when the selected backend supports multimodal scoring; otherwise visual evidence is preserved through dense multimodal retrieval-score fusion.
- Reranking depth: 50
- Score normalization method: per-query z-score for cross-encoder, dense, and sparse scores.
- Fusion weights: {'text': {'ce': 0.75, 'dense': 0.15, 'sparse': 0.1}, 'image': {'ce': 0.75, 'dense': 0.25, 'sparse': 0.0}, 'image_text': {'ce': 0.6, 'dense': 0.3, 'sparse': 0.1}}
- Multimodal component weights: {'text': {'text_text': 0.7, 'text_image': 0.3}, 'image': {'image_image': 0.85, 'image_text': 0.15}, 'image_text': {'image_image': 0.35, 'text_image': 0.35, 'text_text': 0.25, 'image_text': 0.05}}
- Runtime environment: Tesla T4
- Query counts: {'text': 10, 'image': 5, 'image_text': 5}
- Top-1 changed after reranking for 10 queries.
- Runtime seconds: 1232.00

## Notes

- The reranker is applied only to the Stage 2 candidate pool, not to the full catalog.
- For image-only queries, sparse evidence is absent.
- For image+text queries, the final score combines textual constraints with visual evidence.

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
  - rank=1 product_id=B086B5MRFB|amazon.in type=SOFA ce=0.9270 final=1.6180 title=Solimo - 3 Seater Sofa Cum Bed with Storage
  - rank=2 product_id=B07QJXW4JR|amazon.com type=SOFA ce=0.9109 final=1.3910 title=Amazon Brand – Stone & Beam Elizabeth Contemporary Loveseat Sofa, 65"W, Light Grey
  - rank=3 product_id=B073G8Q656|amazon.com type=FURNITURE_COVER ce=0.8914 final=1.2083 title=Amazon Brand – Stone & Beam Carrigan Modern Sofa Couch with Slipcover, 88.5"W, Grey Taupe
  - rank=4 product_id=B07B4MRLT8|amazon.com type=FURNITURE_COVER ce=0.8891 final=1.2052 title=Amazon Brand – Stone & Beam Bartow Living Room Sectional Sofa Couch with Slipcover, 95.5"W, Grey
  - rank=5 product_id=B072PZJZXW|amazon.com type=SOFA ce=0.8980 final=1.1598 title=Amazon Brand – Rivet Emerly Modern Loveseat Sofa, 63"W, Pewter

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
  - rank=1 product_id=B07SSHYD2Z|amazon.co.uk type=HOME_FURNITURE_AND_DECOR ce=0.9484 final=2.1898 title=AmazonBasics Swivel Office Chair with Medium Back and Armrest, Mesh Back, Black
  - rank=2 product_id=B081HWKWN6|amazon.co.uk type=ACCESSORY_OR_PART_OR_SUPPLY ce=0.9105 final=1.7741 title=UMI. by Amazon - Ergonomic office chair, Swivelling Mesh Computer Chair with Adjustable Lumbar Support and PU Armrests, 
  - rank=3 product_id=B081HX9SRM|amazon.co.uk type=ACCESSORY_OR_PART_OR_SUPPLY ce=0.9109 final=1.7612 title=UMI. by Amazon - Ergonomic office chair, Breathable High-Back Mesh Desk Chair with Adjustable Lumbar Support, 3D Armrest
  - rank=4 product_id=B07QLGRVPN|amazon.in type=CHAIR ce=0.9109 final=1.7336 title=AmazonBasics Mid-Back Black Mesh Chair (Renewed)
  - rank=5 product_id=B075Z6S94K|amazon.com type=CHAIR ce=0.8609 final=1.1552 title=Amazon Brand – Rivet Mid-Century Swope Curved Arm Swivel Office Chair, 26"W, Aqua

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
  - rank=1 product_id=B07DBCMTPB|amazon.com type=LAMP ce=0.9527 final=2.0383 title=Amazon Brand – Ravenna Home Clear Ribbed Glass Cylinder Living Room Floor Lamp with LED Bulb - 64.25 Inches, Brushed Nic
  - rank=2 product_id=B0742DNY41|amazon.sg type=LAMP ce=0.9297 final=1.6322 title=Rivet Marble and Brass Floor Lamp, Avery, 63"H, With Bulb
  - rank=3 product_id=B0824F7ZLF|amazon.com type=LAMP ce=0.9332 final=1.5547 title=Amazon Brand – Ravenna Home Traditional Metal Downbridge Floor Lamp with Adjustable Shade, LED Bulb Included, 58.25"H, D
  - rank=4 product_id=B075X2YJHZ|amazon.com type=LAMP ce=0.9234 final=1.5171 title=Amazon Brand – Stone & Beam Vintage Industrial Spotlight Tripod Floor Lamp With LED Light Bulb - 25.5 x 25.5 x 60 Inches
  - rank=5 product_id=B07B4ZK8BR|amazon.com type=LAMP ce=0.9215 final=1.5097 title=Amazon Brand – Rivet Mid-Century Modern Floor Lamp with Wireless USB Port Charging Wood Table, 59"H, Light Bulb Included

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
  - rank=1 product_id=B008U4QI18|amazon.com type=OUTDOOR_LIVING ce=0.8477 final=1.3468 title=Strathwood Rhodes Market Umbrella
  - rank=2 product_id=B00GBVDYRS|amazon.com type=OUTDOOR_LIVING ce=0.8480 final=1.3087 title=Strathwood Whidbey Cast-Aluminum 8 ft. Market Umbrella
  - rank=3 product_id=B07YZT1DGN|amazon.com type=UMBRELLA ce=0.8406 final=1.2934 title=AmazonBasics Outdoor Market Patio Steel Umbrella - 9 Foot, Taupe Brown
  - rank=4 product_id=B07YZV1Z5M|amazon.com type=UMBRELLA ce=0.8420 final=1.2870 title=AmazonBasics Outdoor Market Patio Steel Umbrella - 9 Foot, White
  - rank=5 product_id=B07BK4P5PX|amazon.co.uk type=UMBRELLA ce=0.8346 final=1.2169 title=AmazonBasics Outdoor Patio Umbrella, 2.74 Meters, Striped Dark Blue and White

## Negation Example

Queries such as q001 (`not leather`), q003 (`not a dining chair`), and q005 (`not a table lamp`) are included in the before/after examples above. The reranker can inspect product metadata for these constraints; visual evidence is still retained in the final fused score.

## Image+Text Example

Query q016 is included above as an image+text example. Its final score combines reranker evidence with dense multimodal visual evidence from Stage 2.
