# Stage 2 - Retrieval Summary

- Run name: `hybrid_dense_sparse_prefusion`
- Dense model: `Qwen/Qwen3-VL-Embedding-2B`
- Sparse model: `naver/splade-cocondenser-ensembledistil`
- Query counts: {'text': 10, 'image': 5, 'image_text': 5}
- Dense top-K: 100
- Sparse top-K: 100
- Final candidate cap: 200
- Prefusion method: reciprocal rank fusion plus per-query min-max normalized dense/sparse scores
- Prefusion weights: dense=0.55, sparse=0.45; image-only uses dense evidence only
- RRF k: 60
- Average unique candidates per query: 146.90
- Average dense/sparse overlap per query: 28.10
- Runtime seconds: 255.07

## Examples

### q001 (text)

- Query text: gray fabric sofa for a small living room, not leather
- Query image: None
- rank=1 product_id=B086B5MRFB|amazon.in type=SOFA source=['dense', 'sparse'] prefusion=1.0328 title=Solimo - 3 Seater Sofa Cum Bed with Storage
- rank=2 product_id=B07B4MRLT8|amazon.com type=FURNITURE_COVER source=['dense', 'sparse'] prefusion=0.8768 title=Amazon Brand – Stone & Beam Bartow Living Room Sectional Sofa Couch with Slipcover, 95.5"W, Grey
- rank=3 product_id=B07QJXW4JR|amazon.com type=SOFA source=['dense', 'sparse'] prefusion=0.8251 title=Amazon Brand – Stone & Beam Elizabeth Contemporary Loveseat Sofa, 65"W, Light Grey
- rank=4 product_id=B073G8Q656|amazon.com type=FURNITURE_COVER source=['dense', 'sparse'] prefusion=0.8115 title=Amazon Brand – Stone & Beam Carrigan Modern Sofa Couch with Slipcover, 88.5"W, Grey Taupe
- rank=5 product_id=B07K2JGTDN|amazon.com type=SOFA source=['dense', 'sparse'] prefusion=0.8036 title=Rivet Marble (Light Grey) Swatch, Rivet

### q002 (text)

- Query text: modern wooden coffee table with storage
- Query image: None
- rank=1 product_id=B07J1YW3YT|amazon.com type=TABLE source=['dense', 'sparse'] prefusion=0.9596 title=AmazonBasics Lift-Top Storage Coffee Table, Natural
- rank=2 product_id=B07QC861L7|amazon.com type=TABLE source=['dense', 'sparse'] prefusion=0.9027 title=Amazon Brand – Rivet Campbell Mid-Century Coffee Table with Tapered Legs, 47"W, Pale Wood and White
- rank=3 product_id=B07K7NNS6N|amazon.co.uk type=TABLE source=['dense', 'sparse'] prefusion=0.8479 title=Amazon Brand - Alkove Hayes Solid Wood 1-Shelf Coffee Table with Glass Table Top, 100 x 60 x 48cm, Glass/Wild Oak
- rank=4 product_id=B07QJLWJJM|amazon.ca type=TABLE source=['dense', 'sparse'] prefusion=0.8004 title=Stone & Beam Kensington Coffee Table with Chevron Design, 56" W, Acacia
- rank=5 product_id=B07DBF3VJY|amazon.com type=TABLE source=['dense', 'sparse'] prefusion=0.7879 title=Amazon Brand – Ravenna Home Angela Modern Turned Leg Wood Shelf Storage Coffee Table, 44"W, White

### q003 (text)

- Query text: black office chair with armrests, not a dining chair
- Query image: None
- rank=1 product_id=B07SSHYD2Z|amazon.co.uk type=HOME_FURNITURE_AND_DECOR source=['dense', 'sparse'] prefusion=1.0328 title=AmazonBasics Swivel Office Chair with Medium Back and Armrest, Mesh Back, Black
- rank=2 product_id=B081HWKWN6|amazon.co.uk type=ACCESSORY_OR_PART_OR_SUPPLY source=['dense', 'sparse'] prefusion=0.8881 title=UMI. by Amazon - Ergonomic office chair, Swivelling Mesh Computer Chair with Adjustable Lumbar Support and PU Armrests, Breathable Mesh Back
- rank=3 product_id=B081HX9SRM|amazon.co.uk type=ACCESSORY_OR_PART_OR_SUPPLY source=['dense', 'sparse'] prefusion=0.8477 title=UMI. by Amazon - Ergonomic office chair, Breathable High-Back Mesh Desk Chair with Adjustable Lumbar Support, 3D Armrests, Tilt Function and
- rank=4 product_id=B07QLGRVPN|amazon.in type=CHAIR source=['dense', 'sparse'] prefusion=0.7787 title=AmazonBasics Mid-Back Black Mesh Chair (Renewed)
- rank=5 product_id=B075Z6S94K|amazon.com type=CHAIR source=['dense', 'sparse'] prefusion=0.5113 title=Amazon Brand – Rivet Mid-Century Swope Curved Arm Swivel Office Chair, 26"W, Aqua
