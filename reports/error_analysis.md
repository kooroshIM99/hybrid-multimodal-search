# Stage 4 - Error Analysis

This qualitative analysis compares top results before reranking and after reranking using the manually judged qrels.

## Case 1 - Dense retrieval works better than sparse retrieval

- Query id: `q010`
- Query type: `text`
- Query text: glass vase for flowers, transparent and tall, not ceramic
- Query image: `(none)`
- Before run: `sparse_splade` NDCG@10=0.000
- After run: `dense_single_vector` NDCG@10=1.000

Top results before reranking:
  - rank=1 rel=0 product_id=B078JMJC49|amazon.com type=VASE title=Amazon Brand – Rivet Mid Century Modern Ceramic Home Decor Flower Vase - 12 Inch, Blue and Green
  - rank=2 rel=0 product_id=B078JGRLCJ|amazon.com type=VASE title=Amazon Brand – Rivet Mid Century Modern Round Ceramic Home Decor Flower Vase - 5 Inch, Blue and Green
  - rank=3 rel=unjudged product_id=B075HR4ZDB|amazon.com type=VASE title=Amazon Brand – Stone & Beam Modern Decorative Ceramic Vase Decor With Geometric Pattern, 7.7 Inch Height, White
  - rank=4 rel=0 product_id=B075HXLWTN|amazon.com type=VASE title=Amazon Brand – Rivet Modern Angled Stoneware Home Decor Flower Vase - 9 Inch, White
  - rank=5 rel=0 product_id=B075HWDTMM|amazon.com type=VASE title=Amazon Brand – Rivet Modern Angled Stoneware Home Decor Flower Vase - 12 Inch, White

Top results after reranking:
  - rank=1 rel=1 product_id=B086XH2CBN|amazon.ca type=FOOD_SERVICE_SUPPLY title=AmazonCommercial Hospitality Glass Vase, 66.3 oz, Set of 2
  - rank=2 rel=unjudged product_id=B086K7LM66|amazon.co.uk type=DRINKING_CUP title=AmazonCommercial Stemless Champagne Flute Glasses, 9.75 oz, Set of 12
  - rank=3 rel=unjudged product_id=B086XGZ6PZ|amazon.co.uk type=DRINKING_CUP title=AmazonCommercial Highball Drinking Glasses, Barware Glass Tumbler, 381.5 ml, Set of 6
  - rank=4 rel=0 product_id=B075HWDTMM|amazon.com type=VASE title=Amazon Brand – Rivet Modern Angled Stoneware Home Decor Flower Vase - 12 Inch, White
  - rank=5 rel=0 product_id=B075HWX46N|amazon.com type=VASE title=Amazon Brand – Stone & Beam Modern Crosshatch Home Decor Flower Vase - 11 Inch, Blue

Explanation: Dense vectors capture visual/category similarity even when exact words do not line up. This helps when product text is sparse or the query is visually grounded.

## Case 2 - Sparse retrieval works better than dense retrieval

- Query id: `q007`
- Query type: `text`
- Query text: beige area rug with a simple design, not colorful
- Query image: `(none)`
- Before run: `dense_single_vector` NDCG@10=0.803
- After run: `sparse_splade` NDCG@10=0.955

Top results before reranking:
  - rank=1 rel=2 product_id=B071LQHVJZ|amazon.com type=HOME_FURNITURE_AND_DECOR title=Amazon Brand – Stone & Beam Contemporary Interlocking Rings Wool Area Rug, 5 x 7 Foot, Beige
  - rank=2 rel=0 product_id=B075JR5KF5|amazon.co.uk type=HOME_FURNITURE_AND_DECOR title=Stone & Beam Traditional Regal Adornment Rug
  - rank=3 rel=unjudged product_id=B07CTRWV5G|amazon.ca type=OTTOMAN title=Neutral Swatch, Rivet 25010051
  - rank=4 rel=unjudged product_id=B07KRBQY8K|amazon.com type=OTTOMAN title=Tan Swatch, Ravenna Home
  - rank=5 rel=unjudged product_id=B07P1TKX9L|amazon.com type=SWATCH title=Stone & Beam Haze Swatch, Stone & Beam

Top results after reranking:
  - rank=1 rel=2 product_id=B071LQHVJZ|amazon.com type=HOME_FURNITURE_AND_DECOR title=Amazon Brand – Stone & Beam Contemporary Interlocking Rings Wool Area Rug, 5 x 7 Foot, Beige
  - rank=2 rel=1 product_id=B07TCGFHRD|amazon.co.uk type=HOME_FURNITURE_AND_DECOR title=Amazon Brand - Movian Struma, Rectangular area rug, 221 cm x 160 cm (L x W), Geometric pattern
  - rank=3 rel=0 product_id=B0794PSNTT|amazon.ca type=HOME_LIGHTING_AND_LAMPS title=Stone & Beam Floral Kaleidoscope Traditional Area Rug
  - rank=4 rel=0 product_id=B07GFGV877|amazon.co.uk type=HOME_FURNITURE_AND_DECOR title=Rivet Abstract Reflections Wool Rug, 4' x 6', Navy Blue
  - rank=5 rel=0 product_id=B084H87DQZ|amazon.ae type=HOME_FURNITURE_AND_DECOR title=Rivet Contemporary Geometric Area Rug

Explanation: Sparse retrieval benefits from exact terms such as material, product type, or negative constraints that are explicitly present in product metadata.

## Case 3 - Cross-encoder reranking improves ranking

- Query id: `q007`
- Query type: `text`
- Query text: beige area rug with a simple design, not colorful
- Query image: `(none)`
- Before run: `hybrid_prefusion` NDCG@10=0.847
- After run: `hybrid_cross_encoder_fused` NDCG@10=0.952

Top results before reranking:
  - rank=1 rel=2 product_id=B071LQHVJZ|amazon.com type=HOME_FURNITURE_AND_DECOR title=Amazon Brand – Stone & Beam Contemporary Interlocking Rings Wool Area Rug, 5 x 7 Foot, Beige
  - rank=2 rel=0 product_id=B075JR5KF5|amazon.co.uk type=HOME_FURNITURE_AND_DECOR title=Stone & Beam Traditional Regal Adornment Rug
  - rank=3 rel=1 product_id=B07TCGFHRD|amazon.co.uk type=HOME_FURNITURE_AND_DECOR title=Amazon Brand - Movian Struma, Rectangular area rug, 221 cm x 160 cm (L x W), Geometric pattern
  - rank=4 rel=0 product_id=B0794PSNTT|amazon.ca type=HOME_LIGHTING_AND_LAMPS title=Stone & Beam Floral Kaleidoscope Traditional Area Rug
  - rank=5 rel=0 product_id=B084H87DQZ|amazon.ae type=HOME_FURNITURE_AND_DECOR title=Rivet Contemporary Geometric Area Rug

Top results after reranking:
  - rank=1 rel=2 product_id=B071LQHVJZ|amazon.com type=HOME_FURNITURE_AND_DECOR title=Amazon Brand – Stone & Beam Contemporary Interlocking Rings Wool Area Rug, 5 x 7 Foot, Beige
  - rank=2 rel=1 product_id=B07TCGFHRD|amazon.co.uk type=HOME_FURNITURE_AND_DECOR title=Amazon Brand - Movian Struma, Rectangular area rug, 221 cm x 160 cm (L x W), Geometric pattern
  - rank=3 rel=0 product_id=B0794PSNTT|amazon.ca type=HOME_LIGHTING_AND_LAMPS title=Stone & Beam Floral Kaleidoscope Traditional Area Rug
  - rank=4 rel=0 product_id=B084H87DQZ|amazon.ae type=HOME_FURNITURE_AND_DECOR title=Rivet Contemporary Geometric Area Rug
  - rank=5 rel=0 product_id=B082Q8NLZ3|amazon.com type=FURNITURE_COVER title=Amazon Brand – Stone & Beam Conner Slipcover Sofa Couch, 90"W, Beige

Explanation: The cross-encoder can compare the query against richer product text and move strongly relevant products upward inside the candidate pool.

## Case 4 - Cross-encoder reranking hurts ranking

- Query id: `q010`
- Query type: `text`
- Query text: glass vase for flowers, transparent and tall, not ceramic
- Query image: `(none)`
- Before run: `hybrid_prefusion` NDCG@10=0.333
- After run: `hybrid_cross_encoder_fused` NDCG@10=0.000

Top results before reranking:
  - rank=1 rel=0 product_id=B078JMJC49|amazon.com type=VASE title=Amazon Brand – Rivet Mid Century Modern Ceramic Home Decor Flower Vase - 12 Inch, Blue and Green
  - rank=2 rel=0 product_id=B075HWDTMM|amazon.com type=VASE title=Amazon Brand – Rivet Modern Angled Stoneware Home Decor Flower Vase - 12 Inch, White
  - rank=3 rel=0 product_id=B078JGHZT3|amazon.com type=VASE title=Amazon Brand – Stone & Beam Modern Ceramic Home Decor Flower Vase - 7 Inch, Teal White Tan
  - rank=4 rel=0 product_id=B075HWX46N|amazon.com type=VASE title=Amazon Brand – Stone & Beam Modern Crosshatch Home Decor Flower Vase - 11 Inch, Blue
  - rank=5 rel=0 product_id=B078JJDPR2|amazon.com type=VASE title=Amazon Brand – Stone & Beam Modern Ceramic Home Decor Flower Vase - 7 Inch, Teal White Tan

Top results after reranking:
  - rank=1 rel=0 product_id=B078JMJC49|amazon.com type=VASE title=Amazon Brand – Rivet Mid Century Modern Ceramic Home Decor Flower Vase - 12 Inch, Blue and Green
  - rank=2 rel=0 product_id=B078JGRLCJ|amazon.com type=VASE title=Amazon Brand – Rivet Mid Century Modern Round Ceramic Home Decor Flower Vase - 5 Inch, Blue and Green
  - rank=3 rel=0 product_id=B075HWDTMM|amazon.com type=VASE title=Amazon Brand – Rivet Modern Angled Stoneware Home Decor Flower Vase - 12 Inch, White
  - rank=4 rel=0 product_id=B075HXLWTN|amazon.com type=VASE title=Amazon Brand – Rivet Modern Angled Stoneware Home Decor Flower Vase - 9 Inch, White
  - rank=5 rel=0 product_id=B078JGHZT3|amazon.com type=VASE title=Amazon Brand – Stone & Beam Modern Ceramic Home Decor Flower Vase - 7 Inch, Teal White Tan

Explanation: Text-only reranking can over-weight textual similarity and under-use the reference image, especially for image or image+text queries.

## Case 5 - Image or image+text query with multimodal reranker

- Query id: `q016`
- Query type: `image_text`
- Query text: similar style, but in black and not for dining
- Query image: `data/raw/images/small/3e/3ed459ef.jpg`
- Before run: `hybrid_prefusion` NDCG@10=0.849
- After run: `hybrid_multimodal_reranker_fused` NDCG@10=0.914

Top results before reranking:
  - rank=1 rel=1 product_id=B07YZT1DGN|amazon.com type=UMBRELLA title=AmazonBasics Outdoor Market Patio Steel Umbrella - 9 Foot, Taupe Brown
  - rank=2 rel=2 product_id=B008U4QI18|amazon.com type=OUTDOOR_LIVING title=Strathwood Rhodes Market Umbrella
  - rank=3 rel=1 product_id=B07BK4P5PX|amazon.co.uk type=UMBRELLA title=AmazonBasics Outdoor Patio Umbrella, 2.74 Meters, Striped Dark Blue and White
  - rank=4 rel=0 product_id=B07YZV1Z5M|amazon.com type=UMBRELLA title=AmazonBasics Outdoor Market Patio Steel Umbrella - 9 Foot, White
  - rank=5 rel=1 product_id=B07XZK5XB9|amazon.ca type=UMBRELLA title=AmazonBasics Adjustable Patio Hanging Umbrella with Cantilever and Steel Frame - 10 Foot, Taupe Brown

Top results after reranking:
  - rank=1 rel=2 product_id=B008U4QI18|amazon.com type=OUTDOOR_LIVING title=Strathwood Rhodes Market Umbrella
  - rank=2 rel=1 product_id=B00GBVDYRS|amazon.com type=OUTDOOR_LIVING title=Strathwood Whidbey Cast-Aluminum 8 ft. Market Umbrella
  - rank=3 rel=1 product_id=B07YZT1DGN|amazon.com type=UMBRELLA title=AmazonBasics Outdoor Market Patio Steel Umbrella - 9 Foot, Taupe Brown
  - rank=4 rel=0 product_id=B07YZV1Z5M|amazon.com type=UMBRELLA title=AmazonBasics Outdoor Market Patio Steel Umbrella - 9 Foot, White
  - rank=5 rel=1 product_id=B07BK4P5PX|amazon.co.uk type=UMBRELLA title=AmazonBasics Outdoor Patio Umbrella, 2.74 Meters, Striped Dark Blue and White

Explanation: The multimodal reranker explicitly scores visual evidence and is therefore the most appropriate reranking signal for image-heavy queries.
