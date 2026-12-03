# Stage 5 - LLM Output Summary

## Setup

- LLM model name: `gpt-4.1-mini`
- LLM base URL: `https://api.gapgpt.app/v1`
- Reranked input: `outputs/reranked_results_multimodal.jsonl`
- Top products per query: 8
- The multimodal reranked results were selected for Stage 5 because Stage 4 showed stronger MAP overall and much better image_text behavior than the text-only cross-encoder.
- Workflow: LangGraph nodes `prepare_prompt -> call_llm -> validate_output -> retry/fallback`.

## Prompting template

The LLM prompt includes the query text, whether a query image was provided, top reranked product metadata, allowed role labels, allowed decision labels, and the exact JSON schema. The system instruction requires JSON only and forbids inventing unavailable commerce facts.

## JSON validity and schema-valid status

- Number of generated answers: 20
- JSON validity rate before repair: 8/20 (40.0%)
- Schema-valid rate before repair: 8/20 (40.0%)
- Final JSON validity rate after repair/fallback: 100.0%
- Final schema-valid rate after repair/fallback: 100.0%
- Number of repaired outputs: 12
- Number of fallback outputs: 9

## Failure case or limitation

The most important limitation is that the LLM only sees metadata and image paths, not the rendered pixels themselves. Visual evidence is therefore grounded in the multimodal reranker and the available image-path context. If the provider returns invalid JSON, the workflow retries and then falls back to a deterministic schema-valid answer.

## Example final answers

```json
{
  "query_id": "q001",
  "interpreted_need": {
    "category": "SOFA",
    "use_case": "small living room seating",
    "positive_preferences": [
      "gray color",
      "fabric material"
    ],
    "negative_constraints": [
      "not leather"
    ],
    "visual_preferences": [
      "gray fabric sofa"
    ],
    "uncertain_fields": [
      "exact size constraints for small living room"
    ]
  },
  "product_judgements": [
    {
      "product_id": "B086B5MRFB|amazon.in",
      "role": "exact",
      "evidence": [
        "Category: SOFA",
        "Color: Grey",
        "Material: Fabric",
        "Title: Solimo - 3 Seater Sofa Cum Bed with Storage",
        "Dimensions: 850 x 850 x 2020 millimeters (compact size)",
        "Description mentions fabric sofa in grey"
      ],
      "constraint_violations": [],
      "reason": "Matches gray fabric sofa requirement, suitable size for small living room, not leather."
    },
    {
      "product_id": "B07QJXW4JR|amazon.com",
      "role": "substitute",
      "evidence": [
        "Category: SOFA",
        "Color: Flax (not gray)",
        "Material: unknown",
        "Title: Stone & Beam Elizabeth Contemporary Loveseat Sofa, Light Grey",
        "Image shows light grey fabric sofa"
      ],
      "constraint_violations": [],
      "reason": "Color is light grey (flax) which is close but not exact gray; material not specified but likely fabric; could be a substitute."
    },
    {
      "product_id": "B073G8Q656|amazon.com",
      "role": "irrelevant",
      "evidence": [
        "Category: FURNITURE_COVER",
        "Product is a sofa slipcover, not a sofa"
      ],
      "constraint_violations": [
        "Not a sofa product"
      ],
      "reason": "This is a sofa slipcover, not a sofa itself."
    },
    {
      "product_id": "B07B4MRLT8|amazon.com",
      "role": "irrelevant",
      "evidence": [
        "Category: FURNITURE_COVER",
        "Material: stone (not fabric sofa)",
        "Product is a sofa slipcover"
      ],
      "constraint_violations": [
        "Not a sofa product",
        "Material not fabric"
      ],
      "reason": "This is a sofa slipcover with stone material, not a fabric sofa."
    },
    {
      "product_id": "B07B4D88DY|amazon.com",
      "role": "irrelevant",
      "evidence": [
        "Category: SOFA",
        "Material: Metal (not fabric)",
        "Color: Charcoal Grey"
      ],
      "constraint_violations": [
        "Material not fabric"
      ],
      "reason": "Material is metal, not fabric; does not meet fabric requirement."
    }
  ],
  "decision": "recommend_exact",
  "customer_response": "The Solimo 3 Seater Sofa Cum Bed in grey fabric fits your need for a gray fabric sofa suitable for a small living room and is not leather."
}
```

```json
{
  "query_id": "q002",
  "interpreted_need": {
    "category": "Coffee Tables",
    "use_case": "modern wooden coffee table with storage",
    "positive_preferences": [
      "modern style",
      "wood material",
      "storage feature"
    ],
    "negative_constraints": [],
    "visual_preferences": [
      "modern design"
    ],
    "uncertain_fields": []
  },
  "product_judgements": [
    {
      "product_id": "B07K7NNS6N|amazon.co.uk",
      "role": "exact",
      "evidence": [
        "Category: Coffee Tables",
        "Material: Oak (wood)",
        "Style: Modern",
        "Features: bottom shelf for storage",
        "Visual: modern wooden table with glass top and shelf visible"
      ],
      "constraint_violations": [],
      "reason": "Meets all criteria: modern style, wooden material, and has storage shelf."
    },
    {
      "product_id": "B07J1YW3YT|amazon.com",
      "role": "exact",
      "evidence": [
        "Category: Coffee Tables",
        "Material: Wood",
        "Features: lift-top with hidden storage",
        "Style: Transitional (close to modern)",
        "Visual: wooden table with storage under lift top"
      ],
      "constraint_violations": [],
      "reason": "Has wooden material, storage, and a modern-ish style suitable for the query."
    },
    {
      "product_id": "B07DBF3VJY|amazon.com",
      "role": "substitute",
      "evidence": [
        "Category: Coffee Tables",
        "Material: wood",
        "Style: Bold eclectic (not modern)",
        "Features: lower shelf for storage"
      ],
      "constraint_violations": [],
      "reason": "Has wood and storage but style is not modern, so a substitute."
    },
    {
      "product_id": "B07QC861L7|amazon.com",
      "role": "substitute",
      "evidence": [
        "Category: Coffee Tables",
        "Material: Engineered Wood",
        "Style: Coffee Table (generic)",
        "Features: pull drawer for storage",
        "Visual: mid-century style, not modern"
      ],
      "constraint_violations": [],
      "reason": "Has storage and wood but style is vintage/mid-century, not modern, so substitute."
    },
    {
      "product_id": "B07GF51SLB|amazon.co.uk",
      "role": "substitute",
      "evidence": [
        "Category: Coffee Tables",
        "Material: MDF with walnut veneer and metal frame",
        "Style: Mid-Century",
        "Features: 1 shelf for storage"
      ],
      "constraint_violations": [],
      "reason": "Has storage but material is MDF and metal, style mid-century, so substitute."
    },
    {
      "product_id": "B07K7K4CM2|amazon.co.uk",
      "role": "exact",
      "evidence": [
        "Category: Coffee Tables",
        "Material: Oak (wood)",
        "Style: Modern",
        "Features: 1 shelf for storage",
        "Visual: modern wooden table with glass top and shelf"
      ],
      "constraint_violations": [],
      "reason": "Meets all criteria: modern style, wooden material, and storage shelf."
    }
  ],
  "decision": "recommend_exact",
  "customer_response": "I found several modern wooden coffee tables with storage shelves that match your request well."
}
```

```json
{
  "query_id": "q003",
  "interpreted_need": {
    "category": "office chair",
    "use_case": "office seating",
    "positive_preferences": [
      "black color",
      "armrests"
    ],
    "negative_constraints": [
      "not a dining chair"
    ],
    "visual_preferences": [
      "black office chair with armrests"
    ],
    "uncertain_fields": [
      "material",
      "style"
    ]
  },
  "product_judgements": [
    {
      "product_id": "B07SSHYD2Z|amazon.co.uk",
      "role": "exact",
      "evidence": [
        "Title: AmazonBasics Swivel Office Chair with Medium Back and Armrest, Mesh Back, Black",
        "Category path: Home Office Furniture/Chairs & Stools/Desk Chairs",
        "Features: office chair with armrest, black color implied by title",
        "Image shows black office chair with armrests"
      ],
      "constraint_violations": [],
      "reason": "Meets all criteria: black office chair with armrests, not a dining chair, suitable for office use"
    },
    {
      "product_id": "B081HWKWN6|amazon.co.uk",
      "role": "exact",
      "evidence": [
        "Title: UMI. by Amazon - Ergonomic office chair, Swivelling Mesh Computer Chair with Adjustable Lumbar Support and PU Armrests, Breathable Mesh Back and Padded Seat, 150 kg Max Load",
        "Color: Black",
        "Category path: Home Office Furniture/Chairs & Stools/Desk Chairs",
        "Image shows black office chair with armrests"
      ],
      "constraint_violations": [],
      "reason": "Black office chair with armrests, clearly not a dining chair, suitable for office use"
    },
    {
      "product_id": "B081HX9SRM|amazon.co.uk",
      "role": "exact",
      "evidence": [
        "Title: UMI. by Amazon - Ergonomic office chair, Breathable High-Back Mesh Desk Chair with Adjustable Lumbar Support, 3D Armrests, Tilt Function and 360° Rotating Wheels",
        "Color: Black",
        "Category path: Home Office Furniture/Chairs & Stools/Desk Chairs",
        "Image shows black office chair with armrests"
      ],
      "constraint_violations": [],
      "reason": "Black office chair with armrests, not a dining chair, suitable for office use"
    },
    {
      "product_id": "B07QLGRVPN|amazon.in",
      "role": "exact",
      "evidence": [
        "Title: AmazonBasics Mid-Back Black Mesh Chair (Renewed)",
        "Color: Black",
        "Category path: Study & Home Office Furniture/Chairs & Sofas/Desk Chairs",
        "Features: office chair with armrests implied by category and image",
        "Image shows black office chair with armrests"
      ],
      "constraint_violations": [],
      "reason": "Black office chair with armrests, not a dining chair, suitable for office use"
    },
    {
      "product_id": "B075Z6S94K|amazon.com",
      "role": "irrelevant",
      "evidence": [
        "Title: Amazon Brand – Rivet Mid-Century Swope Curved Arm Swivel Office Chair, 26\"W, Aqua",
        "Color: Teal",
        "Category path: Home Office Furniture/Home Office Chairs/Home Office Desk Chairs",
        "Image shows teal colored chair"
      ],
      "constraint_violations": [
        "color not black"
      ],
      "reason": "Color is teal, not black as requested"
    }
  ],
  "decision": "recommend_exact",
  "customer_response": "I found several black office chairs with armrests that are not dining chairs, suitable for your office use."
}
```

## Limitations

- The answer generator does not retrieve new products; it only structures the top reranked candidates.
- The workflow prevents unavailable commerce claims in `customer_response`, but product metadata can still be incomplete.
- The output is grounded in catalog metadata and reranker order; it is not a substitute for a live product page.

## Generation log

| Query | Type | Attempts | Initial JSON | Initial schema-valid | Fallback |
|---|---|---:|---:|---:|---:|
| q001 | text | 1 | True | True | False |
| q002 | text | 2 | False | False | False |
| q003 | text | 1 | True | True | False |
| q004 | text | 1 | True | True | False |
| q005 | text | 2 | False | False | False |
| q006 | text | 2 | False | False | False |
| q007 | text | 1 | True | True | False |
| q008 | text | 1 | True | True | False |
| q009 | text | 1 | True | True | False |
| q010 | text | 1 | True | True | False |
| q011 | image | 1 | True | True | False |
| q012 | image | 2 | False | False | True |
| q013 | image | 2 | False | False | True |
| q014 | image | 2 | False | False | True |
| q015 | image | 2 | False | False | True |
| q016 | image_text | 2 | False | False | True |
| q017 | image_text | 2 | False | False | True |
| q018 | image_text | 2 | False | False | True |
| q019 | image_text | 2 | False | False | True |
| q020 | image_text | 2 | False | False | True |
