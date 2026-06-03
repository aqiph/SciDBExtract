"""Prompt templates for extraction and classification stages."""

from __future__ import annotations

import json
from typing import Any


EXTRACTION_PROMPT = """
You are a scientific dataset extractor.
Identify every dataset, repository, accession number, or data link mentioned in the paper context.

Rules:
- Extract URLs, repository DOIs, accession IDs (e.g., GSE, SRR, PRJNA), repository-name + identifier mentions.
- Capture a short surrounding quote as context_quote.
- Specify section when possible (data_availability/code_availability/abstract/methods/other).
- Do not extract plain paper citations, software websites without data, or generic database mentions with no identifier.
- Return JSON only. No prose. No markdown fences.

Output schema:
{{
  "candidates": [
    {{
      "identifier": "string",
      "type": "url|doi|accession",
      "raw_match": "string",
      "context_quote": "string",
      "section": "string"
    }}
  ]
}}

Few-shot examples:
1) TamGen-style:
Input evidence: "Data availability ... Zenodo (https://doi.org/10.5281/zenodo.13751391) ... github.com/SigmaGenX/TamGen/tree/main/data"
Output candidates include DOI 10.5281/zenodo.13751391 and GitHub URL.

2) QM9-style:
Input evidence: "Figshare. http://dx.doi.org/10.6084/m9.figshare.978904"
Output candidate includes DOI 10.6084/m9.figshare.978904.

Paper title: {paper_title}
Context:
{paper_context}
""".strip()


CLASSIFICATION_PROMPT = """
You are a scientific dataset candidate classifier.
For each candidate, determine whether it refers to a dataset released by this paper.

Rules:
- release_type must be one of: authored_by_this_paper, reused_from_elsewhere, unclear
- contains_data: true only if the candidate likely points to actual data.
- estimated_scale: one of single_record, small_collection, large_dataset, unknown
- reusable_for_modeling: true/false
- reasoning: concise sentence.
- Return JSON only.

Output schema:
{{
  "results": [
    {{
      "identifier": "string",
      "release_type": "authored_by_this_paper|reused_from_elsewhere|unclear",
      "contains_data": true,
      "estimated_scale": "single_record|small_collection|large_dataset|unknown",
      "reusable_for_modeling": true,
      "reasoning": "string",
      "needs_review": false
    }}
  ]
}}

Few-shot examples:
1) CrossDocked GitHub release URL in context "we provide all training and test sets" -> authored_by_this_paper, contains_data=true, estimated_scale=large_dataset.
2) Journal DOI only (paper citation) -> reused_from_elsewhere, contains_data=false.

Paper title: {paper_title}
Candidates JSON:
{candidate_payload}
""".strip()


def build_extraction_prompt(paper_title: str, paper_context: str) -> str:
    return EXTRACTION_PROMPT.format(
        paper_title=paper_title.strip() if paper_title else "",
        paper_context=paper_context,
    )


def build_classification_prompt(paper_title: str, candidates: list[dict[str, Any]]) -> str:
    payload = json.dumps(candidates, ensure_ascii=False, indent=2)
    return CLASSIFICATION_PROMPT.format(
        paper_title=paper_title.strip() if paper_title else "",
        candidate_payload=payload,
    )
