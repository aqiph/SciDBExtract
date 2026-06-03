# Limitations

- The 5-paper evaluation is directional only; it is not statistically robust.
- Accession regexes can still produce edge-case false positives (for example OCR artifacts or model-name collisions).
- `release_type` and `contains_data` rely on LLM judgment and can be wrong.
- Tier-3 GitHub inspection cannot see Git LFS payloads or data linked externally from README files.
- HTTP checks validate reachability, not data quality/content integrity.
- OpenAlex `2yr_mean_citedness` is a proxy metric and not Clarivate JIF.
- Title-fallback OpenAlex matching can collide on common titles.
