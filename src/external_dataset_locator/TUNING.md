# Tuning Notes

## Evaluated Defaults
- `openalex_high_impact_threshold = 5.0`
- `github_min_data_file_size_bytes = 10240`
- `llm_temperature = 0.0`

## 5-Paper Baseline Observations
- OpenAlex threshold `5.0` produced stable high-impact tagging in the mocked integration path and remained a reasonable default proxy.
- GitHub minimum data-file size `10KB` avoided tiny config/docs files while still retaining expected dataset-bearing repos.
- LLM filtering still produced some false positives on noisy OCR DOI fragments (for example `10.5281/zenodo.13751391)71`), so prompt examples should keep being refined as more labeled papers are added.

## Current Recommendation
Keep defaults as implemented for v1 and re-tune after a larger labeled corpus is available.

## Section Finder Pattern Notes
- Added heading patterns:
  - `data and resource availability`
  - `availability of data and materials`
- Added high-precision fallback cues for unlabeled availability statements:
  - `publicly available at`
  - `sets used in this work are available at`
  - `we provide ... dataset/set/data ... at https://...`
- Rationale: recover MD17/QM9-style unlabeled data statements without lowering
  heading confidence thresholds (to avoid premature section closure).
