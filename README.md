# SciDBExtract

## External Dataset Locator Module

### Purpose
`src/external_dataset_locator` identifies concrete externally hosted datasets for papers already labeled as `externally hosted dataset` by the upstream classifier.

### Inputs
- `preprocessed_content_file` (path to `*.preprocessed_content.json`)
- `base_url`, `llm_model`, `max_context_chars`
- `metadata` (paper metadata plus optional `external_dataset_locator_cfg` overrides)
- `module_outputs` (must contain `dataset_release_classifier.label`)

### Output
Writes `module_outputs["external_dataset_locator"]` with:
- `status` (`completed|skipped|error`)
- `datasets` (accepted dataset entries)
- `rejected_candidates`
- `journal_metrics` (OpenAlex)
- `errors`, `llm_calls`, `http_calls`, `timestamp`, `module_version`

### Config Options
Defaults are implemented in [config.py](/Users/hanguo/Documents/Codes/SciDBExtract/src/external_dataset_locator/config.py).
Key options include:
- `http_timeout_seconds`, `http_max_retries`, `http_user_agent`
- `openalex_email`, `openalex_high_impact_threshold`
- `github_data_extensions`, `github_min_data_file_size_bytes`
- GitHub API authentication uses the `GITHUB_TOKEN` environment variable; do not store the token in config or output JSON.
- `cache_dir`, `cache_ttl_days`
- `llm_temperature`, `llm_max_tokens`
- `enable_github_inspection`, `enable_impact_factor`, `debug_mode`

### Example Output JSON
```json
{
  "status": "completed",
  "reason": null,
  "datasets": [
    {
      "identifier": "10.6084/m9.figshare.978904",
      "url": null,
      "accession_id": "10.6084/m9.figshare.978904",
      "repository": "figshare",
      "repository_tier": 1,
      "release_type": "authored_by_this_paper",
      "contains_data": true,
      "estimated_scale": "large_dataset",
      "reusable_for_modeling": true,
      "availability_status": "unknown",
      "http_status": null,
      "github_inspection": null,
      "context_quote": "...",
      "section": "data_availability",
      "extraction_source": "both",
      "needs_review": false,
      "reasoning": "explicit data release"
    }
  ],
  "rejected_candidates": [],
  "journal_metrics": {
    "journal_name": "Mock Journal",
    "openalex_source_id": "S1",
    "two_yr_mean_citedness": 6.0,
    "paper_cited_by_count": 10,
    "is_high_impact_tag": true,
    "high_impact_threshold_used": 5.0,
    "source": "openalex",
    "lookup_method": "doi"
  },
  "errors": [],
  "llm_calls": 2,
  "http_calls": 2,
  "timestamp": "2026-05-06T00:00:00+00:00",
  "module_version": "0.1.0"
}
```
