"""GitHub repository inspection for tier-3 candidates."""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .config import LocatorConfig
from .schemas import GitHubInspection


def parse_github_repo(url: str) -> tuple[str, str] | None:
    """ Extract the GitHub owner and repository name from a GitHub URL. """
    low = url.lower()
    if "github.com/" not in low:
        return None
    after = url.split("github.com/", 1)[1]
    parts = [p for p in after.split("/") if p]
    if len(parts) < 2:
        return None
    owner = parts[0]
    repo = parts[1].replace(".git", "")
    return owner, repo


def _github_get(url: str, cfg: LocatorConfig) -> tuple[int, dict[str, Any] | None, str | None]:
    """Send a GET request to the GitHub API and return: status_code, payload and error_messages"""
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": cfg.http_user_agent,
    }
    if cfg.github_token:
        headers["Authorization"] = f"Bearer {cfg.github_token}"
    req = Request(url=url, headers=headers, method="GET")
    try:
        with urlopen(req, timeout=cfg.http_timeout_seconds) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return int(resp.status), json.loads(body), None
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else ""
        try:
            payload = json.loads(body) if body else None
        except json.JSONDecodeError:
            payload = None
        return int(exc.code), payload, str(exc)
    except Exception as exc:
        return 0, None, str(exc)


def inspect_repo(
    owner: str,
    repo: str,
    cfg: LocatorConfig,
    github_cache: Any,
    logger: Any,
    count_http_call: Any,
) -> GitHubInspection:
    """
    Inspect a GitHub repository and determine whether it appears to contain dataset files.
    The function first checks the cache, then queries the repository metadata and the recursive file tree of the default branch.
    It counts files whose extensions match cfg.github_data_extensions and whose size >= cfg.github_min_data_file_size_bytes,
    then returns a GitHubInspection record.
    """
    cache_key = f"{owner.lower()}/{repo.lower()}"
    # return the cached result immediately if this repo has already been inspected
    cached = github_cache.get(cache_key)
    if isinstance(cached, dict):
        return GitHubInspection(**cached)

    # query GitHub repository metadata
    repo_url = f"https://api.github.com/repos/{owner}/{repo}"
    count_http_call()
    status, repo_payload, err = _github_get(repo_url, cfg)

    # if the repo does not exist or metadata request fails, return exists=False
    if status != 200 or not isinstance(repo_payload, dict):
        inspection = GitHubInspection(
            owner=owner,
            repo=repo,
            exists=False,
            archived=False,
            default_branch=None,
            tree_truncated=False,
            data_file_count=0,
            data_file_total_bytes=0,
            largest_data_file=None,
            has_substantial_data=False,
            appears_code_only=True,
            error=err or f"repo_metadata_status={status}",
        )
        github_cache.set(cache_key, inspection.__dict__)
        return inspection

    # if metadata request succeeds, extract the default branch
    default_branch = str(repo_payload.get("default_branch") or "")
    archived = bool(repo_payload.get("archived", False))

    # query the recursive file tree of the default branch
    tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{default_branch}?recursive=1"
    count_http_call()
    tree_status, tree_payload, tree_err = _github_get(tree_url, cfg)

    if tree_status != 200 or not isinstance(tree_payload, dict):
        inspection = GitHubInspection(
            owner=owner,
            repo=repo,
            exists=True,
            archived=archived,
            default_branch=default_branch or None,
            tree_truncated=False,
            data_file_count=0,
            data_file_total_bytes=0,
            largest_data_file=None,
            has_substantial_data=False,
            appears_code_only=True,
            error=tree_err or f"tree_status={tree_status}",
        )
        github_cache.set(cache_key, inspection.__dict__)
        return inspection

    tree_items = tree_payload.get("tree")
    if not isinstance(tree_items, list):
        tree_items = []
    truncated = bool(tree_payload.get("truncated", False))

    data_file_count = 0
    data_file_total_bytes = 0
    largest_data_file: dict[str, Any] | None = None

    # scan repository files for likely dataset files
    exts = tuple(cfg.github_data_extensions)
    for item in tree_items:
        if not isinstance(item, dict):
            continue
        if item.get("type") != "blob":
            continue
        path = str(item.get("path") or "")
        size_raw = item.get("size", 0)
        try:
            size = int(size_raw)
        except (TypeError, ValueError):
            size = 0
        lower_path = path.lower()
        # only consider files with dataset-like extensions configured in cfg.github_data_extensions
        if not lower_path.endswith(exts):
            continue
        # ignore small files, which are less likely to be meaningful datasets
        if size < cfg.github_min_data_file_size_bytes:
            continue

        data_file_count += 1
        data_file_total_bytes += size
        if largest_data_file is None or size > int(largest_data_file.get("size", 0)):
            largest_data_file = {"path": path, "size": size}

    has_substantial_data = data_file_count >= 1 and data_file_total_bytes >= 100_000
    appears_code_only = data_file_count == 0

    inspection = GitHubInspection(
        owner=owner,
        repo=repo,
        exists=True,
        archived=archived,
        default_branch=default_branch or None,
        tree_truncated=truncated,
        data_file_count=data_file_count,
        data_file_total_bytes=data_file_total_bytes,
        largest_data_file=largest_data_file,
        has_substantial_data=has_substantial_data,
        appears_code_only=appears_code_only,
        error=None,
    )
    github_cache.set(cache_key, inspection.__dict__)
    logger.info(
        "github_inspect repo=%s/%s files=%s bytes=%s substantial=%s truncated=%s",
        owner,
        repo,
        data_file_count,
        data_file_total_bytes,
        has_substantial_data,
        truncated,
    )
    return inspection
