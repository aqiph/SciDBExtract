"""
Repository patterns and tiering rules for dataset identifiers.
Encodes domain knowledge about which repositories exist, 
how to recognize their identifiers, and how trustworthy each one is as a dataset source.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlparse


@dataclass(frozen=True)
class RepoPattern:
    name: str
    type: str
    pattern: re.Pattern[str]
    validator: Callable[[str], bool]


def _always_true(_: str) -> bool:
    return True


def _geo_validator(val: str) -> bool:
    return bool(re.fullmatch(r"GSE\d{3,9}", val, re.IGNORECASE))


def _sra_validator(val: str) -> bool:
    return bool(re.fullmatch(r"(?:SRP|SRS|SRR|ERP|ERR|DRP|DRR)\d{3,10}", val, re.IGNORECASE))


def _arrayexpress_validator(val: str) -> bool:
    return bool(re.fullmatch(r"E-[A-Z]{4}-\d{2,7}", val, re.IGNORECASE))


def _bioproject_validator(val: str) -> bool:
    return bool(re.fullmatch(r"PRJ(?:NA|EB|DB)\d{3,10}", val, re.IGNORECASE))


def _pdb_validator(val: str) -> bool:
    return bool(re.fullmatch(r"[0-9][A-Za-z0-9]{3}", val))


### Map repository name -> compiled regex
PATTERNS: dict[str, RepoPattern] = {
    "zenodo_doi": RepoPattern(
        name="zenodo",
        type="doi",
        pattern=re.compile(r"\b10\.5281/zenodo\.\d+\b", re.IGNORECASE),
        validator=_always_true,
    ),
    "figshare_doi": RepoPattern(
        name="figshare",
        type="doi",
        pattern=re.compile(r"\b10\.6084/m9\.figshare\.\d+\b", re.IGNORECASE),
        validator=_always_true,
    ),
    "doi_url": RepoPattern(
        name="doi",
        type="url",
        pattern=re.compile(r"https?://(?:dx\.)?doi\.org/[^\s\"'<>]+", re.IGNORECASE),
        validator=_always_true,
    ),
    "generic_url": RepoPattern(
        name="url",
        type="url",
        pattern=re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE),
        validator=_always_true,
    ),
    "geo_accession": RepoPattern(
        name="geo",
        type="accession",
        pattern=re.compile(r"\bGSE\d{3,9}\b", re.IGNORECASE),
        validator=_geo_validator,
    ),
    "sra_accession": RepoPattern(
        name="sra",
        type="accession",
        pattern=re.compile(r"\b(?:SRP|SRS|SRR|ERP|ERR|DRP|DRR)\d{3,10}\b", re.IGNORECASE),
        validator=_sra_validator,
    ),
    "arrayexpress_accession": RepoPattern(
        name="arrayexpress",
        type="accession",
        pattern=re.compile(r"\bE-[A-Z]{4}-\d{2,7}\b", re.IGNORECASE),
        validator=_arrayexpress_validator,
    ),
    "bioproject_accession": RepoPattern(
        name="bioproject",
        type="accession",
        pattern=re.compile(r"\bPRJ(?:NA|EB|DB)\d{3,10}\b", re.IGNORECASE),
        validator=_bioproject_validator,
    ),
    "pdb_id": RepoPattern(
        name="pdb",
        type="accession",
        pattern=re.compile(r"\b[0-9][A-Za-z0-9]{3}\b"),
        validator=_pdb_validator,
    ),
}


### Map repository name -> tier (1, 2, 3, or 4)
REPOSITORY_TIERS: dict[str, int] = {
    # Tier 1: Strong, general-purpose data repositories.
    "zenodo": 1,
    "figshare": 1,
    "geo": 1,
    "sra": 1,
    "arrayexpress": 1,
    "bioproject": 1,
    "pdb": 1,
    "kaggle": 1,
    "dryad": 1,
    "osf": 1,
    # Tier 2: General scholarly infra / publication adjunct.
    "doi": 2,
    "nature": 2,
    "springer": 2,
    "wiley": 2,
    # Tier 3: Code hosting or mixed repositories.
    "github": 3,
    "gitlab": 3,
    "bitbucket": 3,
    # Tier 4: Known non-dataset sources.
    "non_dataset_domain": 4,
    "unknown": 4,
}


### Pre-filter before LLM classification
KNOWN_NON_DATASET_DOMAINS: set[str] = {
    "pubmed.ncbi.nlm.nih.gov",
    "doi.org",  # journal links: keep explicit filter, dataset DOIs are parsed separately.
    "dx.doi.org",
    "biorxiv.org",
    "www.biorxiv.org",
    "arxiv.org",
    "www.arxiv.org",
    "protocols.io",
    "www.protocols.io",
    "wikipedia.org",
    "www.wikipedia.org",
}


def _normalize_domain(value: str) -> str:
    host = value.lower().strip()
    if host.startswith("www."):
        return host[4:]
    return host


def classify_repository(url_or_accession: str) -> tuple[str, int]:
    raw = url_or_accession.strip()
    low = raw.lower()

    if low.startswith("http://") or low.startswith("https://"):
        parsed = urlparse(raw)
        host = _normalize_domain(parsed.netloc)
        if host in {_normalize_domain(d) for d in KNOWN_NON_DATASET_DOMAINS}:
            return "non_dataset_domain", REPOSITORY_TIERS["non_dataset_domain"]
        if "github.com" in host:
            return "github", REPOSITORY_TIERS["github"]
        if "gitlab" in host:
            return "gitlab", REPOSITORY_TIERS["gitlab"]
        if "bitbucket" in host:
            return "bitbucket", REPOSITORY_TIERS["bitbucket"]
        if "zenodo" in host:
            return "zenodo", REPOSITORY_TIERS["zenodo"]
        if "figshare" in host:
            return "figshare", REPOSITORY_TIERS["figshare"]
        if "kaggle" in host:
            return "kaggle", REPOSITORY_TIERS["kaggle"]
        if "dryad" in host:
            return "dryad", REPOSITORY_TIERS["dryad"]
        if "osf.io" in host:
            return "osf", REPOSITORY_TIERS["osf"]
        if host in {"doi.org", "dx.doi.org"}:
            return "doi", REPOSITORY_TIERS["doi"]
        if "nature.com" in host:
            return "nature", REPOSITORY_TIERS["nature"]
        return "unknown", REPOSITORY_TIERS["unknown"]

    if re.fullmatch(r"10\.5281/zenodo\.\d+", low):
        return "zenodo", REPOSITORY_TIERS["zenodo"]
    if re.fullmatch(r"10\.6084/m9\.figshare\.\d+", low):
        return "figshare", REPOSITORY_TIERS["figshare"]
    if re.fullmatch(r"gse\d{3,9}", low):
        return "geo", REPOSITORY_TIERS["geo"]
    if re.fullmatch(r"(?:srp|srs|srr|erp|err|drp|drr)\d{3,10}", low):
        return "sra", REPOSITORY_TIERS["sra"]
    if re.fullmatch(r"e-[a-z]{4}-\d{2,7}", low):
        return "arrayexpress", REPOSITORY_TIERS["arrayexpress"]
    if re.fullmatch(r"prj(?:na|eb|db)\d{3,10}", low):
        return "bioproject", REPOSITORY_TIERS["bioproject"]
    if re.fullmatch(r"[0-9][a-z0-9]{3}", low):
        return "pdb", REPOSITORY_TIERS["pdb"]
    if low.startswith("10."):
        return "doi", REPOSITORY_TIERS["doi"]

    return "unknown", REPOSITORY_TIERS["unknown"]
