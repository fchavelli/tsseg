# SPDX-License-Identifier: AGPL-3.0-only
"""``CITATION.cff`` and ``.zenodo.json`` describe the same software.

Zenodo reads ``.zenodo.json`` and then ignores ``CITATION.cff``, which GitHub
shows: a correction made in one file only would give two different citations.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = pytest.importorskip("tomli")

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "CITATION.cff").is_file():
    pytest.skip("CITATION.cff not found (not a checkout)", allow_module_level=True)

CITATION = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
ZENODO = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
    "project"
]


def test_citation_names_the_last_release():
    release, _, development = PROJECT["version"].partition(".dev")
    if development:
        # Between two releases, the citation keeps the one already published.
        numbers = [
            tuple(int(part) for part in version.split("."))
            for version in (CITATION["version"], release)
        ]
        assert numbers[0] < numbers[1]
    else:
        assert CITATION["version"] == release


def test_citation_matches_the_package():
    assert CITATION["license"] == PROJECT["license"]["text"]
    assert CITATION["repository-code"] == PROJECT["urls"]["Repository"]
    assert CITATION["url"] == PROJECT["urls"]["Documentation"]


def test_zenodo_matches_the_citation():
    assert ZENODO["title"] == CITATION["title"]
    assert ZENODO["description"] == CITATION["abstract"]
    assert ZENODO["license"] == CITATION["license"]
    assert ZENODO["keywords"] == CITATION["keywords"]
    assert ZENODO["creators"] == [
        {
            "name": f"{author['family-names']}, {author['given-names']}",
            **{
                # The citation file gives an ORCID as a URL, Zenodo as the number.
                key: author[key].removeprefix("https://orcid.org/")
                for key in ("affiliation", "orcid")
                if key in author
            },
        }
        for author in CITATION["authors"]
    ]


def test_zenodo_links_the_paper_and_the_documentation():
    links = {
        link["relation"]: link["identifier"] for link in ZENODO["related_identifiers"]
    }
    assert links == {
        "isDescribedBy": CITATION["preferred-citation"]["doi"],
        "isDocumentedBy": CITATION["url"],
    }


def test_zenodo_leaves_the_version_to_the_release():
    # Zenodo takes it from the tag, and its schema refuses unknown fields.
    assert ZENODO["upload_type"] == "software"
    assert set(ZENODO) == {
        "upload_type",
        "access_right",
        "title",
        "description",
        "license",
        "creators",
        "keywords",
        "related_identifiers",
    }
