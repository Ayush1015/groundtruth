"""State passed between graph nodes.

Plain dicts rather than dataclasses, so a run can be checkpointed or logged as
JSON without a custom serialiser.
"""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict


class PipelineState(TypedDict, total=False):
    jd_text: str
    jd_title: str
    requirements: List[Dict[str, Any]]
    retrieval: Dict[str, List[Dict[str, Any]]]
    drafts: List[Dict[str, Any]]
    skipped: List[str]
    accepted: List[Dict[str, Any]]
    refused: List[Dict[str, Any]]
    trace: List[str]
    stats: Dict[str, Any]
