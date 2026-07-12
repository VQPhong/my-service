from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel


class ProposalUpsertDto(BaseModel):
    ssms_id: int
    title: str
    goal: str
    current_process: str
    expected_process: str
    user_explanation: str = ""
    department: str
    priority: str


class SimilarProposal(BaseModel):
    ssms_id: int
    title: str
    score: float


class ProposalAnalysis(BaseModel):
    missing_requirements: list[str]
    rewritten_requirement: str


class ProposalUpsertResponse(BaseModel):
    proposal_id: UUID
    version_num: int
    similar_proposals: list[SimilarProposal]
    analysis: ProposalAnalysis


class ProposalResult(BaseModel):
    proposal_id: UUID
    score: float
    ssms_id: int
    version_num: int
    title: str
    goal: str
    current_process: str
    expected_process: str
    department: str
    status: str


class ProposalSearchResponse(BaseModel):
    results: list[ProposalResult]
