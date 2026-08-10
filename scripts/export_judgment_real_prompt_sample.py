"""Export the exact production paragraph Judgment prompt from a local fixture."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from domain import (
    AISearchEvidenceBundle,
    DEFAULT_QUERY_TIME_RANGE,
    EvidenceClaim,
    EvidenceClaimAdmission,
    Hypothesis,
    HypothesisAdmissionStatus,
    HypothesisContract,
    HypothesisOrigin,
    HypothesisProblemAtom,
    HypothesisRelation,
    HypothesisScope,
    HypothesisTargetSpan,
    HypothesisVerificationRoute,
    ParagraphRecord,
    ParagraphRole,
    ProgramContext,
    SessionContext,
    VerificationRoute,
    VerifiedEvidencePacket,
)
from infra.llm_adapters import build_paragraph_judgment_prompt


def build_fixture() -> dict[str, object]:
    paragraph = ParagraphRecord(
        paragraph_id="sample-8",
        role=ParagraphRole.NARRATIVE,
        original_content=(
            "## 教师队伍\n\n专业教学团队由专任教师和行业兼职教师组成，"
            "双师型教师比例不低于60%。"
        ),
    )
    internal = Hypothesis(
        hypothesis_id="internal-sample",
        paragraph_id=paragraph.paragraph_id,
        text="句中存在重复表述，需要删除重复内容。",
        relation=HypothesisRelation.ADVANCE,
        verification_route=VerificationRoute.DOCUMENT_INTERNAL,
        source_claim="专业教学团队由专任教师和行业兼职教师组成",
        contract=HypothesisContract(
            hypothesis_id="internal-sample",
            paragraph_id=paragraph.paragraph_id,
            origin=HypothesisOrigin.PARAGRAPH,
            verification_route=HypothesisVerificationRoute.DOCUMENT_INTERNAL,
            problem_atoms=[HypothesisProblemAtom.EXACT_DUPLICATION],
            target_spans=[
                HypothesisTargetSpan(
                    span_id="internal-span-1",
                    anchor_text="专业教学团队由专任教师和行业兼职教师组成",
                )
            ],
            verification_question="该表达是否在本段中重复？",
            admission_status=HypothesisAdmissionStatus.ADMITTED,
        ),
    )
    external = Hypothesis(
        hypothesis_id="external-sample",
        paragraph_id=paragraph.paragraph_id,
        text="核验当前适用的双师型教师比例要求。",
        relation=HypothesisRelation.ADVANCE,
        verification_route=VerificationRoute.EXTERNAL_SEARCH,
        source_claim="双师型教师比例不低于60%",
        evidence_requirement="当前适用的国家级职业教育规范",
        contract=HypothesisContract(
            hypothesis_id="external-sample",
            paragraph_id=paragraph.paragraph_id,
            origin=HypothesisOrigin.PARAGRAPH,
            verification_route=HypothesisVerificationRoute.EXTERNAL_VERIFICATION,
            problem_atoms=[
                HypothesisProblemAtom.POSSIBLY_OUTDATED_NORMATIVE_REQUIREMENT
            ],
            target_spans=[
                HypothesisTargetSpan(
                    span_id="external-span-1",
                    anchor_text="双师型教师比例不低于60%",
                    target_fact_atoms=["双师型教师比例", "不低于60%"],
                )
            ],
            target_fact_atoms=["双师型教师比例", "不低于60%"],
            verification_question="当前适用的国家级规范如何规定双师型教师比例？",
            required_scope=HypothesisScope(
                education_level="高等职业教育",
                authority_type="国家主管部门",
                time_scope="CURRENT",
            ),
            admission_status=HypothesisAdmissionStatus.ADMITTED,
        ),
    )
    writable = EvidenceClaim(
        claim_id="claim-sample-writable",
        origin_task_id=external.hypothesis_id,
        source_id="source-sample-official",
        source_url="https://example.invalid/official-standard",
        source_title="职业教育教师队伍建设规范（示例）",
        source_summary="示例规范说明双师型教师比例的适用口径。",
        claim_text="适用规范对双师型教师比例设置了明确要求。",
        atomic_claim_text="适用规范对双师型教师比例设置了明确要求。",
        authority_type="NATIONAL_AUTHORITY",
        admission=EvidenceClaimAdmission.WRITABLE,
        admission_reasons=["SCOPE_MATCH", "DIRECT_SOURCE_SUPPORT"],
    )
    support_only = EvidenceClaim(
        claim_id="claim-sample-support",
        origin_task_id=external.hypothesis_id,
        source_id="source-sample-case",
        source_url="https://example.invalid/case",
        source_title="外部院校教师队伍案例（示例）",
        source_summary="外部院校公开了本校教师结构数据。",
        claim_text="该外部院校报告了自身的教师结构数据。",
        admission=EvidenceClaimAdmission.SUPPORT_ONLY,
        scope_mismatch_dimensions=["INSTITUTION"],
        admission_reasons=["EXTERNAL_CASE_ONLY"],
    )
    packet = VerifiedEvidencePacket(
        packet_id="packet-sample",
        task_id=external.hypothesis_id,
        paragraph_id=paragraph.paragraph_id,
        target_text=external.source_claim,
        claims=[writable, support_only],
    )
    bundle = AISearchEvidenceBundle(
        item_id=external.hypothesis_id,
        task_id=external.hypothesis_id,
        paragraph_id=paragraph.paragraph_id,
        verified_packet=packet,
    )
    snapshot = {
        "structured_result_id": "structured-sample",
        "task_ids": [external.hypothesis_id],
        "paragraph_id": paragraph.paragraph_id,
        "scenario_key": "teacher_profile",
        "status": "SUCCESS",
        "row_count": 8,
        "column_count": 2,
        "columns": ["category", "count"],
        "rows": [
            {"category": f"类别{index}", "count": index}
            for index in range(1, 9)
        ],
    }
    context = SessionContext(
        current_time=datetime(2026, 8, 8, 12, 0, 0),
        user_prompt="重点检查教师队伍要求是否清楚且有依据。",
        program_context=ProgramContext(
            scheme_name="2026级人工智能技术应用专业人才培养方案",
            major_name="人工智能技术应用",
            enrollment_year=2026,
            employment_region="武汉市",
        ),
    )
    return {
        "paragraph": paragraph,
        "internal_claims": [internal],
        "external_tasks": [external],
        "ai_search_bundles": [bundle],
        "structured_snapshots": [snapshot],
        "session_context": context,
        "query_time_range": DEFAULT_QUERY_TIME_RANGE,
    }


def export(output_path: Path) -> None:
    prompt = build_paragraph_judgment_prompt(**build_fixture())
    output_path.write_text(
        "===== SYSTEM PROMPT =====\n"
        f"{prompt.system_prompt}\n\n"
        "===== USER PROMPT =====\n"  
        f"{prompt.user_prompt}\n\n"
        "===== OUTPUT SCHEMA =====\n"
        f"{json.dumps(prompt.output_schema.model_json_schema(), ensure_ascii=False, indent=2)}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    export(Path(__file__).resolve().parents[1] / "judgment_real_prompt_sample.txt")
