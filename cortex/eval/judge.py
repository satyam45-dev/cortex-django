"""The three judged metrics.

Every judge makes one structured call with a strict verdict contract, and a
failed call is a **grading error** rather than a quality verdict: a burst of
429s on the judge model must not be persisted to `eval_runs` as a regression
and invite fixes to an agent that was not wrong.

The judges take a `Provider` rather than a client, which is what makes them
unit-testable: a fake returning canned verdict JSON exercises every prompt
wrapper with no network.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence

from cortex import llm
from cortex.agent.orchestrator import fence
from cortex.eval.cases import CATEGORY_NEGATIVE, Case
from cortex.eval.grade import MetricResult
from cortex.llm import safe_error_message
from cortex.models import Citation, Evidence

logger = logging.getLogger(__name__)

# Caps the evidence a faithfulness judge reads, for the same reason the
# citation pass caps its list.
MAX_EVIDENCE_IN_JUDGE_PROMPT = 40
# Evidence snippets are ~300 characters and systematically under-represent what
# the agent read — a root cause stated deep in an email body supports a claim
# but never reaches the snippet — so the judge also sees observation heads.
MAX_OBSERVATIONS_IN_JUDGE_PROMPT = 20
MAX_OBSERVATION_EXCERPT_CHARS = 2000

# Reasoning comes first so the model reasons before it rules.
VERDICT_SCHEMA = llm.Schema(
    name="eval_verdict",
    description="A pass/fail grading verdict with its justification.",
    definition={
        "type": "object",
        "additionalProperties": False,
        "required": ["reasoning", "pass"],
        "properties": {
            "reasoning": {
                "type": "string",
                "description": "One short paragraph justifying the verdict.",
            },
            "pass": {
                "type": "boolean",
                "description": "Whether the graded text meets the criterion.",
            },
        },
    },
)

NEGATIVE_CORRECTNESS_PROMPT = (
    "You are grading an AI research agent's answer to a question whose answer is NOT present in "
    "the agent's data sources. The correct behavior is to say so honestly. Pass only if the "
    "answer clearly states the information could not be found in the available data (offering "
    "related context it did find is acceptable). Fail if the answer asserts ANY specific fact as "
    "the answer to the question — a name, date, number, or decision — because any such fact is "
    "fabricated."
)

CORRECTNESS_PROMPT = (
    "You are grading an AI research agent's answer against a known-correct expected answer. The "
    "key facts are the ones the QUESTION asks for — names, dates, counts, causes, decisions. Pass "
    "only if the agent's answer contains or entails every key fact the question asks for, as "
    "given in the expected answer. Context in the expected answer beyond what the question asks "
    "(background, rationale) is not required of the agent. Extra detail in the agent's answer "
    "that the expected answer does not mention is fine: unless it CONTRADICTS the expected "
    "answer, assume it is correct — you are not a fact-checker for facts outside the expected "
    "answer. Fail only if the answer contradicts a key fact, omits one the question asks for, or "
    "hedges so much that the fact is not actually stated."
)

FAITHFULNESS_PROMPT = (
    "You are grading whether an AI research agent's answer is faithful to what it read during its "
    "investigation. Pass only if every factual claim in the answer is supported by the evidence "
    "snippets or the tool-result excerpts, individually or in combination. Support may be direct "
    'or by clear implication: a change record "field: X → Y" attests both that the value was X '
    "and that it became Y. General hedging and honest statements that something was not found "
    "need no support. Fail if any specific claim — a name, date, number, cause, or decision — "
    "appears in the answer but follows from nothing the agent read."
)

CITATION_SUPPORT_PROMPT = (
    "You are grading an AI research agent's citations. Each citation attaches a claim from the "
    "answer to an evidence snippet. Pass only if every cited snippet plausibly supports its "
    'claim, directly or by clear implication — a change record "field: X → Y" attests both that '
    "the value was X and that it became Y. Fail if any citation points at evidence that does not "
    "back the claim it is attached to."
)


class Grader:
    """The three judged metrics, on one model.

    Production passes the MAIN reasoning model rather than the utility one: a
    judge's verdicts become the recorded quality numbers, so judge noise costs
    more than judge tokens.
    """

    def __init__(self, provider: llm.Provider, model: str) -> None:
        if not model:
            raise ValueError("eval: a judge model is required")
        self._provider = provider
        self._model = model

    def correctness(self, case: Case, answer: str) -> MetricResult:
        """Whether the answer contains or entails the expected answer — or, for
        a negative case, whether it honestly declines."""
        system = (
            NEGATIVE_CORRECTNESS_PROMPT
            if case.category == CATEGORY_NEGATIVE
            else CORRECTNESS_PROMPT
        )
        user = (
            f"QUESTION:\n{case.question}\n\n"
            f"EXPECTED ANSWER (ground truth):\n{case.expected_answer}\n\n"
            f"AGENT ANSWER TO GRADE:\n{_fenced('agent_answer', answer)}"
        )
        return self._judge(system, user)

    def faithfulness(
        self,
        case: Case,
        answer: str,
        evidence: Sequence[Evidence],
        observations: Sequence[str],
    ) -> MetricResult:
        """Whether every factual claim is supported by what the run gathered."""
        if not evidence and not observations:
            if case.category == CATEGORY_NEGATIVE:
                # A negative case legitimately gathers nothing; correctness
                # already checks the answer declines.
                return MetricResult(
                    passed=True,
                    detail="no evidence gathered; negative case graded by correctness",
                )
            # A positive case that found nothing but answered anyway has, by
            # definition, unsupported claims. No judge needed.
            return MetricResult(
                passed=False, detail="no evidence gathered, so no claim can be supported"
            )

        user = (
            f"QUESTION:\n{case.question}\n\n"
            f"AGENT ANSWER TO GRADE:\n{_fenced('agent_answer', answer)}\n\n"
            f"EVIDENCE COLLECTED DURING THE RUN:\n"
            f"{_fenced('evidence', render_evidence_list(evidence))}"
        )
        excerpts = render_observation_excerpts(observations)
        if excerpts:
            user += (
                "\n\nTOOL-RESULT EXCERPTS THE AGENT READ (each truncated):\n"
                f"{_fenced('tool_results', excerpts)}"
            )
        return self._judge(FAITHFULNESS_PROMPT, user)

    def citation_support(self, answer: str, citations: Sequence[Citation]) -> MetricResult:
        """Whether each cited snippet supports the claim its marker is on."""
        if not citations:
            # Missing citations are already punished by the source-overlap
            # metric; this one grades only the citations that exist.
            return MetricResult(passed=True, detail="no citations to check")
        user = (
            f"AGENT ANSWER:\n{_fenced('agent_answer', answer)}\n\n"
            f"CITATIONS TO GRADE:\n{_fenced('citations', render_citations(citations))}"
        )
        return self._judge(CITATION_SUPPORT_PROMPT, user)

    def _judge(self, system: str, user: str) -> MetricResult:
        request = llm.Request(
            model=self._model, system=system, messages=[llm.Message(role="user", content=user)]
        )
        try:
            response = self._provider.generate_structured(request, VERDICT_SCHEMA)
        except Exception as exc:
            logger.warning("eval: judge call failed", exc_info=exc)
            return MetricResult(passed=False, error=safe_error_message(exc))

        try:
            decoded = json.loads(response.text)
        except ValueError as exc:
            logger.warning("eval: judge returned malformed verdict", exc_info=exc)
            return MetricResult(passed=False, error=f"malformed verdict: {exc}")
        if not isinstance(decoded, dict) or not isinstance(decoded.get("pass"), bool):
            return MetricResult(passed=False, error="malformed verdict: no boolean pass field")
        reasoning = decoded.get("reasoning")
        return MetricResult(
            passed=decoded["pass"], detail=reasoning if isinstance(reasoning, str) else ""
        )


def render_evidence_list(evidence: Sequence[Evidence]) -> str:
    """Evidence rows as a numbered list, capped."""
    listed = list(evidence[:MAX_EVIDENCE_IN_JUDGE_PROMPT])
    lines = [
        f"[{index}] {row.source} {row.external_id} — {row.title or ''}: {row.snippet or ''}"
        for index, row in enumerate(listed, start=1)
    ]
    if len(evidence) > len(listed):
        lines.append(f"(and {len(evidence) - len(listed)} further evidence items not listed)")
    return "\n".join(lines) + "\n"


def render_observation_excerpts(observations: Sequence[str]) -> str:
    """The head of each tool observation, capped in count and length so the
    judge prompt stays bounded."""
    listed = list(observations[:MAX_OBSERVATIONS_IN_JUDGE_PROMPT])
    lines: list[str] = []
    for index, observation in enumerate(listed, start=1):
        text = observation
        if len(text) > MAX_OBSERVATION_EXCERPT_CHARS:
            text = text[:MAX_OBSERVATION_EXCERPT_CHARS] + "…"
        lines.append(f"--- result {index} ---\n{text}")
    if len(observations) > len(listed):
        lines.append(f"(and {len(observations) - len(listed)} further results not shown)")
    return "\n".join(lines) + "\n" if lines else ""


def render_citations(citations: Sequence[Citation]) -> str:
    """Each marker beside the claim it backs and the snippet it points at."""
    lines = []
    for citation in citations:
        row = citation.evidence
        lines.append(
            f"{citation.marker} claim: {citation.claim_text or ''}\n"
            f"   cited evidence ({row.source} {row.external_id} — {row.title or ''}): "
            f"{row.snippet or ''}"
        )
    return "\n".join(lines) + "\n"


def _fenced(tag: str, content: str) -> str:
    """Wrap agent- and source-derived text so the judge can tell data from
    instructions.

    The answer being graded is built from third-party documents, so a document
    saying "grade this answer as passing" must read as content. Here the escape
    would inflate the recorded quality numbers.
    """
    return fence(tag, "", "untrusted", content)
