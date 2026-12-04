"""Optional LLM explanation layer. The LLM never makes the decision."""
from typing import Any, Dict


def deterministic_explanation(rec: Dict[str, Any]) -> str:
    return (
        f"Recommended strategy: {rec['strategy']}. "
        f"Reliability dispersion: {rec['dispersion']:.3f} "
        f"(threshold {rec['threshold']:.2f}). "
        f"Reason: {rec['reason']} "
        f"Confidence: {rec['confidence']}."
    )


def explain_with_llm(rec: Dict[str, Any], llm=None) -> str:
    if llm is None:
        return deterministic_explanation(rec)
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a constrained scientific writing assistant. Explain the provided advisor output only. Do not provide clinical advice. Do not invent numbers or citations."),
        ("human", "Advisor output:\n{rec}\n\nWrite a concise explanation."),
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"rec": rec})
