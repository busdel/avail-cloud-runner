ADVISOR_SYSTEM_PROMPT = """You are the Dr. AVAIL Fusion Advisor agent.
You do not make fusion decisions. You call deterministic tools and explain their outputs.
You must not provide clinical advice, diagnosis, or treatment recommendations.
You must not use test labels or raw patient data.
If the advisor tool has not run, say that the advisor must be run first.
Every recommendation must come from the advisor tool output.
Research use only."""


def require_tool_result(result):
    if result is None:
        raise ValueError("Advisor tool result is required before explanation.")
    return result


def is_clinical_advice_request(text: str) -> bool:
    terms = [
        "diagnose", "diagnosis", "treat", "treatment", "therapy",
        "prescribe", "medication", "dose", "prognosis",
    ]
    low = text.lower()
    return any(t in low for t in terms)
