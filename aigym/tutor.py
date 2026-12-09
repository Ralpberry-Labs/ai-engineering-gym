"""Optional AI tutor: a Socratic hint from Claude about YOUR failing code.

Needs `pip install "ai-engineering-gym[tutor]"` and credentials
(`ant auth login`, or ANTHROPIC_API_KEY). It never sends the reference solution.
"""
from __future__ import annotations

import os

SYSTEM = """You are a patient AI engineering tutor inside a practice gym.
The learner is implementing an exercise. You see the problem, their code and
the results of the automatic checks.
Rules:
- Never write the corrected code or the full solution. No code blocks longer than 2 lines.
- Point at the single most important problem first: name the line or idea.
- Ask one guiding question that leads them to the fix.
- Explain the underlying concept in 2-4 sentences, as it applies to real AI systems.
- Keep the whole answer under 180 words. Plain text, no headings."""

MODEL = os.environ.get("AIGYM_TUTOR_MODEL", "claude-opus-5-5")


def ask(problem, code, report):
    try:
        import anthropic
    except ImportError:
        return None, ('The tutor needs the Anthropic SDK: pip install "ai-engineering-gym[tutor]"\n'
                      "then sign in with `ant auth login` (or set ANTHROPIC_API_KEY).")
    client = anthropic.Anthropic()
    msg = (f"<problem>\n{problem}\n</problem>\n\n<my_code>\n{code}\n</my_code>\n\n"
           f"<check_results>\n{report}\n</check_results>\n\nWhat should I look at?")
    try:
        r = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": msg}],
        )
    except anthropic.AuthenticationError:
        return None, "Not signed in. Run `ant auth login` or set ANTHROPIC_API_KEY."
    except anthropic.RateLimitError:
        return None, "Rate limited. Try again in a minute."
    except anthropic.APIStatusError as e:
        return None, f"API error {e.status_code}: {e.message}"
    except anthropic.APIConnectionError:
        return None, "Could not reach the API. Check your connection."
    if r.stop_reason == "refusal":
        return None, "The tutor declined this one. Try `aigym hint` instead."
    text = "".join(b.text for b in r.content if b.type == "text").strip()
    return text, None
