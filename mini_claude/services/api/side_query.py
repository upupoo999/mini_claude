"""Side-query factory — builds a lightweight API caller for semantic memory recall.

Works with both Anthropic and OpenAI-compatible backends."""

from __future__ import annotations


def build_side_query(*, anthropic_client=None, openai_client=None, model: str):
    """Return an async callable (system, user_message) → str for memory recall.

    Returns None if neither client is available.
    """
    if anthropic_client:
        client = anthropic_client
        async def _sq(system: str, user_message: str) -> str:
            resp = await client.messages.create(
                model=model, max_tokens=256, system=system,
                messages=[{"role": "user", "content": user_message}],
            )
            return "".join(b.text for b in resp.content if b.type == "text")
        return _sq

    if openai_client:
        client = openai_client
        async def _sq(system: str, user_message: str) -> str:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_message},
                ],
            )
            return resp.choices[0].message.content or "" if resp.choices else ""
        return _sq

    return None
