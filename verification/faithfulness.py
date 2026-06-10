import ollama


def verify_answer(
    answer,
    context
):

    prompt = f"""
You are an answer verifier.

Context:
{context}

Answer:
{answer}

Check whether every claim
is supported by context.

Return:

SUPPORTED

or

UNSUPPORTED
"""

    response = ollama.chat(
        model="llama3.2:1b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    result = response[
        "message"
    ]["content"]

    return result