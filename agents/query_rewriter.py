import ollama


def rewrite_query(query):

    prompt = f"""
Rewrite the following query
for semantic retrieval.

Query:
{query}

Return only the rewritten query.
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

    return response["message"]["content"]