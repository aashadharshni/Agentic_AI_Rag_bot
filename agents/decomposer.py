import ollama


def decompose_query(query):

    prompt = f"""
Break the query into
logical retrieval subqueries.

Query:
{query}

Return each subquery
on a new line.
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

    content = response["message"]["content"]

    return [
        line.strip()
        for line in content.split("\n")
        if line.strip()
    ]