from langchain_text_splitters import RecursiveCharacterTextSplitter

def create_chunks(
    documents,
    chunk_size=500,
    chunk_overlap=50
):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = splitter.split_documents(documents)

    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"chunk_{idx}"

    return chunks