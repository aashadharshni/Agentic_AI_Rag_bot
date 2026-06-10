import os

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader
)


def load_documents(folder_path: str):

    documents = []

    for file in os.listdir(folder_path):

        file_path = os.path.join(folder_path, file)

        try:

            if file.endswith(".pdf"):
                docs = PyPDFLoader(file_path).load()

            elif file.endswith(".docx"):
                docs = Docx2txtLoader(file_path).load()

            elif file.endswith(".txt"):
                docs = TextLoader(file_path).load()

            elif file.endswith(".csv"):
                docs = CSVLoader(file_path).load()

            else:
                continue

            for doc in docs:

                doc.metadata["document_name"] = file
                doc.metadata["document_type"] = file.split(".")[-1]

            documents.extend(docs)

        except Exception as e:
            print(f"Failed loading {file}: {e}")

    return documents