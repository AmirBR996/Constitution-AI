from retriever import retrieve
from generator import generate


class RagPipeline:
    def invoke(self, query: str) -> dict:

        retrieval_result = retrieve(query)

        context = retrieval_result["context"]
        documents = retrieval_result["documents"]

        answer = generate(query, context)

        return {
            "query": query,
            "context": context,
            "documents": documents,
            "answer": answer,
        }