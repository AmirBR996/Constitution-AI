from typing import TypedDict, Annotated

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.config import get_stream_writer

from retriever import retrieve
from generator import generate_stream

MAX_MEMORY_ITEMS = 3
MAX_MEMORY_CHARS = 500


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    answer: str


def serialize_documents(documents):
    return [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        if hasattr(doc, "page_content")
        else doc
        for doc in documents
    ]


def rag(state: ChatState, config, *, store):
    query = state["messages"][-1].content
    user_id = config["configurable"]["user_id"]

    memories = store.search(("users", user_id), limit=MAX_MEMORY_ITEMS)
    user_memory = "\n".join(str(item.value) for item in memories)[:MAX_MEMORY_CHARS]

    retrieval_result = retrieve(query)
    context = retrieval_result["context"]
    documents = retrieval_result["documents"]

    if user_memory:
        context = f"User Memory:\n{user_memory}\n\nRetrieved Documents:\n{context}"

    writer = get_stream_writer()

    writer({"type": "sources", "documents": serialize_documents(documents)})

    answer_parts = []

    for token in generate_stream(query, context):
        writer({"type": "token", "content": token})
        answer_parts.append(token)

    answer = "".join(answer_parts)

    return {"messages": [AIMessage(content=answer)], "answer": answer}


checkpointer = MemorySaver()
store = InMemoryStore()

builder = StateGraph(ChatState)
builder.add_node("rag", rag)
builder.add_edge(START, "rag")
builder.add_edge("rag", END)

chatbot = builder.compile(checkpointer=checkpointer, store=store)


class RagPipeline:

    def chat_stream(self, message: str, user_id: str, thread_id: str):
        config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
        inputs = {"messages": [HumanMessage(content=message)]}

        for chunk in chatbot.stream(inputs, config=config, stream_mode="custom"):
            yield chunk