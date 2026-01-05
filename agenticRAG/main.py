from chunker import split_text
from controller import agent_controller
from embeddings import get_retriever, get_vectorstore
from loader import load_docs
from langchain_ollama import ChatOllama


ChatOllama(model="gpt-oss:120b-cloud", temperature=0.0)


def rag_answer(query):
    action = agent_controller(query)
    if action == "search":
        print(f"🕵️ Agent decided to SEARCH document for: '{query}'")
        results = retriever.invoke(query)
        context = "\n".join([r.page_content for r in results])
        final_prompt = f"Use this context:\n{context}\n\nAnswer:\n{query}"
    else:
        print(f"🤖 Agent decided to answer DIRECTLY: '{query}'")
        final_prompt = query

    response = model.invoke(final_prompt)
    return response


def main():
    query = input("🤖 Please ask me a question: ")
    print(rag_answer(query))


if __name__ == "__main__":
    docs = load_docs("./data")
    print("PDF Pages Loaded:", len(docs))
    chunks = split_text(docs, 1000, 100)
    print("Chunks Created:", len(chunks))
    texts = [c.page_content for c in chunks]
    db = get_vectorstore()
    db.add_texts(texts)
    retriever = get_retriever()
    model = ChatOllama()
    main()
