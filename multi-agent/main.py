from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_community.tools.ddg_search import DuckDuckGoSearchRun

class AgentState(TypedDict):
    topic: str
    research_data: List[str]
    blog_post: str

def researcher_node(state: AgentState):
    topic = state["topic"]
    print("Researching topic:", topic)

    search = DuckDuckGoSearchRun()

    try:
        results = search.run(topic)
    except Exception as e:
        results = f"Could not find data: {e}"
    
    print("Research Complete")

    return {"research_data": state.get("research_data", []) + [results]}

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

def writer_node(state: AgentState):
    print("Writing is drafting the post...")

    topic = state["topic"]
    data = state["research_data"][-1] if state["research_data"] else ""
    llm = ChatOllama(model="qwen3-vl:235b-cloud", temperature=0.7)

    prompt = ChatPromptTemplate.from_template(
        """
        You are a tech blog writer.
        Write a short, engaging blog post about "{topic}"
        based ONLY on the following research data:
        {data}
        Return just the blog post content.
        """
    )
    chain = prompt | llm
    response = chain.invoke({"topic": topic, "data": data})
    print("Writing Complete")
    return {"blog_post": response.content}

workflow = StateGraph(AgentState)

workflow.add_node("Researcher", researcher_node)
workflow.add_node("Writer", writer_node)

# Flow: Start -> Researcher -> Writer -> END
workflow.set_entry_point("Researcher")
workflow.add_edge("Researcher", "Writer")
workflow.add_edge("Writer", END)

app = workflow.compile()

if __name__ == "__main__":
    print("Starting the Multi-Agent System...\n")
    
    inputs: AgentState = {
        "topic": "The future of AI Agents",
        "research_data": [],
        "blog_post": "",
    }
    
    result = app.invoke(inputs)
    
    print("\n---------------- FINAL OUTPUT ----------------\n")
    print(result["blog_post"])