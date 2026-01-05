def agent_controller(query):
    if any (word in query.lower() for word in ["pdf", "document", "data", "summarize", "find", "get"]):
        return "search"
    return "direct"