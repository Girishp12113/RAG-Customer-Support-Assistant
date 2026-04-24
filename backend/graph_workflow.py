from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from backend.document_processor import get_retriever


class GraphState(TypedDict):
    query: str
    context: str
    generation: str
    escalate: bool


def create_workflow(llm):
    retriever = get_retriever()

    # ------------------------------------------------------------------
    # Node 1: Route Query – decides if escalation is needed
    # ------------------------------------------------------------------
    def route_query(state: GraphState):
        query = state["query"]

        routing_prompt = (
            "You are a customer support triage agent.\n"
            "Determine if the following query requires human escalation.\n"
            "Escalate if the user is angry, frustrated, uses abusive language,\n"
            "explicitly asks for a human or manager, or asks a highly technical/\n"
            "complex question outside normal support boundaries.\n"
            "Return exactly one word: ESCALATE or NORMAL.\n\n"
            "Query: {query}\n\n"
            "Classification:"
        )

        from langchain_core.prompts import PromptTemplate
        prompt = PromptTemplate(template=routing_prompt, input_variables=["query"])
        chain = prompt | llm
        result = chain.invoke({"query": query}).content.strip().upper()

        if "ESCALATE" in result:
            return {"escalate": True}
        return {"escalate": False}

    # ------------------------------------------------------------------
    # Node 2: Retrieve relevant context from ChromaDB
    # ------------------------------------------------------------------
    def retrieve_context(state: GraphState):
        query = state["query"]
        if retriever:
            docs = retriever.invoke(query)
            context = "\n\n".join([doc.page_content for doc in docs])
        else:
            context = ""
        return {"context": context}

    # ------------------------------------------------------------------
    # Node 3: Generate answer using retrieved context
    # ------------------------------------------------------------------
    def generate_answer(state: GraphState):
        query = state["query"]
        context = state["context"]

        answer_prompt = (
            "You are an ACME Corp Customer Support Assistant.\n"
            "Use ONLY the following retrieved context to answer the question.\n"
            "If the answer is not in the context, say you don't have that information\n"
            "and that a human agent can assist. Do not make up answers.\n"
            "Keep the response concise and helpful.\n\n"
            "Context:\n{context}\n\n"
            "Question: {query}\n\n"
            "Answer:"
        )

        from langchain_core.prompts import PromptTemplate
        prompt = PromptTemplate(template=answer_prompt, input_variables=["context", "query"])
        chain = prompt | llm
        result = chain.invoke({"context": context, "query": query})
        return {"generation": result.content}

    # ------------------------------------------------------------------
    # Node 4: Human escalation placeholder
    # ------------------------------------------------------------------
    def human_escalation(state: GraphState):
        # Graph is interrupted BEFORE this node executes.
        # When the Streamlit agent resumes it, the generation is
        # already injected into state via update_state().
        return state

    # ------------------------------------------------------------------
    # Conditional edge function
    # ------------------------------------------------------------------
    def routing_decision(state: GraphState) -> Literal["retrieve_context", "human_escalation"]:
        if state.get("escalate"):
            return "human_escalation"
        return "retrieve_context"

    # ------------------------------------------------------------------
    # Build the StateGraph
    # ------------------------------------------------------------------
    workflow = StateGraph(GraphState)

    workflow.add_node("route_query", route_query)
    workflow.add_node("retrieve_context", retrieve_context)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("human_escalation", human_escalation)

    workflow.set_entry_point("route_query")

    workflow.add_conditional_edges(
        "route_query",
        routing_decision,
        {
            "retrieve_context": "retrieve_context",
            "human_escalation": "human_escalation",
        },
    )
    workflow.add_edge("retrieve_context", "generate_answer")
    workflow.add_edge("generate_answer", END)
    workflow.add_edge("human_escalation", END)

    # Compile with memory checkpointer – required for HITL interrupt
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory, interrupt_before=["human_escalation"])

    return app
