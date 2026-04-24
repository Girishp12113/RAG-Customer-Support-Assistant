# Low-Level Design (LLD)
## Design & Build a RAG-Based Customer Support Assistant

### 1. Module-Level Design

1. **Document Processing Module (`ingest.py`)**:
   - Uses `PyPDFLoader` to parse a specific PDF.
2. **Chunking Module (`ingest.py`)**:
   - Implements `RecursiveCharacterTextSplitter`.
   - Configuration: `chunk_size=1000`, `chunk_overlap=200`.
3. **Embedding & Vector Storage Module (`ingest.py`)**:
   - Embedder: Initializes the embedding model (e.g., `GoogleGenerativeAIEmbeddings`).
   - Vector Store: Connects to a persistent ChromaDB instance (`persist_directory="./chroma_db"`).
4. **Retrieval Module (`retriever.py`)**:
   - Defines a `get_retriever()` function that returns a configured retriever interface from ChromaDB.
   - Setup: `search_type="similarity"`, `search_kwargs={"k": 4}`.
5. **Graph Execution Module (`graph.py`)**:
   - The core orchestrator. Constructs the LangGraph `StateGraph`.
   - Compiles the graph with an in-memory `MemorySaver` checkpointer to allow pausing the graph for HITL.
6. **Query Processing & HITL Module (`app.py` & `graph.py`)**:
   - `app.py`: Streamlit frontend managing session state (chat history, thread_id).
   - `graph.py`: Defines the conditional routing logic, the prompt templates, and the node execution functions.

### 2. Data Structures

**1. State Object for Graph (`State` TypedDict)**
```python
from typing import TypedDict, Annotated, List
import operator

class GraphState(TypedDict):
    query: str
    context: str
    generation: str
    escalation_reason: str
    needs_human: bool
    messages: Annotated[list, operator.add]
```

**2. Document Representation**
- `Document(page_content="...", metadata={"source": "file.pdf", "page": 1})`

### 3. Workflow Design (LangGraph)

**Nodes**:
- `route_query`: Analyzes the input. Sets `needs_human=True` if the query implies frustration or is highly complex.
- `retrieve`: Fetches relevant chunks from Vector DB and populates the `context` state variable.
- `generate`: Uses an LLM with a specific prompt injecting the `context` to generate the `generation` state variable.
- `human_intervention`: A node that acts as a placeholder. The graph pauses *before* executing this node using `interrupt_before=["human_intervention"]`.

**Edges**:
- START -> `route_query`
- `route_query` -> (Conditional Edge) 
    - If `needs_human == True` -> `human_intervention`
    - Else -> `retrieve`
- `retrieve` -> `generate`
- `generate` -> END
- `human_intervention` -> END

### 4. Conditional Routing Logic

The routing node (`route_query`) utilizes an LLM prompt with a structured output schema (e.g., Pydantic model) to enforce the routing decision.
- **Criteria for Escalation**: 
  - The user expresses explicit anger or frustration ("I want to speak to a human", "this is terrible").
  - The query is identified as highly complex or outside the bounds of typical automated support.
- **Answer Generation Criteria**:
  - The query is an informational request or standard support issue.

### 5. HITL Design

- **When escalation is triggered**: The LangGraph engine hits the `interrupt_before=["human_intervention"]` constraint. Execution stops, and the state is persisted to the `MemorySaver` checkpointer via a `thread_id`.
- **What happens after escalation**: The Streamlit UI detects that the graph is in a suspended state. It displays a "Waiting for Human Agent" message to the user.
- **Integration**: On the Agent Dashboard tab in Streamlit, the agent sees the pending thread. They can read the query, type a manual response, and click "Submit". The system calls `graph.update_state()` to inject the human's response as the `generation`, and then `graph.invoke(None)` to resume and finish the graph.

### 6. API / Interface Design

**Streamlit UI**:
- **Sidebar**: Toggle between "User Chat" and "Agent Dashboard".
- **User Chat**: Standard conversational UI (`st.chat_message`, `st.chat_input`).
- **Agent Dashboard**: A table or list of pending threads. When a thread is selected, a text area allows the agent to input the resolution.

### 7. Error Handling
- **Missing Data / Empty Context**: If the retriever returns 0 chunks, the `generate` node explicitly outputs: "I'm sorry, but I don't have enough information in my knowledge base to answer that. Let me connect you to a human agent." and then the state can trigger a secondary escalation.
- **LLM Failure**: Wrap LLM calls in `try/except` blocks with a fallback static response indicating technical difficulties.
