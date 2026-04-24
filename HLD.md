# High-Level Design (HLD)
## Design & Build a RAG-Based Customer Support Assistant

### 1. System Overview
**Problem Definition**
Customer support teams are frequently overwhelmed by repetitive queries that can be answered by consulting product documentation or FAQs. A purely generative AI assistant might hallucinate answers without access to specific organizational knowledge. 

**Scope of the System**
This system introduces a Retrieval-Augmented Generation (RAG) assistant that grounds its answers in a provided PDF knowledge base. To ensure high-quality support and handle edge cases, the system uses a stateful Graph workflow (LangGraph) equipped with Human-in-the-Loop (HITL) capability. If the bot detects a complex query, lacks sufficient retrieved context, or explicitly identifies a frustrated user, it suspends execution and escalates the ticket to a human agent before responding.

### 2. Architecture Diagram 
*(Conceptual Flow)*

```mermaid
graph TD
    UI[Streamlit Web UI] -->|User Query| Router[LangGraph: Intent Router Node]
    Router -->|RAG Path| Retriever[Retriever Node]
    Retriever -->|Query| VectorDB[(ChromaDB)]
    VectorDB -->|Chunks| Retriever
    Retriever --> Generator[LLM Generator Node]
    Generator -->|Evaluate Confidence| Confidence{Confident?}
    
    Confidence -->|Yes| Output[Send Response to User]
    Confidence -->|No| Escalation[Escalation Node]
    Router -->|Complex / Frustrated| Escalation
    
    Escalation -->|Interrupt Graph| AgentDashboard[Human Agent Dashboard]
    AgentDashboard -->|Manual Input| Resume[Resume Graph]
    Resume --> Output
    
    subgraph Offline Ingestion
        PDF[PDF Documents] --> Loader[Document Loader]
        Loader --> Splitter[Text Splitter]
        Splitter --> Embedder[Embedding Model]
        Embedder --> VectorDB
    end
```

### 3. Component Description

1. **Document Loader**: Utilizes LangChain's `PyPDFLoader` to ingest the PDF knowledge base.
2. **Chunking Strategy**: Uses `RecursiveCharacterTextSplitter` with overlapping chunks (e.g., chunk size 1000, overlap 200) to maintain context across paragraphs.
3. **Embedding Model**: Fast, dense vector embeddings using `SentenceTransformers` (e.g., `all-MiniLM-L6-v2`) or provider-specific embeddings (e.g., Google GenAI embeddings) to map text to semantic vectors.
4. **Vector Store**: `ChromaDB` running locally to store and query the vector embeddings efficiently.
5. **Retriever**: Performs similarity search (k=3 or k=4) on ChromaDB to fetch chunks most semantically relevant to the user's query.
6. **LLM**: The core reasoning engine (e.g., Google Gemini / OpenAI gpt-4o-mini), used for evaluating intent, synthesizing retrieved chunks, and generating the final response.
7. **Graph Workflow Engine**: `LangGraph` orchestrates the system as a state machine. It manages the flow between routing, retrieving, generating, and escalating.
8. **Routing Layer**: A conditional edge in LangGraph that uses the LLM to classify intent (e.g., `routine`, `complex`, `escalate`).
9. **HITL Module**: Uses LangGraph's `interrupt_before` functionality to halt execution when escalation is required, saving the graph state until a human agent provides a response.

### 4. Data Flow
1. **Ingestion**: PDF -> Text -> Chunks -> Embeddings -> ChromaDB.
2. **Query Lifecycle**:
   - User inputs query in Streamlit UI.
   - Query is added to the LangGraph state.
   - Node 1 evaluates intent. If escalated, the graph suspends.
   - If not escalated, Node 2 fetches relevant chunks from ChromaDB.
   - Node 3 feeds chunks and query to LLM to generate an answer.
   - Answer is returned to the user.
   - If suspended, a human agent inputs an answer via the dashboard, the graph resumes, and the human answer is sent to the user.

### 5. Technology Choices
- **ChromaDB**: Chosen for its seamless integration with LangChain, ease of local setup (no external dependencies like Docker required for basic usage), and speed for small-to-medium datasets.
- **LangGraph**: Essential for the HITL requirement. Standard LangChain chains run end-to-end and cannot easily pause state to wait for asynchronous human input. LangGraph's stateful nature makes this trivial.
- **Streamlit**: Allows rapid development of both a chat interface for the user and a dashboard interface for the support agent in a single application.
- **LLM**: Google Gemini / OpenAI (depending on active keys) for strong instruction-following capabilities.

### 6. Scalability Considerations
- **Handling Large Documents**: As the knowledge base grows, the chunking strategy might need hierarchical processing. ChromaDB can scale to millions of embeddings, but might need to be migrated to a persistent client/server mode or cloud vector DB (like Pinecone) if latency increases.
- **Increasing Query Load**: The Streamlit UI and local ChromaDB are not suited for heavy concurrent production traffic. In a real-world scenario, the LangGraph backend would be deployed via `LangServe` or FastAPI, and ChromaDB would run on a dedicated server.
- **Latency Concerns**: Semantic search is fast, but LLM generation is the bottleneck. Streaming responses (tokens) to the UI can improve perceived latency.
