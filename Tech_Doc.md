# Technical Documentation
## RAG-Based Customer Support Assistant

### 1. Introduction
Retrieval-Augmented Generation (RAG) is an architectural pattern that improves the efficacy of Large Language Models (LLMs) by grounding them in external knowledge. Instead of relying solely on the LLM's pre-trained (and potentially outdated or generic) knowledge, a RAG system first retrieves relevant documents from a proprietary database and provides them as context to the LLM. 
This project leverages RAG to build a Customer Support Assistant. This is crucial for businesses as it allows the AI to answer specific questions based on company policies, product manuals, or internal FAQs, drastically reducing the burden on human agents while ensuring accuracy.

### 2. System Architecture Explanation
The architecture relies on LangChain for integration, ChromaDB for vector storage, and LangGraph for workflow orchestration. 
1. **Ingestion**: A PDF is processed, split, and embedded into a local ChromaDB instance.
2. **Orchestration**: When a user submits a query, it enters the LangGraph state machine.
3. **Execution**: The graph dictates whether the query is safe for automated response (triggering Retrieval and LLM Generation) or requires escalation (triggering the Human-in-the-Loop flow).

### 3. Design Decisions
- **Chunk Size (1000 characters)**: Provides enough context for the LLM to understand complete concepts without exceeding context window limits or diluting the semantic meaning of the chunk. An overlap of 200 characters prevents critical information from being split mid-sentence.
- **Embedding Strategy**: Using standard dense embeddings (like HuggingFace or Google GenAI embeddings) provides a good balance between speed and semantic search accuracy. 
- **Prompt Logic**: The `generate` prompt strictly instructs the LLM to *only* use the provided context. If the answer is not in the context, it must state that it cannot answer. This minimizes hallucinations.

### 4. Workflow Explanation
The system uses LangGraph to model the process as a Directed Acyclic Graph (DAG). 
- **Nodes** are Python functions that receive the current state, perform an action (e.g., call an LLM), and return state updates.
- **State Transitions** are governed by regular edges (A -> B) and conditional edges (A -> B or C based on logic).
- **Checkpointer**: A `MemorySaver` object saves the state of the graph at every step based on a `thread_id`. This allows the application to be asynchronous and pause for human intervention.

### 5. Conditional Logic
Intent detection is handled by the first node in the graph. An LLM analyzes the query and outputs a JSON or structured object indicating if escalation is needed. 
- Example Prompt: "You are a triage agent. If the user is angry, asks for a human, or asks a highly complex technical question, output ESCALATE. Otherwise output RAG."

### 6. HITL Implementation
Human-in-the-Loop is critical because AI is not infallible. 
- **Benefits**: Ensures high customer satisfaction when the AI fails, provides a safety net for complex issues, and builds a dataset of human-resolved queries for future fine-tuning.
- **Limitations**: Introduces latency. If the system escalates too often, it defeats the purpose of automation.

### 7. Challenges & Trade-offs
- **Retrieval Accuracy vs. Speed**: Increasing the number of retrieved chunks (k value) improves the chance of finding the right answer but increases LLM processing time and costs.
- **Chunk Size vs. Context Quality**: Larger chunks provide more context but can dilute the relevance score during similarity search.

### 8. Testing Strategy
- **Sample Queries**:
  - *Standard*: "What is the return policy?" (Should return a RAG answer).
  - *Escalation*: "Your service is terrible, I demand to speak to a manager right now!" (Should pause the graph and wait for a human).
  - *Out of Scope*: "What is the capital of France?" (Should politely decline to answer based on the prompt instructions).

### 9. Future Enhancements
- **Multi-Document Support**: Expand the loader to handle directories of PDFs and URLs.
- **Vector DB Migration**: Move from local ChromaDB to Pinecone or Qdrant for cloud scalability.
- **Memory**: Implement conversational memory so the bot remembers previous messages in the same session.
