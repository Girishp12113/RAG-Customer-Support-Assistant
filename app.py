import streamlit as st
import os
import uuid
from langchain_groq import ChatGroq
from backend.graph_workflow import create_workflow

st.set_page_config(
    page_title="RAG Support Assistant",
    page_icon="🤖",
    layout="wide",
)

# ──────────────────────────────────────────────
# Session state initialisation
# ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "workflow_app" not in st.session_state:
    st.session_state.workflow_app = None
if "api_key_set" not in st.session_state:
    st.session_state.api_key_set = False

# ──────────────────────────────────────────────
# Auto-Initialize System
# ──────────────────────────────────────────────
from dotenv import load_dotenv
load_dotenv()

api_key = os.environ.get("GROQ_API_KEY")

if api_key and not st.session_state.api_key_set:
    with st.spinner("Auto-initializing LLM and Graph..."):
        try:
            llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
            st.session_state.workflow_app = create_workflow(llm)
            st.session_state.api_key_set = True
        except Exception as e:
            st.error(f"Failed to auto-initialize: {e}")

# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")


    if st.session_state.api_key_set:
        st.success("System is online ✅")

    st.divider()
    if st.button("🔄 New Conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

    st.divider()
    st.markdown("**Thread ID:**")
    st.code(st.session_state.thread_id[:16] + "…", language=None)

# ──────────────────────────────────────────────
# Main tabs
# ──────────────────────────────────────────────
tab_chat, tab_agent = st.tabs(["💬 User Chat", "👨‍💻 Agent Dashboard"])

# ══════════════════════════════════════════════
# TAB 1 – USER CHAT
# ══════════════════════════════════════════════
with tab_chat:
    st.header("🤖 ACME Corp Support Assistant")
    st.caption("Powered by RAG + LangGraph + Gemini")

    # Render existing chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    user_input = st.chat_input("Ask a support question…")

    if user_input:
        if not st.session_state.api_key_set or st.session_state.workflow_app is None:
            st.warning("⚠️ Please initialize the system using your API key in the sidebar first.")
        else:
            # Display user message immediately
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            config = {"configurable": {"thread_id": st.session_state.thread_id}}

            # Check if an escalation is already pending for this thread
            current_state = st.session_state.workflow_app.get_state(config)
            if current_state.next and "human_escalation" in current_state.next:
                response = "⚠️ Your previous request is awaiting a human agent. Please check back shortly."
                st.session_state.messages.append({"role": "assistant", "content": response})
                with st.chat_message("assistant"):
                    st.markdown(response)
            else:
                with st.spinner("Thinking…"):
                    initial_state = {
                        "query": user_input,
                        "context": "",
                        "generation": "",
                        "escalate": False,
                    }
                    try:
                        # Run graph (it stops automatically before human_escalation if needed)
                        list(st.session_state.workflow_app.stream(initial_state, config))

                        # Inspect resulting state
                        final_state = st.session_state.workflow_app.get_state(config)

                        if final_state.next and "human_escalation" in final_state.next:
                            # Interrupted – waiting for human
                            response = (
                                "⚠️ This query has been **escalated to a human agent**.\n\n"
                                "Please wait while a support specialist reviews your request. "
                                "You can track the status in the **Agent Dashboard** tab."
                            )
                        else:
                            generation = final_state.values.get("generation", "")
                            response = generation if generation else "I'm sorry, I couldn't generate a response. Please try again."

                    except Exception as e:
                        response = f"❌ An error occurred: {e}"

                st.session_state.messages.append({"role": "assistant", "content": response})
                with st.chat_message("assistant"):
                    st.markdown(response)

# ══════════════════════════════════════════════
# TAB 2 – HUMAN AGENT DASHBOARD
# ══════════════════════════════════════════════
with tab_agent:
    st.header("👨‍💻 Human-in-the-Loop Dashboard")

    if not st.session_state.api_key_set or st.session_state.workflow_app is None:
        st.info("🔒 System offline. Please initialize in the sidebar.")
    else:
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        current_state = st.session_state.workflow_app.get_state(config)

        if current_state.next and "human_escalation" in current_state.next:
            st.error("🚨 **1 ticket pending human resolution**")
            st.divider()

            state_values = current_state.values
            user_query   = state_values.get("query", "N/A")
            context_used = state_values.get("context", "No context retrieved.")

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📋 Ticket Details")
                st.markdown(f"**User Query:** {user_query}")
            with col2:
                st.subheader("📚 Retrieved Context")
                with st.expander("Show retrieved chunks"):
                    st.text(context_used if context_used else "—")

            st.divider()
            st.subheader("✍️ Write Your Response")
            agent_response = st.text_area(
                "Type the resolution for the customer:",
                height=150,
                placeholder="Dear customer, …"
            )

            if st.button("✅ Submit Resolution", type="primary"):
                if not agent_response.strip():
                    st.warning("Please write a response before submitting.")
                else:
                    try:
                        # Inject human answer into graph state
                        st.session_state.workflow_app.update_state(
                            config,
                            {"generation": f"**[Human Agent]** {agent_response}"},
                            as_node="human_escalation",
                        )
                        # Resume graph execution
                        list(st.session_state.workflow_app.stream(None, config))

                        # Mirror agent reply in chat history
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": f"**[Human Agent]** {agent_response}",
                        })
                        st.success("✅ Resolution submitted! The customer has been notified.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error submitting resolution: {e}")
        else:
            st.success("✅ No pending escalated tickets.")
            st.info("When a user query triggers escalation, the ticket will appear here for you to resolve.")
