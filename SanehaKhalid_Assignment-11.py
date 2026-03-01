## Import Libraries

import os
import json
import time
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

# load env
load_dotenv()
ENV_GROQ_API_KEY = os.getenv("GROQ_API_KEY","").strip()

# Streamlit page config
st.set_page_config( 
    page_title="Groq Chatbot",    
    page_icon= "🤖",
    layout="centered",
    )

st.title = "Saneha AI Assistant 🤖"
st.caption = "Multi-Model AI Chatbot with Memory and Tone Customization."

# Sidebar
with st.sidebar:

    st.header("⚙️ Settings")

    api_key_input = st.text_input(
        "Groq API Key (Optional)",
        type = "password",
    )
    GROQ_API_KEY = api_key_input.strip() if api_key_input.strip() else ENV_GROQ_API_KEY

    model_name = st.selectbox(
        "Choose Model",
        ["llama-3.3-70b-versatile",
         "openai/gpt-oss-20b",
         "qwen/qwen3-32b",
         "moonshotai/kimi-k2-instruct-0905",
         "groq/compound"
         ],
         index= 1,
    )

    temperature = st.slider(
        "Temperature (Creativity)",
        min_value= 0.0,
        max_value= 1.0,
        value= 0.4,
        step= 0.1,
    )

    max_tokens = st.slider(
        "Max Tokens (Reply Length)",
        min_value= 64,
        max_value= 1024,
        value= 256,
    )
    
    ## Add tone preset
    tone_preset = st.selectbox(
        "Tone Preset",
        ["Default", "Friendly", "Strict", "Teacher"]
    )

    default_prompt = "You are a helpful AI Assistant. Be clear, correct and concise."

    tone_map = {
        "Friendly": "You are a friendly assistant. Use warm, polite and engaging language.",
        "Strict": "You are a strict assistant. Give short, direct answers. No extra explanation.",
        "Teacher": "You are a teacher. Explain concepts clearly with simple examples.",
    }

    if tone_preset == "Default":
        system_prompt = st.text_area(
            "System Prompt (Rules for the Chatbot)",
            value=default_prompt,
            height=140
        )
    else:
        system_prompt = tone_map[tone_preset]
        st.text_area(
            "System Prompt (Auto from Tone)",
            value=system_prompt,
            height=140,
            disabled=True
        )

    typing_effect = st.checkbox(
        "Enable Typing Effect",
        value= True,
    )
    
# API Key Guard

if not GROQ_API_KEY:
    st.error("Groq API Key is missing. Add it in your .env or paste it in the sidebar.")
    st.stop()

# Memory Store

if "history_store" not in st.session_state:
    st.session_state.history_store = {}

SESSION_ID = "default_session"

def get_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in st.session_state.history_store:
        st.session_state.history_store[session_id] = InMemoryChatMessageHistory()
    return st.session_state.history_store[session_id]


# Build LLM + Prompt + Chain

llm = ChatGroq(
    groq_api_key= GROQ_API_KEY,
    model= model_name,
    temperature= temperature,
    max_tokens= max_tokens
)

prompt = ChatPromptTemplate.from_messages([
    ("system","{system_prompt}"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

chain = prompt | llm | StrOutputParser()

chat_with_history = RunnableWithMessageHistory(
    chain,
    get_history,
    input_messages_key="input",
    history_messages_key="history"
)

# Clear Chat Button
col1, col2 = st.columns([0.7, 0.3])
with col1:
    with st.expander("Download Options"):

        export_data = []

        for m in get_history(SESSION_ID).messages:
            role = getattr(m,"type","")
            if role == "human":
                export_data.append({"role": "user", "text": m.content})
            else:
                export_data.append({"role": "assistant", "text": m.content})

        st.download_button(
           label = "Download as JSON",
            data = json.dumps(export_data, ensure_ascii=False, indent=2),
            file_name = "chat_history.json",
            mime = "application/json",
        )

        # TXT Export
        def export_as_txt():
            lines = []
            for m in get_history(SESSION_ID).messages:
                role = getattr(m, "type", "")
                if role == "human":
                    lines.append(f"You: {m.content}")
                else:
                    lines.append(f"Bot: {m.content}")
            return "\n\n".join(lines)

        st.download_button(
            label="Download as TXT",
            data=export_as_txt(),
            file_name="chat_history.txt",
            mime="text/plain",
        )
with col2:
    if st.button("🧹 Clear Chat"):
        st.session_state.pop("history_store", None)
        st.session_state.pop("download_cache", None)
        st.rerun()
    


## Render old messages
history_obj = get_history(SESSION_ID)

for message in history_obj.messages:
     role = getattr(message,"type","")
     if role == "human":
         st.chat_message("user").write(message.content)
     else:
         st.chat_message("assistant").write(message.content)

## user input + model response

user_input = st.chat_input("Type your message.....")

if user_input:
    st.chat_message("user").write(user_input)

    with st.chat_message("assistant"):
        placeholder = st.empty()

        try:
            response_text = chat_with_history.invoke(
                {"input": user_input,"system_prompt": system_prompt},
                config = {"configurable": {"session_id": SESSION_ID}},
            )
        except Exception as e:
            st.error(f"ModelError: {e}")
            response_text = ""

        if typing_effect and response_text:
            typed = ""
            for ch in response_text:
                typed += ch
                placeholder.markdown(typed)
                time.sleep(0.005)
        else:
            placeholder.write(response_text)
