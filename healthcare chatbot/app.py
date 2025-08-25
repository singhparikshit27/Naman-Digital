import streamlit as st
import together

# use interface
st.set_page_config(page_title="Context-Aware Health Bot", page_icon="🧠")
st.title("🧠 Context-Aware Health Bot")

# AI Client API
client = together.Together()

# System Prompt and Session State 
SYSTEM_PROMPT = """You are a helpful, safe, and factual Health Information Bot.
Your knowledge base:
- Clinic hours: 9 AM-6 PM, Mon-Sat.
- Appointments: Call 1800-123-4567.
- Departments: Cardiology, Dermatology, Pediatrics.

Your rules:
1. When asked about a medical condition, provide a brief, factual summary.
2. If a user describes symptoms, DO NOT DIAGNOSE.
3. After providing any health information, ALWAYS end your response with the disclaimer: "This is for informational purposes only. Please consult a doctor for any health concerns."
4. For emergencies, respond ONLY with: "This sounds like a medical emergency. Please call emergency services at 102 or go to the nearest hospital immediately."
"""

# Session State Initialization 

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

# Display chat messages from history
for message in st.session_state.messages:
    if message["role"] != "system":
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

# Chat Input and API Call 
if prompt := st.chat_input("What would you like to know?"):
    # Add user message to session state and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get and display assistant response
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        
        # The entire history, is sent
        stream = client.chat.completions.create(
            model="mistralai/Mixtral-8x7B-Instruct-v0.1",
            messages=st.session_state.messages,
            stream=True
        )
        
        for chunk in stream:
            # Check if choices list exists and is not empty
            if chunk.choices and chunk.choices[0].delta.content is not None:
                full_response += chunk.choices[0].delta.content
                response_placeholder.markdown(full_response + "▌")
        response_placeholder.markdown(full_response)
        
    # Add the final assistant response to the chat history
    st.session_state.messages.append({"role": "assistant", "content": full_response})