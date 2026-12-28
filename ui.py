"""Web page for the research assistant."""
import requests
import streamlit as st

API = "http://127.0.0.1:8000"

st.title("Research Assistant")
st.caption("Answers from your documents, with a review step.")

with st.form("ask"):
    question = st.text_area("Your question")
    submitted = st.form_submit_button("Ask")

if submitted:
    if len(question.strip()) < 3:
        st.warning("Please enter a longer question.")
        st.stop()
    try:
        with st.spinner("The agents are working..."):
            response = requests.post(f"{API}/ask", json={"question": question}, timeout=600)
        response.raise_for_status()
    except requests.ConnectionError:
        st.error("Can't reach the API. Is uvicorn running?")
    except requests.Timeout:
        st.error("The request took too long.")
    except requests.HTTPError:
        st.error(f"API error {response.status_code}: {response.json().get('detail')}")
    else:
        data = response.json()
        if data["approved"]:
            st.success("Passed review")
        else:
            st.warning("This answer did not pass review.")
        st.markdown(data["answer"])
        st.caption(f"Took {data['seconds']} seconds")
        with st.expander("Tools used"):
            st.code("\n".join(data["tools_used"]) or "None recorded")