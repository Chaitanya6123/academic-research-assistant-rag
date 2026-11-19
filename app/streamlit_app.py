
"""
Streamlit interface for the academic research assistant.
"""

import streamlit as st


st.set_page_config(
    page_title="Academic Research Assistant",
    page_icon="📚",
    layout="wide"
)


def main():
    """Render the research assistant interface."""

    st.title("Academic Research Assistant")
    st.write(
        "Ask questions about academic research papers and receive "
        "answers grounded in retrieved evidence."
    )

    st.sidebar.header("Retrieval Settings")

    retrieval_method = st.sidebar.selectbox(
        "Retrieval Method",
        ["Hybrid", "Keyword", "Semantic"]
    )

    top_k = st.sidebar.slider(
        "Number of passages to retrieve",
        min_value=1,
        max_value=10,
        value=5
    )

    st.sidebar.caption(
        "Choose how the application searches the academic papers."
    )

    st.subheader("Ask a Research Question")

    question = st.text_area(
        "Enter your question",
        placeholder="Example: How does retrieval-augmented generation work?",
        height=120
    )

    submitted = st.button(
        "Submit Question",
        type="primary",
        disabled=not question.strip()
    )

    if submitted:
        st.info(
            "The research pipeline will be connected in the next "
            "implementation step."
        )

    st.divider()

    st.subheader("Research Results")

    if not submitted:
        st.write(
            "Your answers, source citations, retrieved passages, "
            "and evidence checks will appear here."
        )

    st.caption(
        f"Selected method: {retrieval_method} | "
        f"Passages: {top_k}"
    )


if __name__ == "__main__":
    main()
