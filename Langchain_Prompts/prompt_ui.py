
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={
        "temperature": 0.5,
        "max_new_tokens": 512,
        "do_sample": True
    }
)

model = ChatHuggingFace(llm=llm)

st.header("Research Tool")

paper_input = st.selectbox(
    "Select Research Paper Name",
    [
        "Select...",
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis"
    ]
)

style_input = st.selectbox(
    "Select Explanation Style",
    [
        "Beginner Friendly",
        "Technical",
        "Simple English",
        "Research-Oriented"
    ]
)

length_input = st.selectbox(
    "Select Summary Length",
    [
        "Short (100 words)",
        "Medium (300 words)",
        "Long (500 words)"
    ]
)

# Prompt Template
template = PromptTemplate(
    input_variables=["paper_input", "style_input", "length_input"],
    template="""
    Please summarize the research paper titled "{paper_input}"
    with the following specifications:

    Explanation Style: {style_input}
    Explanation Length: {length_input}

    1. Mathematical Details:
       - Include relevant mathematical equations if present in the paper.
       - Explain mathematical concepts using simple, intuitive
         code snippets where applicable.

    2. Analogies:
       - Use relatable analogies to simplify complex ideas.

    3. Key Concepts:
       - Explain the main objectives, methodology and findings.

    4. Limitations:
       - Mention important limitations of the research.

    If certain information is not available in the paper,
    respond with "Insufficient Information Available"
    instead of guessing.
    """
)

if st.button("Submit"):

    if paper_input != "Select...":

        with st.spinner("Generating response..."):

            chain = template | model

            result = chain.invoke({
                "paper_input": paper_input,
                "style_input": style_input,
                "length_input": length_input
            })

        st.subheader("Research Paper Summary")
        st.markdown(result.content)

    else:
        st.warning("Please select a research paper.")
