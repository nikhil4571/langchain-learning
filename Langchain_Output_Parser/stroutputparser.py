
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
)

model = ChatHuggingFace(llm=llm)

# 1st prompt -> Detailed Report
template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"]
)



prompt1 = template1.invoke({"topic": "black hole"})

# 2nd prompt -> Summary
template2 = PromptTemplate(
    template="Write a five-line summary of the following text:\n{text}",
    input_variables=["text"]
)

# Generate detailed report
#prompt1 = template1.invoke({"topic": "black hole"})
#result1 = model.invoke(prompt1)

# Generate summary
#prompt2 = template2.invoke({"text": result1.content})
#result2 = model.invoke(prompt2)

#print(result2.content)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic':'Galaxy'})

print(result)

