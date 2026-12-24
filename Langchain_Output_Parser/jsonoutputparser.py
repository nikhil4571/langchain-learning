from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
)

model = ChatHuggingFace(llm=llm)
parser = JsonOutputParser()
template = PromptTemplate(
    template="Give me the name,age and city of fictional person\n {format_instruction}",
    input_variables=[],
    partial_variables= {'format_instruction':parser.get_format_instructions()}
)

#prompt = template.format()
#result = model.invoke(prompt)
#final_result = parser.parse(result.content)
#print(final_result)

chain = template | model | parser
result = chain.invoke({})
print(result)

