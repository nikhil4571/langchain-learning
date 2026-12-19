from langchain_core.messages import SystemMessage,HumanMessage,AIMessage 
from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
   model_id =  "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
   task = "text-generation",
   pipeline_kwargs={
    "temperature":0.3,
    "max_new_tokens":512,
    "do_sample":True,
    "return_full_text": False
   }
)
model = ChatHuggingFace(llm=llm)

messages=[
    SystemMessage(content="You are a helpful assistant"),
    HumanMessage(content="Tell me about Langchain")
]

result = model.invoke(messages)

messages.append(AIMessage(content=result.content))

print(messages)

