from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage

chat_template = ChatPromptTemplate([
    ('system','You are a helpful {domain} expert'),
    ('human','Explain in simle terms, what is {topic}')
])

prompt = chat_template.invoke({'domain':'cricket','topic':'LBW'})

print(prompt)