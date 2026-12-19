
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={
        "temperature": 0.3,
        "max_new_tokens": 256,
        "do_sample": True,
        "return_full_text": False
    }
)

model = ChatHuggingFace(llm=llm)

messages = [
    SystemMessage(content="You are a helpful assistant.")
]

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    # Add user message to history
    messages.append(HumanMessage(content=user_input))

    # Send complete conversation history
    result = model.invoke(messages)

    # Add AI response to history
    messages.append(AIMessage(content=result.content))

    print("AI:", result.content)

print("\nConversation History:")
for message in messages:
    print(message)
