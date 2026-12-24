
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema

model = ChatOllama(
    model="qwen2.5:3b",
    temperature=0.3
)

# Define response schema
schema = [
    ResponseSchema(
        name="fact_1",
        description="First fact about the topic"
    ),
    ResponseSchema(
        name="fact_2",
        description="Second fact about the topic"
    ),
    ResponseSchema(
        name="fact_3",
        description="Third fact about the topic"
    )
]

# Create parser
parser = StructuredOutputParser.from_response_schemas(schema)

# Create prompt template
template = PromptTemplate(
    template="Give 3 facts about {topic}\n{format_instruction}",
    input_variables=["topic"],
    partial_variables={
        "format_instruction": parser.get_format_instructions()
    }
)

# Generate prompt
prompt = template.format(topic="black hole")

# Get LLM response
result = model.invoke(prompt)

# Parse structured output
final_result = parser.parse(result.content)

print(final_result)

# Access individual facts
print(final_result["fact_1"])
print(final_result["fact_2"])
print(final_result["fact_3"])
