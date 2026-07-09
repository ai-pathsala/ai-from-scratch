from config import llm

response = llm.invoke("Who are you?")

print(response.content)