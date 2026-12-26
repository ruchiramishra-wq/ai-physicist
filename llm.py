from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen3.5:9b",
    reasoning=False,
    num_predict=30,
)

if __name__ == "__main__":
    response = llm.invoke("What is 2+2?")
    print(repr(response.content))
    print(response.response_metadata.get("done_reason"))