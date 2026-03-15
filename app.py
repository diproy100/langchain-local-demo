from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama


def main():
    # 1) Connect to your local model through Ollama
    # Change "llama3.2" to any model you already have installed in Ollama
    model = ChatOllama(model="llama3.2")

    # 2) Create a prompt template
    prompt = ChatPromptTemplate.from_template(
        """
You are a helpful teacher.
Explain the following topic in very simple words.

Topic: {topic}

Also include:
1. A one-line definition
2. A real-world analogy
3. One short example
"""
    )

    # 3) Convert model output into plain text
    parser = StrOutputParser()

    # 4) Build the chain
    # Flow = input -> prompt -> model -> parser
    chain = prompt | model | parser

    # 5) Run the chain
    topic = input("Enter a topic: ")
    result = chain.invoke({"topic": topic})

    print("\n--- RESPONSE ---\n")
    print(result)


if __name__ == "__main__":
    main()