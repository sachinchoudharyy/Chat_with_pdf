import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

load_dotenv()

def get_qa_chain():
    prompt_template = """
You are an AI assistant answering questions strictly from the given context.
Provide a clear, structured, and complete answer.
If the answer is not present in the context, say so honestly.

Context:
{context}

Question:
{question}

Answer:
"""

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.3,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    prompt = PromptTemplate.from_template(prompt_template)

    def run_qa(docs, question):
        context = "\n\n".join(doc.page_content for doc in docs)
        formatted_prompt = prompt.format(
            context=context,
            question=question
        )
        return llm.invoke(formatted_prompt).content

    return run_qa
