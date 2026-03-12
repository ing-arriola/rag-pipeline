import os

from dotenv import load_dotenv
from operator import itemgetter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_groq import ChatGroq

print("initializing...")

load_dotenv()

embeddings = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2", 
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_KEY")
    )

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
)

vectorstore = PineconeVectorStore(index_name=os.getenv("INDEX_NAME"),embedding=embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

prompt_template = ChatPromptTemplate.from_template(
    """ Answer the question based only on the following context:
    {context}
    Question: {question}
    Provide a detailed answer:
    """
)

def format_docs(docs):
    """Format a list of documents into a string for the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)

#just for testing purposes
def retrieval_chain_without_lcel(query:str):
    """simple retrieval chain without LCEL
    Manually retrieve documents, formats them and generates an answer

    Limitations:
    - Manual step-by-step execution
    - More verbose and error prone
    - No buid-in stream support
    
    """
    ##step 1: retrieve documents
    docs = retriever.invoke(query)
    ##step 2: format documents
    context = format_docs(docs)
    ##step 3: format prompt with context and question
    prompt = prompt_template.format_messages(context=context, question=query)
    ##step 4: generate answer
    answer = llm.invoke(prompt)
    return answer.content

def create_retrieval_chain_with_lcel():
    """retrieval chain with LCEL
    Use the retriever to get documents, formats them and generates an answer
    """
    retrieval_chain = ( RunnablePassthrough.assign(context=itemgetter("question") | retriever | format_docs ) 
    | prompt_template 
    | llm 
    | StrOutputParser())
    return retrieval_chain


def main():
    print("Hello from rag-pipeline!")
    query = "your question here"
    #OPTION 0: NOT USING RETRIEVER
    print("\n" + "="*70)
    print("OPTION 0: NOT USING RETRIEVER")
    print("\n" + "="*70)
    results = llm.invoke([HumanMessage(content=query)])
    print("ANSWER:")
    print(results.content)
    #OPTION 1: use implemented retrieval chain without LCEL
    print("\n" + "="*70)
    print("OPTION 1: use implemented retrieval chain without LCEL")
    print("\n" + "="*70)
    results = retrieval_chain_without_lcel(query)
    print("ANSWER:")
    print(results)
    #OPTION 2: use implemented retrieval chain with LCEL
    print("\n" + "="*70)
    print("OPTION 2: use implemented retrieval chain with LCEL")
    print("\n" + "="*70)
    chat_with_lcel = create_retrieval_chain_with_lcel()
    results = chat_with_lcel.invoke({"question": query})
    print("ANSWER:")
    print(results)


if __name__ == "__main__":
    main()
