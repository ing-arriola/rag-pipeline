import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
#embedding model from groq (custom wrapper; langchain_groq only provides ChatGroq)
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()



def main():
    print("initializing...")
    document_path = "your_absolute_path_to_document"
    loader = TextLoader(document_path)
    documents = loader.load()
    print("splitting....")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)
    print(f"Split into {len(texts)} chunks")
    embeddings = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2", 
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_KEY")
    )
    print("embedding....")
    PineconeVectorStore.from_documents(texts, embeddings, index_name=os.getenv("INDEX_NAME"))
    print("Documents ingested successfully")
    


if __name__ == "__main__":
    main()
