#import all the necessary libraries and modules
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
load_dotenv()
# load data from web, pdf, text files
data = PyPDFLoader("data/pdf/GRU.pdf")

docs = data.load()

# split the data into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 100,
    chunk_overlap=5
)  #to avoid context window limit of the model, we split the document into smaller chunks
chunks = splitter.split_documents(docs)

# create embedding
embedding_model = HuggingFaceEmbeddings()

# store in chroma
vectorstore = Chroma.from_documents(
    embedding=embedding_model,
    documents=chunks, #doc pathano jabe na beacause it may be huge data.
    persist_directory="chroma_db"
)

#  * kono kichhu k invoke kora gele take "runnable" bola hoy. mane jeta ke amra run korte pari...


# btw this file is to load the data from the pdf file, split it into chunks, create embeddings for those chunks and then store those embeddings in a vector store like chroma. so that we can get access from main.py file to the vector store and then we can use that vector store to retrieve the relevant documents based on the query and then we can use those documents to answer the questions related to the pdf file. so this file is basically for creating the database for our project.

# ? also mind it, which model u are using here to convert into embedding, same model u have to use in the main.py file.