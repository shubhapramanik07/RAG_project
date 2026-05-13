from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import TokenTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter


data = PyPDFLoader("data/pdf/GRU.pdf")

docs = data.load()

# splitter = TokenTextSplitter(chunk_size=100, chunk_overlap=10) #to avoid context window limit of the model, we split the document into smaller chunks

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap=100
)  #to avoid context window limit of the model, we split the document into smaller chunks

chunks = splitter.split_documents(docs)

# print(chunks[0].page_content)

# Print first 500 characters
text = docs[0].page_content

print(" ".join(chunks[1].page_content.split()[:100]))
# to get first 100 words instead of characters, we can split the text into words and then join the first 100 words back into a string.


# working properly now let's move to the next topic...