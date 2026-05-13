from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document
load_dotenv()

docs = [
    Document(page_content="python is a high-level programming language. which is known for its simplicity and readability.", metadata={"source": "python book"}),
    Document(page_content="pandas is a powerful data manipulation library in python. it provides data structures and functions needed to manipulate structured data.", metadata={"source": "pandas book"}),
    Document(page_content="Neural networks are used in deep learning.", metadata={"source": "DL_book"}),

]

# now to convert into embedding or to play with the data we need to create an embedding model and then we can use that embedding model to convert the documents into embeddings and then we can store those embeddings in a vector store like chroma or something else.
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

print("Embedding model loaded successfully")
# so lets see how our chroma works...
vectorstore = Chroma.from_documents(
    embedding=embedding_model,
    documents=docs,
    persist_directory="chroma_db" #this line will make a local directory called chroma_db after running the code and it will store the embeddings in that directory. so next time when you run the code it will check if there is already a chroma_db directory and if there is it will load the embeddings from that directory instead of creating new embeddings. this way we can save time and resources by not creating new embeddings every time we run the code.

)

#! 3 Documents  →  Google Embedding Model  →  Converted to vectors  →  Stored in chroma_db folder
#! (till now updates...)

# now at the end similarity search is the main thing we want to do with the vector store. so let's see how we can do that...
query = "What is python?"
results = vectorstore.similarity_search(query)
print(results[0].page_content,k = 2)  # this will return the most similar document to the query "What is python?" which is "python is a high-level programming language. which is known for its simplicity and readability."
# here k =2 means give me 2 most similar documents.
#? vectorstore is not responsible for answering your questions... it's just retrieve your information... llm ar kaj answer deoar!!

# ? another most imp thing is that "jupyter notebook is best for this kind of work because you can see the output of each cell and you can also see the intermediate steps and you can also debug your code easily. so if you are working on a project like this then i would recommend you to use jupyter notebook. because here for each runs of this file gives us a new chromadb folder for that we get multiple same results. 
#  --- IGNORE ---

for r in results:
    print(r.page_content)
    print(r.metadata)

# now let's talk about retrievers... retrievers are used to retrieve the relevant documents from the vector store based on the query.

retriever = vectorstore.as_retriever()

docs = retriever.invoke("what is used to manipulate structured data?")

print(docs[0].page_content)
