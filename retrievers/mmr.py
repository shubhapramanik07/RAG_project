
# ! mmr means Maximal Marginal Relevance, which is a method for selecting documents that are both relevant to the query and diverse from each other. It is often used in information retrieval and natural language processing tasks to improve the quality of search results by balancing relevance and diversity.mainly when we face the problem of redundancy in search results, MMR can help to select a set of documents that are not only relevant to the query but also provide different perspectives or information, thus enhancing the overall user experience.
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings



# lets assume we have a list of documents that we want to store in a vector store and then we want to retrieve the most relevant documents based on a query using both similarity search and MMR.
docs = [
    Document(page_content="Gradient descent is an optimization algorithm used in machine learning."),
    Document(page_content="Gradient descent minimizes the loss function."),
    Document(page_content="Gradient descent is an optimization that minimizes the loss function."),
    Document(page_content="Neural networks use gradient descent for training."),
    Document(page_content="Support Vector Machines are supervised learning algorithms.")
]


embeddings = HuggingFaceEmbeddings()

# we are just creating a vector store from the documents. it will automatically create the embeddings for the documents and store them in the vector store.
vectorstore = Chroma.from_documents(docs, embeddings)

# akhane similarity search a kono query deya hole seta shobcheye relevant document gulo ke retrieve korbe based on the cosine similarity between the query and the documents. k=3 mane holo je amra shobcheye relevant 3 ta document ke retrieve korbo.
similarity_retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3}
)

print("\n===== Similarity Search Results =====\n")

similarity_docs = similarity_retriever.invoke("What is gradient descent?")

for doc in similarity_docs:
    print(doc.page_content)

# but akhane mmr search a kono query deya hole seta shobcheye relevant document gulo ke retrieve korbe based on the cosine similarity between the query and the documents, but it will also try to select documents that are diverse from each other. k=3 mane holo je amra shobcheye relevant 3 ta document ke retrieve korbo, but it will try to select documents that are not only relevant to the query but also provide different perspectives or information, thus enhancing the overall user experience.
mmr_retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k":3}
)

print("\n===== MMR Results =====\n")

mmr_docs = mmr_retriever.invoke("What is gradient descent?")

for doc in mmr_docs:
    print(doc.page_content)

    # ? this is the answer we got in the terminal after running this py file:
#     ===== Similarity Search Results =====

# Gradient descent is an optimization algorithm used in machine learning.
# Gradient descent is an optimization that minimizes the loss function.
# Gradient descent minimizes the loss function.

# ===== MMR Results =====

# Gradient descent is an optimization algorithm used in machine learning.
# Gradient descent minimizes the loss function.
# Support Vector Machines are supervised learning algorithms.