
#! this is the code for loading and summarizing text documents using langchain and mistral ai. It uses TextLoader to load the text, and then uses a chat prompt template to summarize the content of the text file.
# from dotenv import load_dotenv
# from langchain_mistralai import ChatMistralAI
# from langchain_community.document_loaders import TextLoader
# from langchain_core.prompts import ChatPromptTemplate

# load_dotenv()

# data = TextLoader("text/notes.txt")
# docs = data.load()

# template = ChatPromptTemplate.from_messages(
#     [("system", "you are a AI that summarizes the text"),
#      ("human", "{data}")]
# )

# model = ChatMistralAI(model="mistral-small-2506")

# prompt = template.format_messages(data=docs[0].page_content)

# result = model.invoke(prompt)

# print(result.content)

#! this is the code for loading and summarizing pdf documents using langchain and mistral ai. It uses PyMuPDFLoader to load the pdf, and then uses a chat prompt template to summarize the content of the first page of the pdf.
# from dotenv import load_dotenv
# from langchain_mistralai import ChatMistralAI
# from langchain_community.document_loaders import PyMuPDFLoader
# from langchain_core.prompts import ChatPromptTemplate

# load_dotenv()

# # Load PDF
# loader = PyMuPDFLoader("data/pdf/GRU.pdf")
# docs = loader.load()

# print(f"Total pages loaded: {len(docs)}")   # Just to check

# # Summarization Prompt
# template = ChatPromptTemplate.from_messages([
#     ("system", "You are a helpful AI that summarizes the text clearly and concisely."),
#     ("human", "Summarize the following text:\n\n{data}")
# ])

# model = ChatMistralAI(model="mistral-small-2506")

# # Using only first page for now (you can change this later)
# prompt = template.format_messages(data=docs[0].page_content)

# result = model.invoke(prompt)
# print(result.content)


#! this is the code for loading and summarizing web documents using langchain and mistral ai. It uses WebBaseLoader to load the web page, and then uses a chat prompt template to summarize the content of the web page.
# from dotenv import load_dotenv
# from langchain_mistralai import ChatMistralAI
# from langchain_community.document_loaders import WebBaseLoader
# from langchain_core.prompts import ChatPromptTemplate
# load_dotenv()

# url = "https://www.apple.com/in/macbook-pro/"
# loader = WebBaseLoader(url)
# docs = loader.load()
# print(f"Total documents loaded: {len(docs)}")   # Just to check
# template = ChatPromptTemplate.from_messages([
#     ("system", "You are a helpful AI that summarizes the text clearly and concisely."),
#     ("human", "Summarize the following text:\n\n{data}")
# ])
# model = ChatMistralAI(model="mistral-small-2506")
# prompt = template.format_messages(data=docs[0].page_content)
# result = model.invoke(prompt)
# print(result.content)

#! let's make a project where user will upload a pdf file and then they can ask any question related to that pdf file and the model will answer the question based on the content of the pdf file.

from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

embedding_model = HuggingFaceEmbeddings()

vectorstore = Chroma(
    persist_directory= "chroma_db",
    embedding_function=embedding_model
)

retriever = vectorstore.as_retriever(
    search_type = "mmr",
    search_kwargs = {
        "k" : 4,
        "fetch_k":10,
        "lambda_mult" :0.5
    }
)

llm = ChatMistralAI(model="mistral-small-latest")

#prompt template 
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)

print("Rag system created ")

print("press 0 to exit ")

while True:
    query = input("You : ")
    if query == "0":
        break 
    
    docs = retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )
    
    final_prompt = prompt.invoke({
        "context" :context,
        "question": query
    })
    
    response = llm.invoke(final_prompt)

    print(f"\n AI: {response.content}")
    