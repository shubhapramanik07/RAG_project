
#! there are many retrievers available in langchain like arxiv retriever, google scholar retriever, pubmed retriever etc. we can use any of them to retrieve the papers from arxiv, google scholar, pubmed etc. and then we can use those papers to create a vector store and then we can use that vector store to answer the questions related to those papers.

import time
from langchain_community.retrievers import ArxivRetriever

retriever = ArxivRetriever(
    load_max_docs=5,          # keep it small (was 100 — too many)
    get_full_documents=False,
)

time.sleep(3)  # wait before hitting the API

docs = retriever.invoke("large language models")

for doc in docs:
    print(doc.metadata["Title"])
    print(doc.page_content[:300])
    print("---")