import os
os.environ["USER_AGENT"] = "RAGProject/1.0"

from langchain_community.document_loaders import WebBaseLoader
# rest of your code...
from langchain_community.document_loaders import WebBaseLoader

url = "https://www.apple.com/in/macbook-pro/"

data = WebBaseLoader(url)

docs = data.load()

print(docs[0].page_content)
# docs[0] — gets the first item from that list (index 0 = first)
#? btw remember one thing ... for website like this doc[0] means the whole content of the webpage. so if you want to access specific part of the webpage you need to use some kind of parsing technique like BeautifulSoup or something else. but for now we are just loading the whole content of the webpage and printing it.