from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path = 'books',
    glob = '*.pdf',
    loader_cls = PyPDFLoader
)
# docs1 = loader.load()
# print(len(docs))
# print(docs[7].page_content)
# print(docs[0].metadata)

docs2 = loader.lazy_load()
for document in docs2:
    print(document.metadata)