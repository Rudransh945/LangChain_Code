from langchain.text_splitter import RecursiveCharacterTextSplitter

text = """ This book is aimed at an audience with a basic operating understanding of calculus
 and Python programming. In this latest edition, we provide extensive mathematical
 background chapters, specifically in linear algebra and probability, to prepare you for
 the material that lies ahead.
 By the end of the book, we hope you will be left with an intuition for how to
 approach problems using deep learning, the historical context for modern deep
 learning approaches, and a familiarity with implementing deep learning algorithms
 using the PyTorch open source library"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=0,
    separators=["\n\n", "\n", " ", ""]
)
result = splitter.split_text(text)
print(len(result))