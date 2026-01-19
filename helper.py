from langchain_classic.text_splitter import CharacterTextSplitter

from langchain_classic.embeddings import OpenAIEmbeddings

from langchain_classic.vectorstores import FAISS

from PyPDF2 import PdfReader

import os


def load_pdf(file_path):

    reader = PdfReader(file_path)

    text = ''

    for page in reader.pages:

        text += page.extract_text()

    return text


def get_chunks(text):

    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

    return splitter.split_text(text)


def get_vector_store(chunks):

    embeddings = OpenAIEmbeddings()

    vectorstore = FAISS.from_texts(chunks, embedding=embeddings)

    return vectorstore