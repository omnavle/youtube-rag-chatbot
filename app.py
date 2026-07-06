import os
import re

from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_groq import ChatGroq

load_dotenv()

# LLM

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
)

# Embeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Video ID

def get_video_id(url):

    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11})"

    match = re.search(pattern, url)

    if match:
        return match.group(1)

    return url

# Transcript

def get_transcript(video_id):

    api = YouTubeTranscriptApi()

    transcript = api.fetch(video_id)

    text = " ".join([item.text for item in transcript])

    return text

# Input

url = input("Enter YouTube URL:\n")

video_id = get_video_id(url)

print("Downloading transcript...")

transcript = get_transcript(video_id)

print("Transcript Loaded!")

# Documents

documents = [Document(page_content=transcript)]

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

docs = splitter.split_documents(documents)

# FAISS

db = FAISS.from_documents(
    docs,
    embeddings
)

retriever = db.as_retriever(
    search_kwargs={"k":3}
)

# Chat

while True:

    question = input("\nYou : ")

    if question.lower() == "exit":
        break

    docs = retriever.invoke(question)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are an AI assistant.

Answer ONLY from the given context.

Context:

{context}

Question:

{question}
"""

    response = llm.invoke(prompt)

    print("\nBot :", response.content)