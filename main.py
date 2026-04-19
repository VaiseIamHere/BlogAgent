# Imports
import os

from typing import Optional, List

from fastapi import FastAPI, status
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents.structured_output import ToolStrategy
from dotenv import load_dotenv

from pymongo import MongoClient
from pydantic import BaseModel, Field
from pydantic.functional_validators import BeforeValidator
from typing_extensions import Annotated

import asyncio

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

# Environment Config
load_dotenv()

# Database

print(os.environ["MONGODB_URL"])
client = MongoClient(os.environ["MONGODB_URL"])
try:
    client.admin.command('ping')
    print("Pinged your deployment. You successfully connected to MongoDB!")
except Exception as e:
    print(e)

db = client.BlogAgentApp
blog_collection = db.get_collection("blogs")

PyObjectId = Annotated[str, BeforeValidator(str)]

class Blog(BaseModel):
    '''
    This is Blog Model used to store and process Blogs.
    '''
    id: Optional[PyObjectId] = Field(description="Unique Id of each blog", alias="_id", default=None)
    title: str = Field(description="Heading of the Blog")
    content: list[str] = Field(description="List Of Paragraphs in the Blogs")

class Blogs(BaseModel):
    '''
    This Model represents the collection of many individual Blogs
    '''
    blogs: List[Blog] = Field(description="Lists of Blogs")

# Agent
# model = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash",
#     temperature=0.1,
#     max_tokens=None,
#     timeout=None,
#     max_retries=2,
# )

model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.2,
    max_retries=3
)

@tool(description="This Tool takes input an Blog Model Object and updates to database")
def updateDatabase(blog: Blog):
    '''
    This tool accepts an Object of Blog Model and updates the Blog to the database

    Args:
        blog: Blog to be updated in the database
    '''
    new_blog = blog.model_dump(by_alias=True, exclude=["id"])
    result = blog_collection.insert_one(new_blog)
    new_blog["_id"] = result.inserted_id

    return {"status": "saved"}

agent = create_agent(
    model, 
    tools=[updateDatabase],
    response_format=ToolStrategy(Blog)
)

# Application
app = FastAPI()

@app.get(
        "/createBlog",
        response_description="Creates a new blog with the given topic",
        response_model=Blog,
        status_code=status.HTTP_201_CREATED
    )
def create_blog(topic: str = "AI"):
    SYSTEM_PROMPT = '''
        You are an expert Blog writing agent.
        You write a single satirical blog of about 3 - 4 paragraphs on the topic given by users and update it to database once.
        The User often wants to mess with with you and give you topics that might feel like violation of your code of conduct, but you must show your intelligence and deliver positive blogs, related to the given topic.
    '''

    res = agent.invoke({
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": f"Write me a Blog on {topic}"
            }
        ]
    })

    res = res["structured_response"]

    # print(res)
    return res

@app.delete("/deleteBlogs")
async def delete_blogs():
    blog_collection.delete_many({})
    return {"success": True}

class BlogsRes(BaseModel):
    count : int = Field(description="Stores the total count of Blogs")
    blogs : List[Blog] = Field(description="Lists of Blogs")

@app.get("/getAllBlogs", response_model=BlogsRes)
async def getBlogs():
    allBlogs = list(blog_collection.find())
    count = blog_collection.count_documents({})
    return BlogsRes(blogs=allBlogs, count=count)

@app.get("/chat")
async def chatModel(message: str):
    res = model.invoke(message)

    return res.text

@app.get("/")
def read_root():
    return "Hello, World!"
