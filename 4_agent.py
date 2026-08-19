# pip install -U langchain langchain-mistralai langchain-community \
# duckduckgo-search requests python-dotenv

import os
import requests

from dotenv import load_dotenv

from langchain_mistralai import ChatMistralAI
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_agent

load_dotenv()


# --------------------------------------------------
# Search tool
# --------------------------------------------------

search_tool = DuckDuckGoSearchRun()


# --------------------------------------------------
# Weather tool
# --------------------------------------------------

WEATHERSTACK_API_KEY = os.environ.get("WEATHERSTACK_API_KEY")


@tool
def get_weather_data(city: str) -> str:
    """
    This function fetches the current weather data
    for a given city.
    """

    url = (
        f"https://api.weatherstack.com/current"
        f"?access_key={WEATHERSTACK_API_KEY}"
        f"&query={city}"
    )

    response = requests.get(url)

    return response.text


# --------------------------------------------------
# Mistral LLM
# --------------------------------------------------

llm = ChatMistralAI(
    model_name="mistral-small-latest",
    temperature=0,
)


# --------------------------------------------------
# System prompt
# --------------------------------------------------

SYSTEM_PROMPT = """
You are a helpful assistant with access to two tools:

1. A web search tool for general/current information.
2. A weather tool for current weather data in a specific city.

Use the weather tool for weather-related questions, and the
search tool for anything else that needs current information.

Give a clear, direct final answer to the user's question.
"""


# --------------------------------------------------
# Create agent
# --------------------------------------------------

agent = create_agent(
    model=llm,
    tools=[
        search_tool,
        get_weather_data,
    ],
    system_prompt=SYSTEM_PROMPT,
)


# --------------------------------------------------
# Invoke
# --------------------------------------------------

response = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "What is the current temperature of Gurgaon?",
        }
    ]
})

print(response)

print(response["messages"][-1].content)