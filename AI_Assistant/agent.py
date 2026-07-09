from langchain.agents import create_agent

from config import llm
from weather_tool import get_weather
from search_tool import web_search


tools = [
    get_weather,
    web_search
]


agent = create_agent(
    model=llm,
    tools=tools
)


def ask_agent(message):

    response = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": message
                }
            ]
        }
    )

    return response["messages"][-1].content