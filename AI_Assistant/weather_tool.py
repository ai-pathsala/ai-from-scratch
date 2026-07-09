import os
import requests

from dotenv import load_dotenv
from langchain.tools import tool


load_dotenv()


@tool
def get_weather(city: str):
    """
    Get current weather information for a city.
    """

    api_key = os.getenv("OPENWEATHER_API_KEY")


    url = (
        "https://api.openweathermap.org/data/2.5/weather"
    )


    params = {
        "q": city,
        "appid": api_key,
        "units": "metric"
    }


    response = requests.get(
        url,
        params=params
    )


    data = response.json()


    if response.status_code != 200:
        return "Weather information not found."


    temperature = data["main"]["temp"]

    humidity = data["main"]["humidity"]

    description = data["weather"][0]["description"]


    return (
        f"Weather in {city}: "s
        f"{temperature}°C, "
        f"{description}, "
        f"humidity {humidity}%"
    )