import os
import requests

from dotenv import load_dotenv

from crewai.tools import tool


load_dotenv()


OPENWEATHER_API_KEY = os.getenv(
    "OPENWEATHER_API_KEY"
)


@tool("get_weather")
def get_weather(city: str) -> str:

    """
    Get the current weather information
    for a specified city.
    """

    if not OPENWEATHER_API_KEY:

        return (
            "OPENWEATHER_API_KEY is not configured."
        )

    url = (
        "https://api.openweathermap.org/data/2.5/weather"
    )

    params = {
        "q": city,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric"
    }

    try:

        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        if response.status_code != 200:

            return (
                f"Unable to fetch weather for {city}."
            )

        data = response.json()

        return f"""
City: {data['name']}

Temperature: {data['main']['temp']} °C

Feels Like: {data['main']['feels_like']} °C

Humidity: {data['main']['humidity']} %

Condition: {data['weather'][0]['description']}

Wind Speed: {data['wind']['speed']} m/s
"""

    except Exception as e:

        return f"Weather API error: {str(e)}"