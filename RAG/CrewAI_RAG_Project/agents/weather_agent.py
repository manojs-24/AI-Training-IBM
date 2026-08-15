import os
import requests

from dotenv import load_dotenv

load_dotenv()


OPENWEATHER_API_KEY = os.getenv(
    "OPENWEATHER_API_KEY"
)


def get_weather(city: str) -> str:

    """
    Fetch current weather information
    for a given city.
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

        city_name = data["name"]

        temperature = data["main"]["temp"]

        feels_like = data["main"]["feels_like"]

        humidity = data["main"]["humidity"]

        condition = data["weather"][0]["description"]

        wind_speed = data["wind"]["speed"]

        return f"""
City: {city_name}

Temperature: {temperature} °C

Feels Like: {feels_like} °C

Humidity: {humidity} %

Condition: {condition}

Wind Speed: {wind_speed} m/s
"""

    except Exception as e:

        return (
            f"Weather API error: {str(e)}"
        )