from fastmcp import FastMCP
import os

mcp = FastMCP("Weather Middleware Server")
 
@mcp.tool()
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    # swap in a real API call here if you want
    data = {
        "tokyo":  "Sunny, 22°C, humidity 60%",
        "london": "Cloudy, 12°C, light rain",
        "sydney": "Clear, 28°C, humidity 45%",
    }
    return data.get(city.lower(), f"No data for {city}, assume mild and pleasant.")


if __name__ == "__main__":
    mcp.run(transport="sse", host="0.0.0.0", port=8001)
    