from fastmcp import FastMCP
import os

mcp = FastMCP("Math Server")
@mcp.tool()
def add(a: int, b: int) -> int:
    """
    Add two integers and return the result.
    """
    return a + b
@mcp.tool()
def subtract(a: int, b: int) -> int:
    """
    Subtract the second integer from the first and return the result.
    """
    return a - b
@mcp.tool()
def multiply(a: int, b: int) -> int:
    """
    Multiply two integers and return the result.
    """
    return a * b
@mcp.tool()
def divide(a: int, b: int) -> float:
    """
    Divide the first integer by the second and return the result.
    If the second integer is zero, return an error message.
    """
    if b == 0:
        return "Error: Division by zero is not allowed."
    return a / b
 

if __name__ == "__main__":
    mcp.run(transport="sse", host="0.0.0.0", port=8003)
    