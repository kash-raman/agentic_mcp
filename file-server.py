from fastmcp import FastMCP
import os

mcp = FastMCP("File System Server")
  
@mcp.tool()
def list_files(path: str = ".") -> list[str]:
    """List files in a directory. Defaults to current directory."""
    return os.listdir(path)

@mcp.tool()
def read_file(filename: str) -> str:
    """Read and return contents of a text file."""
    with open(filename) as f:
        return f.read()

if __name__ == "__main__":
    mcp.run(transport="sse", host="0.0.0.0", port=8002)
    