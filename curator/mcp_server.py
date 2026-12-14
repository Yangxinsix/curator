"""Compatibility exports for the optional Curator MCP service."""
from curator_mcp.server import *  # noqa: F401,F403
from curator_mcp.server import main


if __name__ == "__main__":
    main()
