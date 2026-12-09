import json

PROTOCOL_VERSION = "2025-06-18"


class ToolServer:
    def __init__(self, tools):
        raise NotImplementedError

    def handle(self, raw):
        """Handle one JSON-RPC message (or batch) as text; return the response text or None."""
        raise NotImplementedError
