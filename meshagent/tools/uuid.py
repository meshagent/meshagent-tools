import uuid
from .tool import FunctionTool
from .toolkit import ToolContext, Toolkit


_MAX_UUID_COUNT = 1000


class UuidV4Tool(FunctionTool):
    def __init__(self):
        super().__init__(
            name="uuid_v4",
            title="uuid v4",
            description="Generate UUIDv4 strings (standard 8-4-4-4-12 format).",
            input_schema={
                "type": "object",
                "required": ["count"],
                "additionalProperties": False,
                "properties": {
                    "count": {
                        "type": "integer",
                        "maximum": _MAX_UUID_COUNT,
                        "description": "How many UUIDs to generate (default 1, maximum 1000).",
                    },
                },
            },
        )

    async def execute(self, context: ToolContext, *, count: int = 1):
        requested_count = int(count or 1)
        if requested_count > _MAX_UUID_COUNT:
            raise ValueError(f"count must not exceed {_MAX_UUID_COUNT}")
        # uuid.uuid4() returns a UUID object; str(...) yields canonical form:
        # xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
        uuids = [str(uuid.uuid4()) for _ in range(requested_count)]
        if count == 1:
            return {"uuid": uuids[0]}
        return {"uuids": uuids, "count": len(uuids)}


class UUIDToolkit(Toolkit):
    def __init__(self):
        tools = [UuidV4Tool()]
        super().__init__(
            name="uuid",
            title="uuid",
            description="Generate uuids",
            tools=tools,
        )
