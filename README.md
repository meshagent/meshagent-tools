# [Meshagent](https://www.meshagent.com)

## MeshAgent Tools
The ``meshagent.tools`` package bundles reusable tool and toolkit abstractions plus a set of out of the box MeshAgent toolkits. 

### ToolContext and BaseTool
The ``ToolContext`` tracks the caller and optional "on-behalf-of" participant. Tools that actually need a room should require a ``RoomToolContext`` or use a room-bound ``Toolkit``. The ``BaseTool`` defines metadata used by all tools such as name and description. 

### Tool and Toolkit
A ``Tool`` encapsulates a single operation with an input JSON schema. Each tool implements an ``execute`` function where you define the logic for the tool. The ``Toolkit`` groups tools together and can enforce rules or descriptions.

### Response Types
Response types specify the output that a tool should return. This helps the tool and agent know how to handle the response appropriately. Response types include: ``JsonChunk``, ``TextChunk``, and ``FileChunk``.

```Python Python
from meshagent.tools import FunctionTool, Toolkit, ToolContext
from meshagent.api.messaging import TextChunk

class MyNewTool(FunctionTool):
    def __init__(self):
        super().__init__(
            name="my_new_tool",
            title="A sample tool", 
            description="The tool skeleton",
            input_schema={
                "type":"object",
                "additionalProperties": False,
                "required": [...],
                "properties": {...}
            }
        )
    async def execute(self, ctx:ToolContext, sample_parameter:str):
        # tool logic
        return TextChunk(text="Tool logic complete")
    
class MyNewToolkit(Toolkit):
    def __init__(self):
        super().__init__(
            name="my_new_toolkit", 
            title="An example toolkit", 
            description="The toolkit skeleton", 
            tools=[MyNewTool])


```

### Built-in Toolkits
Some of the built-in MeshAgent toolkits include: 
- ``StorageToolkit``: Provides file operations (read, write, list, etc.)
- ``DocumentAuthoringToolkit``: Defines tools for manipulating Mesh documents (create document, add element, remove element, etc.)

### Local storage mounts

`StorageToolLocalMount` confines filesystem operations to its configured file or
directory root. Configured root aliases are resolved when the toolkit is created.
Symlinks beneath that root are rejected, including links to other locations inside
the root. Directory listings include link names and their own metadata without
following their targets. Writes can still create missing roots and parent directories.

Python local mounts require POSIX descriptor-relative filesystem operations and
fail closed on Windows. Use the Rust toolkit for local mounts on Windows; room
storage mounts remain available in both implementations. A local `file://` download
URL is checked when issued; it does not protect a later external consumer against
filesystem changes after issuance.

---
### Learn more about MeshAgent on our website or check out the docs for additional examples!

**Website**: [www.meshagent.com](https://www.meshagent.com/)

**Documentation**: [docs.meshagent.com](https://docs.meshagent.com/)

---
