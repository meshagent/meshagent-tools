from .tool import LocalRoomTool
from .toolkit import ToolContext, Toolkit
from typing import Any, Optional
import json
import pyarrow as pa
from meshagent.api.room_server_client import (
    decode_records,
    DatasetSqlQuery,
    DatasetSqlStatement,
    SqlTableReference,
    RoomClient,
)
from meshagent.tools.strict_schema import ensure_strict_json_schema

import logging

logger = logging.getLogger("dataset_toolkit")


def _render_dataset_prompt_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str, separators=(",", ":"))


def _render_dataset_prompt(prompt: str, row: dict[str, Any]) -> str:
    rendered = []
    index = 0
    while index < len(prompt):
        char = prompt[index]
        if char == "{":
            if index + 1 < len(prompt) and prompt[index + 1] == "{":
                rendered.append("{")
                index += 2
                continue
            end = prompt.find("}", index + 1)
            if end == -1:
                raise ValueError("unmatched '{' in dataset prompt")
            placeholder = prompt[index + 1 : end]
            if not placeholder or any(marker in placeholder for marker in "{}[]!.:"):
                raise ValueError(
                    f"unsupported dataset prompt placeholder: {placeholder!r}"
                )
            if placeholder not in row:
                raise KeyError(placeholder)
            rendered.append(_render_dataset_prompt_value(row[placeholder]))
            index = end + 1
            continue
        if char == "}":
            if index + 1 < len(prompt) and prompt[index + 1] == "}":
                rendered.append("}")
                index += 2
                continue
            raise ValueError("unmatched '}' in dataset prompt")
        rendered.append(char)
        index += 1
    return "".join(rendered)


_EXPRESSION_JSON_SCHEMA = {
    "type": "object",
    "required": ["expression"],
    "additionalProperties": False,
    "properties": {
        "expression": {
            "type": "string",
            "description": "a DataFusion / Lance SQL expression",
        }
    },
}


_JSON_SCALAR_VALUE_SCHEMA: dict[str, Any] = {
    "anyOf": [
        {"type": "string"},
        {"type": "number"},
        {"type": "boolean"},
        {"type": "null"},
    ]
}

_JSON_VALUE_SCHEMA: dict[str, Any] = {
    "anyOf": [
        {
            "type": "object",
            "additionalProperties": _JSON_SCALAR_VALUE_SCHEMA,
        },
        {
            "type": "array",
            "items": _JSON_SCALAR_VALUE_SCHEMA,
        },
        {"type": "string"},
        {"type": "number"},
        {"type": "boolean"},
        {"type": "null"},
    ]
}


def _wrapped_dataset_value_json_schema(
    *,
    wrapper: str,
    payload_schema: dict[str, Any],
) -> dict[str, Any]:
    return {
        "type": "object",
        "required": [wrapper],
        "additionalProperties": False,
        "properties": {
            wrapper: payload_schema,
        },
    }


type DatasetToolSchemaValue = pa.DataType | pa.Field
type DatasetToolSchema = dict[str, DatasetToolSchemaValue] | pa.Schema


def _normalize_dataset_tool_schema(
    schema: DatasetToolSchema,
) -> dict[str, DatasetToolSchemaValue]:
    if isinstance(schema, pa.Schema):
        return {field.name: field for field in schema}
    return schema


def _dataset_rows(table: pa.Table) -> list[dict[str, Any]]:
    return table.to_pylist()


def _describe_schema_value(name: str, value: DatasetToolSchemaValue) -> str:
    if isinstance(value, pa.Field):
        return f"column {name} => {value}"
    return f"column {name} => {value}"


def _tool_input_schema_for_data_type(
    schema_value: DatasetToolSchemaValue,
    *,
    allow_expression: bool = False,
) -> dict[str, Any]:
    if isinstance(schema_value, pa.Field):
        data_type = schema_value.type
        nullable = schema_value.nullable
    else:
        data_type = schema_value
        nullable = True

    variants = list[dict[str, Any]]()
    if pa.types.is_binary(data_type) or pa.types.is_large_binary(data_type):
        variants.append(
            _wrapped_dataset_value_json_schema(
                wrapper="binary",
                payload_schema={
                    "type": "string",
                    "description": "a base64 encoded byte string",
                },
            )
        )
    elif pa.types.is_date(data_type):
        variants.append(
            _wrapped_dataset_value_json_schema(
                wrapper="date",
                payload_schema={
                    "type": "string",
                    "description": "an ISO formatted date string",
                },
            )
        )
    elif pa.types.is_timestamp(data_type):
        variants.append(
            _wrapped_dataset_value_json_schema(
                wrapper="timestamp",
                payload_schema={
                    "type": "string",
                    "description": "an ISO formatted timestamp string",
                },
            )
        )
    elif data_type == pa.uuid():
        variants.append(
            _wrapped_dataset_value_json_schema(
                wrapper="uuid",
                payload_schema={
                    "type": "string",
                    "description": "a UUID string",
                },
            )
        )
    elif (
        pa.types.is_list(data_type)
        or pa.types.is_large_list(data_type)
        or pa.types.is_fixed_size_list(data_type)
    ):
        variants.append(
            _wrapped_dataset_value_json_schema(
                wrapper="list",
                payload_schema={"type": "array", "items": _JSON_VALUE_SCHEMA},
            )
        )
    elif pa.types.is_struct(data_type):
        variants.append(
            _wrapped_dataset_value_json_schema(
                wrapper="struct",
                payload_schema={
                    "type": "object",
                    "additionalProperties": _JSON_VALUE_SCHEMA,
                },
            )
        )
    elif hasattr(pa, "json_") and data_type == pa.json_():
        variants.append(
            _wrapped_dataset_value_json_schema(
                wrapper="json",
                payload_schema=_JSON_VALUE_SCHEMA,
            )
        )
    elif pa.types.is_boolean(data_type):
        variants.append({"type": "boolean"})
    elif pa.types.is_integer(data_type) or pa.types.is_floating(data_type):
        variants.append({"type": "number"})
    elif pa.types.is_string(data_type) or pa.types.is_large_string(data_type):
        variants.append({"type": "string"})
    else:
        variants.append(_JSON_VALUE_SCHEMA)
    if allow_expression:
        variants.append(_EXPRESSION_JSON_SCHEMA)
    if nullable:
        variants.append({"type": "null"})
    if len(variants) == 1:
        return variants[0]
    return {"anyOf": variants}


def _normalize_dataset_tool_record(record: dict[str, Any]) -> dict[str, Any]:
    return decode_records([record])[0]


def _normalize_dataset_tool_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return decode_records(rows)


class _DatasetTool(LocalRoomTool):
    def __init__(self, **kwargs: Any) -> None:
        input_schema = kwargs.get("input_schema")
        if input_schema is not None:
            kwargs["input_schema"] = ensure_strict_json_schema(input_schema)
        super().__init__(**kwargs)


class ListTablesTool(_DatasetTool):
    def __init__(self, *, room: RoomClient):
        input_schema = {
            "type": "object",
            "required": [],
            "additionalProperties": False,
            "properties": {},
        }

        super().__init__(
            room=room,
            name="list_tables",
            title="list tables",
            description="list the tables in the room",
            input_schema=input_schema,
        )

    async def execute(self, context: ToolContext):
        del context
        return {"tables": await self.room.datasets.list_tables()}


class InsertRowsTool(_DatasetTool):
    def __init__(
        self,
        *,
        room: RoomClient,
        table: str,
        schema: dict[str, DatasetToolSchemaValue],
        namespace: Optional[list[str]] = None,
    ):
        self.table = table
        self.namespace = namespace

        input_schema = {
            "type": "object",
            "required": [],
            "additionalProperties": False,
            "properties": {},
        }

        for k, v in schema.items():
            input_schema["required"].append(k)
            input_schema["properties"][k] = _tool_input_schema_for_data_type(
                v,
                allow_expression=True,
            )

        super().__init__(
            room=room,
            name=f"insert_{table}_rows",
            title=f"insert {table} rows",
            description=f"insert rows into the {table} table",
            input_schema={
                "type": "object",
                "required": ["rows"],
                "additionalProperties": False,
                "properties": {"rows": {"type": "array", "items": input_schema}},
            },
        )

    async def execute(self, context: ToolContext, *, rows):
        del context
        await self.room.datasets.insert(
            table=self.table,
            records=_normalize_dataset_tool_rows(rows),
            namespace=self.namespace,
        )


class DeleteRowsTool(_DatasetTool):
    def __init__(
        self,
        *,
        room: RoomClient,
        table: str,
        schema: dict[str, DatasetToolSchemaValue],
        namespace: Optional[list[str]] = None,
    ):
        self.table = table
        self.namespace = namespace

        input_schema = {
            "type": "object",
            "required": [],
            "additionalProperties": False,
            "properties": {},
        }

        for k, v in schema.items():
            input_schema["required"].append(k)
            input_schema["properties"][k] = _tool_input_schema_for_data_type(v)

        super().__init__(
            room=room,
            name=f"delete_{table}_rows",
            title=f"delete {table} rows",
            description=f"delete from {table} where rows match the specified values (specify null for a column to exclude it from the search)",
            input_schema=input_schema,
        )

    async def execute(self, context: ToolContext, **values):
        del context
        search = {}

        for k, v in values.items():
            if v is not None:
                search[k] = v
        if search:
            search = _normalize_dataset_tool_record(search)

        await self.room.datasets.delete(
            table=self.table,
            where=search if len(search) > 0 else None,
            namespace=self.namespace,
        )
        return {"ok": True}


class UpdateTool(_DatasetTool):
    def __init__(
        self,
        *,
        room: RoomClient,
        table: str,
        schema: dict[str, DatasetToolSchemaValue],
        namespace: Optional[list[str]] = None,
    ):
        self.table = table
        self.namespace = namespace

        columns = ""

        for k, v in schema.items():
            columns += _describe_schema_value(k, v)

        anyOf = []

        for k, v in schema.items():
            anyOf.append(
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [k],
                    "properties": {
                        k: _tool_input_schema_for_data_type(
                            v,
                            allow_expression=True,
                        )
                    },
                }
            )

        input_schema = {
            "type": "object",
            "required": [
                "where",
                "values",
            ],
            "additionalProperties": False,
            "properties": {
                "where": {
                    "type": "string",
                    "description": f"a lance db compatible filter, columns are: {columns}",
                },
                "values": {
                    "type": "array",
                    "description": "a list of columns to update",
                    "items": {"anyOf": anyOf},
                },
            },
        }

        super().__init__(
            room=room,
            name=f"update_{table}_rows",
            title=f"update {table} rows",
            description=f"update {table} table where rows match the specified filter (with a lancedb compatible filter)",
            input_schema=input_schema,
        )

    async def execute(self, context: ToolContext, *, where: str, values: list[dict]):
        del context
        set = {}
        for value in values:
            for k, v in value.items():
                set[k] = v
        set = _normalize_dataset_tool_record(set)

        await self.room.datasets.update(
            table=self.table, where=where, values=set, namespace=self.namespace
        )

        return {"ok": True}


class SearchTool(_DatasetTool):
    def __init__(
        self,
        *,
        room: RoomClient,
        table: str,
        schema: dict[str, DatasetToolSchemaValue],
        namespace: Optional[list[str]] = None,
    ):
        self.table = table
        self.namespace = namespace

        query = {
            "type": "object",
            "required": [],
            "additionalProperties": False,
            "properties": {},
        }

        for k, v in schema.items():
            query["required"].append(k)
            query["properties"][k] = _tool_input_schema_for_data_type(v)

        input_schema = {
            "type": "object",
            "required": ["query", "limit", "offset", "select"],
            "additionalProperties": False,
            "properties": {
                "query": query,
                "select": {
                    "type": "array",
                    "description": f"the columns to return, available columns: {','.join(schema.keys())}",
                    "items": {
                        "type": "string",
                    },
                },
                "limit": {"type": "integer"},
                "offset": {"type": "integer"},
            },
        }

        super().__init__(
            room=room,
            name=f"search_{table}",
            title=f"search {table}",
            description=f"search {table} table for rows with the specified values (specify null for a column to exclude it from the search)",
            input_schema=input_schema,
        )

    async def execute(
        self,
        context: ToolContext,
        query: object,
        limit: int,
        offset: int,
        select: list[str],
    ):
        del context
        search = {}

        for k, v in query.items():
            if v is not None:
                search[k] = v
        if search:
            search = _normalize_dataset_tool_record(search)

        return {
            "rows": _dataset_rows(
                await self.room.datasets.search(
                    select=select,
                    table=self.table,
                    where=search if len(search) > 0 else None,
                    namespace=self.namespace,
                    offset=offset,
                    limit=limit,
                )
            )
        }


class LLMSearchTool(_DatasetTool):
    def __init__(
        self,
        *,
        room: RoomClient,
        table: str,
        schema: dict[str, DatasetToolSchemaValue],
        namespace: Optional[list[str]] = None,
    ):
        self.table = table
        self.namespace = namespace

        query = {
            "type": "object",
            "required": [],
            "additionalProperties": False,
            "properties": {},
        }

        for k, v in schema.items():
            query["required"].append(k)
            query["properties"][k] = _tool_input_schema_for_data_type(v)

        input_schema = {
            "type": "object",
            "required": ["query", "limit", "offset", "select"],
            "additionalProperties": False,
            "properties": {
                "query": query,
                "select": {
                    "type": "array",
                    "description": f"the columns to return, available columns: {','.join(schema.keys())}",
                    "items": {
                        "type": "string",
                    },
                },
                "limit": {"type": "integer"},
                "offset": {"type": "integer"},
            },
        }

        super().__init__(
            room=room,
            name=f"search_{table}",
            title=f"search {table}",
            description=f"search {table} table for rows with the specified values (specify null for a column to exclude it from the search)",
            input_schema=input_schema,
        )

    async def execute(
        self,
        context: ToolContext,
        query: object,
        limit: int,
        offset: int,
        select: list[str],
    ):
        del context
        search = {}

        for k, v in query.items():
            if v is not None:
                search[k] = v
        if search:
            search = _normalize_dataset_tool_record(search)

        return {
            "rows": _dataset_rows(
                await self.room.datasets.search(
                    select=select,
                    table=self.table,
                    where=search if len(search) > 0 else None,
                    namespace=self.namespace,
                    offset=offset,
                    limit=limit,
                )
            )
        }


class SpawnTaskForEachRow(_DatasetTool):
    def __init__(
        self,
        *,
        room: RoomClient,
        table: str,
        schema: dict[str, DatasetToolSchemaValue],
        prompt: str,
        queue: str,
        namespace: Optional[list[str]] = None,
        name: Optional[str] = None,
        title: Optional[str] = None,
        description: Optional[str] = None,
    ):
        self.table = table
        self.namespace = namespace
        self.queue = queue
        self.prompt = prompt

        query = {
            "type": "object",
            "required": [],
            "additionalProperties": False,
            "properties": {},
        }

        for k, v in schema.items():
            query["required"].append(k)
            query["properties"][k] = _tool_input_schema_for_data_type(v)

        input_schema = {
            "type": "object",
            "required": ["query", "limit", "offset", "select"],
            "additionalProperties": False,
            "properties": {
                "query": query,
                "select": {
                    "type": "array",
                    "description": f"the columns to return, available columns: {','.join(schema.keys())}",
                    "items": {
                        "type": "string",
                    },
                },
                "limit": {"type": "integer"},
                "offset": {"type": "integer"},
            },
        }

        super().__init__(
            room=room,
            name=name or f"spawn_task_for_each_{table}_row",
            title=title or f"Spawn task for each {table} row",
            description=description
            or f"for each result in {table} where rows match the specified values (specify null for a column to exclude it from the search), queue a worker task",
            input_schema=input_schema,
        )

    def make_message(self, *, context: ToolContext, row: dict):
        msg = {
            "prompt": _render_dataset_prompt(self.prompt, row),
            "row": row,
        }

        return msg

    async def execute(
        self,
        context: ToolContext,
        query: object,
        limit: int,
        offset: int,
        select: list[str],
    ):
        search = {}

        for k, v in query.items():
            if v is not None:
                search[k] = v
        if search:
            search = _normalize_dataset_tool_record(search)

        rows = _dataset_rows(
            await self.room.datasets.search(
                select=select,
                table=self.table,
                where=search if len(search) > 0 else None,
                namespace=self.namespace,
                offset=offset,
                limit=limit,
            )
        )

        logger.info(
            f"spawn_task_for_each_{self.table}_row matched {len(rows)}. adding items to the queue {self.queue}"
        )

        for row in rows:
            await self.room.queues.send(
                name=self.queue, message=self.make_message(context=context, row=row)
            )

        return f"added {len(rows)} items to the queue {self.queue}"


class CountTool(_DatasetTool):
    def __init__(
        self,
        *,
        room: RoomClient,
        table: str,
        schema: dict[str, DatasetToolSchemaValue],
        namespace: Optional[list[str]] = None,
    ):
        self.table = table
        self.namespace = namespace

        query = {
            "type": "object",
            "required": [],
            "additionalProperties": False,
            "properties": {},
        }

        input_schema = {
            "type": "object",
            "required": ["query"],
            "additionalProperties": False,
            "properties": {
                "query": query,
            },
        }

        for k, v in schema.items():
            query["required"].append(k)
            query["properties"][k] = _tool_input_schema_for_data_type(v)

        super().__init__(
            room=room,
            name=f"count_{table}",
            title=f"count_{table}",
            description=f"count matching rows in the {table} table",
            input_schema=input_schema,
        )

    async def execute(self, context: ToolContext, query: object):
        del context
        search = {}

        for k, v in query.items():
            if v is not None:
                search[k] = v
        if search:
            search = _normalize_dataset_tool_record(search)

        return {
            "rows": await self.room.datasets.count(
                table=self.table,
                where=search if len(search) > 0 else None,
                namespace=self.namespace,
            )
        }


class AdvancedSearchTool(_DatasetTool):
    def __init__(
        self,
        *,
        room: RoomClient,
        table: str,
        schema: dict[str, DatasetToolSchemaValue],
        namespace: Optional[list[str]] = None,
    ):
        self.table = table
        self.namespace = namespace

        columns = ""

        for k, v in schema.items():
            columns += f"{_describe_schema_value(k, v)}\n"

        input_schema = {
            "type": "object",
            "required": ["where"],
            "additionalProperties": False,
            "properties": {
                "where": {
                    "type": "string",
                    "description": f"a lance db compatible filter, columns are: {columns}",
                }
            },
        }

        super().__init__(
            room=room,
            name=f"advanced_search_{table}",
            title=f"advanced search {table}",
            description=f"advanced search {table} table with a lancedb compatible filter",
            input_schema=input_schema,
        )

    async def execute(self, context: ToolContext, *, where: str):
        del context
        return {
            "rows": _dataset_rows(
                await self.room.datasets.search(
                    table=self.table, where=where, namespace=self.namespace
                )
            )
        }


class AdvancedDeleteRowsTool(_DatasetTool):
    def __init__(
        self,
        *,
        room: RoomClient,
        table: str,
        schema: dict[str, DatasetToolSchemaValue],
        namespace: Optional[list[str]] = None,
    ):
        self.table = table
        self.namespace = namespace
        columns = ""

        for k, v in schema.items():
            columns += _describe_schema_value(k, v)

        input_schema = {
            "type": "object",
            "required": ["where"],
            "additionalProperties": False,
            "properties": {
                "where": {
                    "type": "string",
                    "description": f"a lance db compatible filter, columns are: {columns}",
                }
            },
        }

        super().__init__(
            room=room,
            name=f"advanced_delete_{table}",
            title=f"advanced delete {table}",
            description=f"advanced search {table} table with a lancedb compatible filter and delete the matching rows",
            input_schema=input_schema,
        )

    async def execute(self, context: ToolContext, *, where: str):
        del context
        await self.room.datasets.delete(
            table=self.table, where=where, namespace=self.namespace
        )
        return {"ok": True}


class ExecuteSqlTool(_DatasetTool):
    def __init__(
        self,
        *,
        room: RoomClient,
        namespace: Optional[list[str]] = None,
        read_only_tables: Optional[list[str]] = None,
    ):
        self.namespace = list(namespace) if namespace is not None else None
        self._read_only_tables = (
            tuple(read_only_tables) if read_only_tables is not None else None
        )

        super().__init__(
            room=room,
            name="execute_sql",
            title="execute SQL",
            description=(
                "execute a read-only DataFusion SQL query against the configured dataset tables."
                if read_only_tables is not None
                else "execute a DataFusion SQL query or statement against the room datasets. "
                "SELECT-like commands return rows; update, delete, DDL, and other statements return rows_affected."
            ),
            input_schema={
                "type": "object",
                "required": ["query"],
                "additionalProperties": False,
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "a read-only DataFusion SQL query"
                            if read_only_tables is not None
                            else "a DataFusion SQL query or statement"
                        ),
                    },
                    "params": {
                        "anyOf": [
                            {
                                "type": "object",
                                "additionalProperties": _JSON_VALUE_SCHEMA,
                            },
                            {"type": "null"},
                        ],
                        "description": "optional named parameter values encoded as a single JSON object",
                    },
                },
            },
        )

    async def execute(
        self,
        context: ToolContext,
        *,
        query: str,
        params: Optional[dict[str, Any]] = None,
    ):
        del context
        arrow_params = None
        if params:
            arrow_params = pa.Table.from_pylist(
                [_normalize_dataset_tool_record(params)]
            )

        if self._read_only_tables is not None:
            result = await self.room.datasets.open_read_only_sql_query(
                query=query,
                tables=[
                    SqlTableReference(name=table, namespace=self.namespace)
                    for table in self._read_only_tables
                ],
                params=arrow_params,
                namespace=self.namespace,
            )
        else:
            result = await self.room.datasets.execute_sql(
                query=query,
                params=arrow_params,
                namespace=self.namespace,
            )
        if isinstance(result, DatasetSqlStatement):
            return {
                "kind": "statement",
                "rows_affected": result.rows_affected,
            }
        if not isinstance(result, DatasetSqlQuery):
            raise TypeError(f"Unexpected SQL result type: {type(result).__name__}")

        try:
            tables = []
            batches = []
            async for chunk in self.room.datasets.read_sql_query(
                query_id=result.query_id,
            ):
                if isinstance(chunk, pa.Table):
                    tables.append(chunk)
                elif isinstance(chunk, pa.RecordBatch):
                    batches.append(chunk)
                else:
                    raise TypeError(
                        f"Unexpected SQL chunk type: {type(chunk).__name__}"
                    )
            if batches:
                tables.append(pa.Table.from_batches(batches, schema=result.schema))
            if len(tables) == 1:
                table = tables[0]
            elif tables:
                table = pa.concat_tables(tables)
            else:
                table = pa.Table.from_batches([], schema=result.schema)
            return {
                "kind": "query",
                "rows": _dataset_rows(table),
            }
        finally:
            await self.room.datasets.close_sql_query(query_id=result.query_id)


class DatasetToolkit(Toolkit):
    def __init__(
        self,
        *,
        tables: dict[str, DatasetToolSchema],
        read_only: bool = False,
        namespace: Optional[list[str]] = None,
        room: RoomClient,
    ):
        table_schemas = {
            table: _normalize_dataset_tool_schema(schema)
            for table, schema in tables.items()
        }
        tools = []
        tools.append(
            ExecuteSqlTool(
                room=room,
                namespace=namespace,
                read_only_tables=list(table_schemas) if read_only else None,
            )
        )

        for table, schema in table_schemas.items():
            if not read_only:
                tools.append(
                    InsertRowsTool(
                        room=room,
                        table=table,
                        schema=schema,
                        namespace=namespace,
                    )
                )
                tools.append(
                    UpdateTool(
                        room=room,
                        table=table,
                        schema=schema,
                        namespace=namespace,
                    )
                )
                # tools.append(
                #    DeleteRowsTool(table=table, schema=schema, namespace=namespace)
                # )
                tools.append(
                    AdvancedDeleteRowsTool(
                        room=room,
                        table=table,
                        schema=schema,
                        namespace=namespace,
                    )
                )

            tools.append(
                CountTool(room=room, table=table, schema=schema, namespace=namespace)
            )
            # tools.append(SearchTool(table=table, schema=schema, namespace=namespace))
            tools.append(
                AdvancedSearchTool(
                    room=room,
                    table=table,
                    schema=schema,
                    namespace=namespace,
                )
            )

        super().__init__(
            name="dataset",
            title="dataset",
            description="tools for interacting with meshagent datasets",
            room=room,
            tools=tools,
        )


async def make_dataset_toolkit(
    *,
    room: RoomClient,
    tables: list[str],
    read_only: bool,
    namespace: Optional[list[str]] = None,
) -> DatasetToolkit:
    table_schemas = {}
    for table in tables:
        table_schemas[table] = await room.datasets.inspect(
            table=table,
            namespace=namespace,
        )
    return DatasetToolkit(
        tables=table_schemas,
        read_only=read_only,
        namespace=namespace,
        room=room,
    )
