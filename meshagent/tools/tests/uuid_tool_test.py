import pytest
from uuid import UUID
from jsonschema import ValidationError

from meshagent.api.messaging import JsonContent
from meshagent.tools import ToolContext
from meshagent.tools.multi_tool import MultiTool
from meshagent.tools.uuid import UuidV4Tool, UUIDToolkit


@pytest.mark.asyncio
async def test_uuid_tool_direct_execute_matches_python_count_coercion() -> None:
    tool = UuidV4Tool()
    context = ToolContext(caller=object())

    assert "uuid" in await tool.execute(context, count=1)
    assert "uuid" in await tool.execute(context, count=True)
    assert "uuid" in await tool.execute(context, count=1.0)

    for count in (None, 0, False, "", [], {}):
        result = await tool.execute(context, count=count)
        assert set(result) == {"uuids", "count"}
        assert len(result["uuids"]) == 1
        assert result["count"] == 1

    numeric_string = await tool.execute(context, count=" 3 ")
    assert len(numeric_string["uuids"]) == 3
    assert numeric_string["count"] == 3

    one_string = await tool.execute(context, count="1")
    assert set(one_string) == {"uuids", "count"}
    assert len(one_string["uuids"]) == 1
    assert one_string["count"] == 1

    float_count = await tool.execute(context, count=2.7)
    assert len(float_count["uuids"]) == 2
    assert float_count["count"] == 2

    negative = await tool.execute(context, count=-1)
    assert negative == {"uuids": [], "count": 0}

    with pytest.raises(ValueError, match="invalid literal for int"):
        await tool.execute(context, count="bad")
    with pytest.raises(TypeError, match="not 'list'"):
        await tool.execute(context, count=[1])


def test_uuid_toolkit_schema_remains_strict_for_openai() -> None:
    toolkit = UUIDToolkit()
    [tool] = toolkit.tools
    assert tool.name == "uuid_v4"
    assert (tool.input_schema or {}).get("required") == ["count"]
    assert tool.input_schema["properties"]["count"]["maximum"] == 1000


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1001, 10**30, " 1001 ", "1000000000000", 1e30])
async def test_uuid_tool_rejects_before_generating(count, monkeypatch) -> None:
    def unexpected_generation():
        pytest.fail("an oversized request must not generate any UUIDs")

    monkeypatch.setattr("meshagent.tools.uuid.uuid.uuid4", unexpected_generation)
    with pytest.raises(ValueError, match="^count must not exceed 1000$"):
        await UuidV4Tool().execute(ToolContext(caller=object()), count=count)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["full", "content_types", "none"])
async def test_uuid_toolkit_cannot_bypass_limit(mode, monkeypatch) -> None:
    def unexpected_generation():
        pytest.fail("an oversized toolkit request must not generate any UUIDs")

    monkeypatch.setattr("meshagent.tools.uuid.uuid.uuid4", unexpected_generation)
    error = ValidationError if mode == "full" else ValueError
    with pytest.raises(error, match="1000"):
        await UUIDToolkit().invoke(
            context=ToolContext(caller=object()),
            name="uuid_v4",
            input=JsonContent(json={"count": 1001}),
            validation_mode=mode,
        )


@pytest.mark.asyncio
async def test_uuid_multitool_cannot_bypass_limit(monkeypatch) -> None:
    def unexpected_generation():
        pytest.fail("an oversized composed request must not generate any UUIDs")

    monkeypatch.setattr("meshagent.tools.uuid.uuid.uuid4", unexpected_generation)
    with pytest.raises(ValueError, match="^count must not exceed 1000$"):
        await MultiTool(tools=[UuidV4Tool()]).execute(
            context=ToolContext(caller=object()), uuid_v4={"count": 1001}
        )


@pytest.mark.asyncio
async def test_uuid_tool_accepts_boundary_and_recovers_after_rejection() -> None:
    toolkit = UUIDToolkit()
    context = ToolContext(caller=object())
    with pytest.raises(ValueError, match="1000"):
        await toolkit.tools[0].execute(context, count=1001)

    result = await toolkit.invoke(
        context=context, name="uuid_v4", input=JsonContent(json={"count": 1000})
    )
    assert isinstance(result, JsonContent)
    assert result.json["count"] == 1000
    values = result.json["uuids"]
    assert len(values) == len(set(values)) == 1000
    assert all(
        str(UUID(value)) == value and UUID(value).version == 4 for value in values
    )
    assert "uuid" in await toolkit.tools[0].execute(context, count=1)
