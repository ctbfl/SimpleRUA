"""Run a trusted Python baseline through the same MCP connection as a model."""
import asyncio
import json
import os
import signal
import sys
from importlib import import_module

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main(out, policy, *tools):
    # Let the MCP client reap its stdio server when the environment ends early.
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    module, name = policy.split(":")
    run = getattr(import_module(module), name)
    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-m", "simple_rua.tools.robot", out, *tools],
        env={"PYTHONPATH": os.environ["PYTHONPATH"], "TMPDIR": out},
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        advertised = {tool.name for tool in (await session.list_tools()).tools}
        if advertised != set(tools):
            raise RuntimeError(f"MCP advertised {advertised}, expected {tools}")

        async def call(name, **kwargs):
            # Drain the final reply before closing the MCP transport on a time limit.
            request = asyncio.create_task(session.call_tool(name, kwargs))
            try:
                result = await asyncio.shield(request)
            except asyncio.CancelledError:
                await request
                raise
            text = [x.text for x in result.content if x.type == "text"]
            if result.isError:
                raise RuntimeError(text)
            if text and json.loads(text[0]).get("motion") == "stalled":
                raise RuntimeError(text)
            return result

        def update(text):
            print(json.dumps({"type": "message", "text": text}), flush=True)

        await run(call, update)


if __name__ == "__main__":
    try:
        asyncio.run(main(*sys.argv[1:]))
    except asyncio.CancelledError:
        sys.exit(128 + signal.SIGTERM)
