"""Thin MCP stdio adapter for a running environment."""
import json
import sys
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP, Image
from mcp.types import CallToolResult, TextContent
from pydantic import BaseModel, Field

from .bridge import request


class Move(BaseModel, extra="forbid", strict=True, allow_inf_nan=False):
    tool: Literal["move_j", "move_l", "move_xyzyaw"]
    points: list[list[float]] = Field(min_length=1)


class Grip(BaseModel, extra="forbid", strict=True, allow_inf_nan=False):
    tool: Literal["gripper"]
    width: float


def create_server(root, tools):
    server = FastMCP("robot", log_level="WARNING")

    def image(reply):
        return Image(path=root / reply["image"])

    def observation(tool, **args):
        reply = request(root, tool, **args)
        text = json.dumps(reply["data"], separators=(",", ":"), allow_nan=False)
        return CallToolResult(content=[TextContent(type="text", text=text),
                                       image(reply).to_image_content()])

    def run(cmd: str) -> dict:
        """Run bash in this episode's work directory. $OBS has read-only images.
        Python 3, NumPy and Pillow are available. No network. Limit 30s, 64 KiB output.
        """
        return request(root, "run", cmd=cmd)["data"]

    def view_image(path: str) -> Image:
        """Show a PNG relative to work, including an observation's ../obs/ image_path."""
        return image(request(root, "view_image", path=path))

    def observe() -> CallToolResult:
        """Get a fresh camera image, its relative image_path and matching robot state."""
        return observation("observe")

    def observe_goal() -> CallToolResult:
        """Review the fixed goal image and its relative image_path."""
        return observation("observe_goal")

    def get_robot_spec() -> dict:
        """Read fixed robot specifications, coordinate conventions and limits."""
        return request(root, "get_robot_spec")["data"]

    def get_robot_state() -> dict:
        """Read current robot measurements without an image (scripted policies)."""
        return request(root, "get_robot_state")["data"]

    def solve_ik(x: float, y: float, z: float, yaw: float | None = None,
                 quat_wxyz: list[float] | None = None) -> dict:
        """Solve a TCP pose without moving. Use yaw degrees or a unit quaternion [qw,qx,qy,qz]."""
        return request(root, "solve_ik", x=x, y=y, z=z, yaw=yaw, quat_wxyz=quat_wxyz)["data"]

    def move_j(points: list[list[float]]) -> CallToolResult:
        """Interpolate absolute joint waypoints in radians. Returns final state and RGB."""
        return observation("move_j", points=points)

    def move_l(points: list[list[float]]) -> CallToolResult:
        """Follow straight TCP segments [x,y,z,qw,qx,qy,qz]. Returns final state and RGB."""
        return observation("move_l", points=points)

    def move_xyzyaw(points: list[list[float]]) -> CallToolResult:
        """Follow top-down TCP segments [x,y,z,yaw_degrees]. Returns final state and RGB."""
        return observation("move_xyzyaw", points=points)

    def gripper(width: float) -> CallToolResult:
        """Set total finger gap in metres. Returns measured state and RGB."""
        return observation("gripper", width=width)

    def execute(actions: Annotated[list[Move | Grip], Field(min_length=1)]) -> CallToolResult:
        """Run primitives in order after validating the list. Stop on failure. Return one final observation.
        Prefer single calls when you need intermediate feedback. Example actions:
        [{"tool":"move_xyzyaw","points":[[0,0,0.12,0]]},{"tool":"gripper","width":0}]
        """
        return observation("execute", actions=[a.model_dump() for a in actions])

    for func in (run, view_image, observe, observe_goal, get_robot_spec, get_robot_state, solve_ik,
                 move_j, move_l, move_xyzyaw, gripper, execute):
        if func.__name__ in tools:
            server.add_tool(func)
    return server


if __name__ == "__main__":
    create_server(Path(sys.argv[1]), sys.argv[2:]).run()
