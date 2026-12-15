"""Thin MCP stdio adapter for a running environment."""
import json
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP, Image
from mcp.types import CallToolResult, TextContent

from .bridge import request


def create_server(root, tools):
    server = FastMCP("robot", log_level="WARNING")

    def image(reply):
        return Image(path=root / reply["image"])

    def move(tool, **args):
        reply = request(root, tool, **args)
        return CallToolResult(content=[TextContent(type="text", text=json.dumps(reply["data"])),
                                       image(reply).to_image_content()])

    def run(cmd: str) -> dict:
        """Run bash in this episode's work directory. $OBS has read-only images.
        Python 3, NumPy and Pillow are available. No network. Limit 30s, 64 KiB output.
        """
        return request(root, "run", cmd=cmd)["data"]

    def view_image(path: str) -> Image:
        """Show a PNG. Use a work-relative path or an absolute path in work or obs."""
        return image(request(root, "view_image", path=path))

    def observe() -> Image:
        """Return the latest RGB frame from the recording camera."""
        return image(request(root, "observe"))

    def observe_goal() -> Image:
        """Return the reference image for this task."""
        return image(request(root, "observe_goal"))

    def get_robot_state() -> dict:
        """Read current robot measurements and joint limits."""
        return request(root, "get_robot_state")["data"]

    def solve_ik(x: float, y: float, z: float, yaw: float | None = None,
                 quat_wxyz: list[float] | None = None) -> dict:
        """Solve a TCP pose without moving. Use yaw degrees or a unit quaternion [qw,qx,qy,qz]."""
        return request(root, "solve_ik", x=x, y=y, z=z, yaw=yaw, quat_wxyz=quat_wxyz)["data"]

    def move_j(points: list[list[float]]) -> CallToolResult:
        """Interpolate absolute joint waypoints in radians. Returns final state and RGB."""
        return move("move_j", points=points)

    def move_l(points: list[list[float]]) -> CallToolResult:
        """Follow straight TCP segments [x,y,z,qw,qx,qy,qz]. Returns final state and RGB."""
        return move("move_l", points=points)

    def move_xyzyaw(points: list[list[float]]) -> CallToolResult:
        """Follow top-down TCP segments [x,y,z,yaw_degrees]. Returns final state and RGB."""
        return move("move_xyzyaw", points=points)

    def gripper(width: float) -> CallToolResult:
        """Set total finger gap in metres. Returns measured state and RGB."""
        return move("gripper", width=width)

    for func in (run, view_image, observe, observe_goal, get_robot_state, solve_ik,
                 move_j, move_l, move_xyzyaw, gripper):
        if func.__name__ in tools:
            server.add_tool(func)
    return server


if __name__ == "__main__":
    create_server(Path(sys.argv[1]), sys.argv[2:]).run()
