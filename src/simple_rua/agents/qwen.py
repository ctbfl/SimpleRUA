import os

from .base import Harness, Launch, Opening, stream_json_events


class Qwen(Harness):
    name = "qwen"
    session_env = ("DASHSCOPE_API_KEY", "QWEN_BASE_URL")
    events = staticmethod(stream_json_events)

    def prepare(self, opening: Opening) -> Launch:
        env = self.environment()
        test_url = self.test_url
        env["OPENAI_API_KEY"] = "local-fixture" if test_url else os.environ["DASHSCOPE_API_KEY"]
        url = test_url + "/v1" if test_url else os.environ["QWEN_BASE_URL"]
        argv = ["qwen", "--bare", "--auth-type", "openai", "--openai-base-url", url, "--model", self.model,
                "--mcp-config", self.mcp_config(opening), "--core-tools", "none", "--exclude-tools",
                "edit", "get_goal", "notebook_edit", "read_file", "run_shell_command", "update_goal",
                "--allowed-tools", "mcp__robot", "--output-format", "stream-json", "--prompt", opening.prompt()]
        return Launch(argv, env, "robot_paths")
