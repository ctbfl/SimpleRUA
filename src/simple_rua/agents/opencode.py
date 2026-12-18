"""OpenCode v2 private CLI sessions with only the episode's robot MCP tools."""
import json

from .base import Harness, Launch, Opening


class OpenCode(Harness):
    name = "opencode"

    def prepare(self, opening: Opening) -> Launch:
        env = self.environment()
        env.update(XDG_DATA_HOME=str(self.home / ".local/share"), XDG_STATE_HOME=str(self.home / ".local/state"),
                   OPENCODE_DISABLE_PROJECT_CONFIG="1", OPENCODE_DISABLE_AUTOUPDATE="1")
        robot = self.robot(opening)
        server = dict(type="local", command=[robot["command"], *robot["args"]], environment=robot["env"],
                      protocol="legacy", codemode=False)
        permissions = [dict(action="*", resource="*", effect="deny")]
        permissions.extend(dict(action=f"robot_{tool}", resource="*", effect="allow") for tool in opening.tools)
        config = dict(share="disabled", update="disable", snapshots=False, permissions=permissions,
                      media=dict(image=dict(auto_resize=False)),
                      agents=dict(robot=dict(mode="primary", description="Operate the robot")),
                      mcp=dict(servers=dict(robot=server)))
        if self.test_url:
            if self.model != "fixture/vision":
                raise ValueError("OpenCode fixture requires --model fixture/vision")
            env.update(OPENCODE_DISABLE_MODELS_FETCH="1", OPENCODE_DISABLE_FREE_MODELS="1")
            config["providers"] = dict(fixture=dict(
                package="@ai-sdk/openai-compatible", settings=dict(baseURL=self.test_url + "/v1", apiKey="local-fixture"),
                models=dict(vision=dict(capabilities=dict(input=["text", "image"], output=["text"], tools=True)))))
        path = self.home / ".config/opencode/opencode.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config))
        argv = ["opencode", "--standalone", "run", "--model", self.model, "--agent", "robot",
                "--title", "SimpleRUA", "--format", "json"]
        for image in opening.images:
            argv.extend(["--file", image])
        return Launch([*argv, "--", opening.prompt(attachments=True)], env, "attachments")

    @staticmethod
    def events(event):
        if event["type"] == "error":
            yield dict(event="agent.error", info=event)
        elif event["type"] == "text":
            yield dict(event="message", text=event["part"]["text"])
