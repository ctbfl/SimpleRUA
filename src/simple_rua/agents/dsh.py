import errno
import json
import os
from pathlib import Path

from .base import Harness, Launch, Opening


class DeepSeek(Harness):
    name = "dsh"
    session_env = ("DEEPSEEK_API_KEY",)

    def prepare(self, opening: Opening) -> Launch:
        env = self.environment()
        test_url = self.test_url
        patch = self.home / "robot.patch.yml"
        patch.write_text(json.dumps(dsh_profile(self.robot(opening), self.model, test_url)))
        env["DSH_HOME"] = str(self.home/".dsh")
        # DSH syncs every ancestor of DSH_HOME, including read-only mount points.
        unsupported = [str(p) for p in self.home.parents if not supports_directory_sync(p)]
        if unsupported:
            env["SIMPLE_RUA_UNSYNCABLE_DIRS"] = json.dumps(unsupported)
            env["NODE_OPTIONS"] = "--import=" + Path(__file__).with_name("dsh_nfs.mjs").as_uri()
        if test_url:
            env["FIXTURE_KEY"] = "local-fixture"
        else:
            env["DEEPSEEK_API_KEY"] = os.environ["DEEPSEEK_API_KEY"]
        argv = ["dsh", "headless", "--patch", str(patch), "--json", "--approval-policy", "never", opening.prompt()]
        return Launch(argv, env, "robot_paths")

    @staticmethod
    def events(event):
        if event["type"] == "text":
            yield dict(event="message", text=event["text"])
        elif event["type"] in ("error", "turn.failed") or event.get("is_error"):
            yield dict(event="agent.error", info=event)

    @staticmethod
    def shutdown_warning(first, info, code):
        sid = first.get("sessionId")
        return (first.get("type") == "session" and sid and code == 0
                and info == {"type": "error", "message": f'session "{sid}": flush on a closed handle'})


def supports_directory_sync(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
        return True
    except OSError as error:
        if error.errno != errno.EINVAL:
            raise
        return False
    finally:
        os.close(fd)


def dsh_profile(robot, model, test_url=None):
    disabled = """tool-bash tool-pwsh tool-jobs tool-fs tool-fs-search tool-skill upstream-skills
        agent-instructions tool-agent-team tool-subagent-control tool-subagent tool-subagent-fork
        tool-workflow tool-web tool-todo tool-goal web-search-deepseek web-deepseek-api
        web-fetch-http mcp-resources session-title-llm""".split()
    plugins = [dict(id="mcp-robot", name="@deepseek-ai/dsh-mcp-client",
                    config=dict(**robot, serverName="robot", transport="stdio", toolCallTimeoutMs=95000))]
    patches = []
    provider = "deepseek-official"
    if test_url:
        provider = "pilot-fixture"
        route = dict(api="openai-completions", apiKeyEnv="FIXTURE_KEY", baseURL=test_url+"/v1",
                     models=[dict(id=model, name=model, input=["text", "image"], contextWindow=200000)])
        patches.append(dict(id="llm-pi-ai",
                            config=dict(providers={provider:route})))
    return patches + [dict(id=name, disabled=True) for name in disabled] + [
        dict(id="agent-default-model", config=dict(provider=provider, model=model)),
        dict(insert=plugins)]
