import json
import tempfile
import unittest
from pathlib import Path

from simple_rua.agents.agy_permissions import decide


class AntigravityPermissions(unittest.TestCase):
    def test_robot_opening_pair_and_same_session_media_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            home = root / "trace/home"
            config = home / ".gemini/config/mcp_config.json"
            config.parent.mkdir(parents=True)
            config.write_text(json.dumps({"mcpServers": {"robot": {"enabledTools": ["view_image"]}}}))
            image = home / ".gemini/antigravity-cli/brain/session/.system_generated/steps/3/media_0.png"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"\x89PNG\r\n\x1a\n")

            def decision(tool, path=image, session="session"):
                call = dict(name=tool, args={"Path": str(path)})
                return decide(home, dict(conversationId=session, toolCall=call))

            self.assertEqual(decision("mcp_robot_view_image"), "allow")
            self.assertEqual(decision("read_file"), "auto_approve")
            obs = root / "obs"
            obs.mkdir()
            for name in ("goal.png", "start.png", "secret.png"):
                path = obs / name
                path.write_bytes(image.read_bytes())
                self.assertEqual(decision("read_file", path), "deny" if name == "secret.png" else "auto_approve")
            (obs / "goal.png").unlink()
            (obs / "goal.png").symlink_to(obs / "secret.png")
            self.assertEqual(decision("read_file", obs / "goal.png"), "deny")
            self.assertEqual(decision("read_file", "../obs/start.png"), "deny")
            for name in ("mcp_robot_unlisted", "run_command", "write_file", "read_url_content"):
                self.assertEqual(decision(name), "deny")
            self.assertEqual(decision("read_file", session="other"), "deny")
            self.assertEqual(decision("read_file", config), "deny")
            link = image.with_name("media_1.png")
            link.symlink_to(image)
            self.assertEqual(decision("read_file", link), "deny")
            image.write_text("invalid")
            self.assertEqual(decision("read_file"), "deny")
