"""Native CLI registry and the public adapter contract."""
from .base import Harness, Launch, Opening
from .agy import Antigravity
from .claude import Claude
from .codex import Codex
from .dsh import DeepSeek
from .qwen import Qwen

HARNESSES = {cls.name: cls for cls in (Codex, Claude, DeepSeek, Qwen, Antigravity)}
