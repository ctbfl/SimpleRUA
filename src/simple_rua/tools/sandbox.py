"""Run an untrusted command in one rollout. Requires Linux Landlock and user systemd."""

import ctypes
import errno
import os
from pathlib import Path
import socket
import stat
import struct
import subprocess
import sys
import tempfile


# Default-deny. In particular, Landlock alone does not cover chmod, xattrs, timestamps
# or connections to local sockets. Leave those, /proc inspection and networking out.
SYSCALLS = """
@basic-io @io-event @signal @timer
access faccessat faccessat2 getcwd chdir fchdir getdents getdents64
open openat openat2 creat newfstatat stat lstat fstat statx statfs fstatfs
mkdir mkdirat rmdir rename renameat renameat2 unlink unlinkat symlink symlinkat
link linkat ftruncate truncate fcntl flock fsync fdatasync fadvise64
pipe pipe2 sendfile copy_file_range
clone vfork fork wait4 waitid uname sysinfo getrusage getcpu madvise mremap
ioctl prctl landlock_create_ruleset landlock_add_rule landlock_restrict_self
"""
PROPERTIES = (
    "NoNewPrivileges=yes", "SystemCallArchitectures=native",
    "SystemCallFilter=" + " ".join(SYSCALLS.split()), "SystemCallErrorNumber=EOPNOTSUPP",
    "SystemCallFilter=~prlimit64", "RestrictNamespaces=yes",
    "TasksMax=32", "MemoryMax=1G", "RuntimeMaxSec=30s", "TimeoutStopSec=2s",
    "LimitFSIZE=64M", "LimitCORE=0", "UMask=0077",
)


def _restrict(work, obs):
    # Linux x86-64 syscall numbers, with Landlock ABI 6 signal and IPC scopes.
    if os.uname().machine != "x86_64":
        raise RuntimeError("This sandbox requires Linux x86-64")
    libc = ctypes.CDLL(None, use_errno=True)

    def syscall(number, *args):
        rv = libc.syscall(number, *args)
        if rv < 0:
            e = ctypes.get_errno()
            raise OSError(e, f"Landlock syscall {number}: {os.strerror(e)}")
        return rv

    pr_get_no_new_privs, pr_get_seccomp = 39, 21
    if (libc.prctl(pr_get_no_new_privs, 0, 0, 0, 0) != 1 or
            libc.prctl(pr_get_seccomp, 0, 0, 0, 0) != 2):
        raise RuntimeError("Missing no_new_privs or seccomp filter")
    if syscall(444, 0, 0, 1) < 6:
        raise RuntimeError("Landlock ABI 6+ required")
    # Handle all file rights through IOCTL_DEV. Only work permits mutations.
    all_fs = (1 << 16) - 1
    execute, write, read, listing = 1, 2, 4, 8
    # No character/block devices, named sockets or device ioctls.
    writable = all_fs & ~((1 << 6) | (1 << 9) | (1 << 11) | (1 << 15))
    attrs = struct.pack("=QQQ", all_fs, 0, 3)
    rules = syscall(444, attrs, len(attrs), 0)
    for path, rights in (
        (work, writable), (obs, read | listing),
        ("/usr/bin", execute | read | listing),
        ("/usr/lib", execute | read | listing),
        ("/etc/ld.so.cache", read), ("/dev/null", read | write),
    ):
        fd = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            if stat.S_ISLNK(os.fstat(fd).st_mode):
                raise ValueError(f"Unexpected symlink at {path}")
            syscall(445, rules, 1, struct.pack("=Qi", rights, fd), 0)
        finally:
            os.close(fd)
    syscall(446, rules, 0)
    os.close(rules)
    # Run these checks inside the single-threaded helper, before any agent code.
    for operation in (lambda: os.listdir(work.parent), lambda: open(__file__, "rb"),
                      lambda: tempfile.TemporaryFile(dir=obs), socket.socket,
                      lambda: socket.socket(socket.AF_UNIX)):
        try:
            operation()
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EPERM, errno.EOPNOTSUPP):
                raise
        else:
            raise RuntimeError("Sandbox allowed a forbidden operation")


def run(root: Path, cmd: str) -> dict:
    """The command arrives on stdin, never as a systemd argument or environment value."""
    args = ["/usr/bin/systemd-run", "--user", "--quiet", "--pipe", "--wait", "--collect"]
    args += ["--property=" + prop for prop in PROPERTIES]
    args += ["/usr/bin/python3", "-ISB", str(Path(__file__).resolve()), str(root.resolve())]
    env = {"PATH": "/usr/bin", "XDG_RUNTIME_DIR": f"/run/user/{os.getuid()}"}
    with tempfile.TemporaryFile(dir=root) as log:
        result = subprocess.run(args, input=cmd.encode(), stdout=log, stderr=subprocess.STDOUT,
                                env=env, timeout=40)
        log.seek(0)
        data = log.read(65537)
    return {"exit_code": result.returncode, "output": data[:65536].decode(errors="replace"),
            "truncated": len(data) > 65536}


def read_image(root: Path, path: str) -> bytes:
    """Read from work or obs, opening every component relative to a pinned directory."""
    p = Path(path)
    if p.is_absolute():
        raise ValueError("Use a relative PNG path in work or ../obs")
    parts = p.parts[1:] if p.parts[:2] == ("..", "obs") else ("work", *p.parts)
    if len(parts) < 2 or ".." in parts:
        raise ValueError("Images must be in work or ../obs")
    flags = os.O_NOFOLLOW | os.O_RDONLY
    parent = os.open(root, flags | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            child = os.open(part, flags | os.O_DIRECTORY, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(parts[-1], flags | os.O_NONBLOCK, dir_fd=parent)
    finally:
        os.close(parent)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Expected a regular PNG without hard links")
        data = f.read(16 * 1024 * 1024 + 1)
    if len(data) > 16 * 1024 * 1024 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Expected a PNG of at most 16 MiB")
    return data


def check(root: Path) -> None:
    """Exercise the actual command boundary before exposing run to an agent."""
    result = run(root, 'set -e; ls "$OBS" >/dev/null; f=$(mktemp); echo ok > "$f"; cat "$f"; rm "$f"')
    if result["exit_code"] or result["output"].strip() != "ok":
        raise RuntimeError(f"Sandbox preflight failed (check the user systemd journal): {result}")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    work, obs = root / "work", root / "obs"
    _restrict(work, obs)
    os.chdir(work)
    env = dict(PATH="/usr/bin", HOME=str(work), TMPDIR=str(work), OBS=str(obs),
               LANG="C.UTF-8", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1")
    os.execve("/usr/bin/bash", ["bash", "--noprofile", "--norc", "-c", sys.stdin.read()], env)
