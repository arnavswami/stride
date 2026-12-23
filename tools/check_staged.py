"""Local pre-commit check. Never print staged content or paths."""
import re
import subprocess
import sys


def git(*args):
    return subprocess.check_output(["git", *args])


def check():
    paths = git("diff", "--cached", "--name-only", "--no-renames",
                "--diff-filter=ACMT", "-z").split(b"\0")[:-1]
    if not paths:
        return
    ignored = subprocess.run(
        ["git", "check-ignore", "--no-index", "-z", "--stdin"],
        input=b"\0".join(paths) + b"\0", stdout=subprocess.DEVNULL,
    )
    if ignored.returncode != 1:
        sys.exit("Commit blocked. Check for staged ignored files or Git errors.")

    patterns = [
        rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----",
        rb"(?:gh[pousr]_|github_pat_|sk-|xox[baprs]-|AIza|AKIA|ASIA|rpa_)[\w-]{16,}",
        rb"(?i)\b[a-z][\w+.-]*://[^\s/:]+:[^\s/]+@",
        rb"""(?i)(?:api[_-]?key|token|secret|password|passwd|access_key_id)["']?\s*[:=]\s*["']?[^\s"'$]{6,}""",
        rb"(?i)bearer\s+[\w.-]{12,}",
    ]
    for path in paths:
        blob = git("cat-file", "blob", b":" + path)
        if any(re.search(pattern, blob) for pattern in patterns):
            sys.exit("Commit blocked. Review staged files for possible credentials.")


if __name__ == "__main__":
    check()
