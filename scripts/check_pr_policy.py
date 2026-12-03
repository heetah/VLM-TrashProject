"""Read only PR metadata; never execute pull-request code in a privileged workflow."""

import json
import os
import re
from pathlib import Path

TOPIC = re.compile(r"^(feature|fix|chores|docs|test|refactor|perf)/[a-z0-9][a-z0-9-]*$")


def validate(event: dict, repository: str):
    pr = event["pull_request"]
    base, head = pr["base"], pr["head"]
    if base["repo"]["full_name"] != repository:
        raise ValueError("unexpected target repository")
    if head.get("repo", {}).get("full_name") != repository:
        raise ValueError("Phase-01 requires same-repository topic branches")
    if base["ref"] == "main":
        if head["ref"] != "develop/Phase-01":
            raise ValueError("main accepts only develop/Phase-01 via PR")
    elif base["ref"] == "develop/Phase-01":
        if not TOPIC.fullmatch(head["ref"]):
            raise ValueError("develop requires a feature/fix/chores/docs/test/refactor/perf branch")
    else:
        raise ValueError("unsupported integration target")


if __name__ == "__main__":
    validate(
        json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()),
        os.environ["GITHUB_REPOSITORY"],
    )
    print("PR branch policy passed")
