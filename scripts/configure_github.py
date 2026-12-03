"""Apply/verify branch protection using an admin-authenticated gh CLI.

No credentials in arguments or files. Dry-run is the default. Does not merge PRs.
Bootstrap protection requires candidate CI; final protection adds trusted base policy.
"""

import argparse
import json
import subprocess
from urllib.parse import quote

REPO = "heetah/VLM-TrashProject"


def trusted_event_policy():
    return {
        "name": "Allow trusted PR branch policy only",
        "enforcement": "active",
        "conditions": {
            "workflow_path": {"include": [".github/workflows/pr-policy.yml"], "exclude": []}
        },
        "rules": [
            {
                "type": "restrict_action_events",
                "parameters": {"allowed_events": ["pull_request_target"]},
            }
        ],
    }


def ensure_trusted_event_policy(apply=False):
    expected = trusted_event_policy()
    endpoint = f"repos/{REPO}/actions/policies"
    policies = api(endpoint)["policies"]
    matched = [p for p in policies if p["name"] == expected["name"]]
    if len(matched) > 1:
        raise ValueError("duplicate trusted event policies; review before applying")
    if not matched:
        if not apply:
            raise ValueError("trusted workflow event policy missing")
        actual = api(endpoint, "POST", expected)
    else:
        actual = api(f"{endpoint}/{matched[0]['id']}")
    for key in ("enforcement", "conditions", "rules"):
        if actual[key] != expected[key]:
            raise ValueError(f"trusted event policy differs: {key}; review manually")
    print("Verified workflow-scoped pull_request_target policy")


def protection(stage):
    return {
        "required_status_checks": {
            "strict": True,
            "checks": [
                {"context": name, "app_id": 15368}
                for name in (
                    "quality",
                    "branch-policy" if stage == "enforced" else "bootstrap-policy",
                )
            ],
        },
        "enforce_admins": True,
        "required_pull_request_reviews": {
            "dismiss_stale_reviews": True,
            "require_code_owner_reviews": False,
            "required_approving_review_count": 0,
        },
        "restrictions": None,
        "required_linear_history": False,
        "allow_force_pushes": False,
        "allow_deletions": False,
        "required_conversation_resolution": True,
    }


def api(path, method="GET", payload=None):
    cmd = ["gh", "api", "--method", method, path]
    if payload is not None:
        cmd += ["--input", "-"]
    result = subprocess.run(
        cmd,
        input=json.dumps(payload) if payload is not None else None,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout) if result.stdout else None


def verify(actual, expected):
    assert actual["enforce_admins"]["enabled"], "administrator enforcement disabled"
    assert actual["required_status_checks"]["strict"], "out-of-date branches can merge"
    observed = {(c["context"], c.get("app_id")) for c in actual["required_status_checks"]["checks"]}
    required = {(c["context"], c["app_id"]) for c in expected["required_status_checks"]["checks"]}
    assert required <= observed, "required CI checks missing or wrong app"
    assert "required_pull_request_reviews" in actual, "pull request requirement absent"
    assert not actual["allow_force_pushes"]["enabled"]
    assert not actual["allow_deletions"]["enabled"]
    assert actual["required_conversation_resolution"]["enabled"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["bootstrap", "enforced"], default="enforced")
    parser.add_argument("--branch", choices=["main", "develop/Phase-01"], action="append")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.stage == "enforced" and (args.apply or args.verify):
        ensure_trusted_event_policy(apply=args.apply)
    payload = protection(args.stage)
    for branch in args.branch or ["main", "develop/Phase-01"]:
        if not args.apply and not args.verify:
            print(json.dumps({"branch": branch, "protection": payload}, indent=2))
            continue
        endpoint = f"repos/{REPO}/branches/{quote(branch, safe='')}/protection"
        if args.apply:
            if args.stage == "enforced":
                # Fail closed if the trusted policy is not yet present on this base branch.
                ref = quote(branch, safe="")
                api(f"repos/{REPO}/contents/.github/workflows/pr-policy.yml?ref={ref}")
            api(endpoint, "PUT", payload)
        verify(api(endpoint), payload)
        print(f"Verified {branch}: {args.stage}")


if __name__ == "__main__":
    main()
