import pytest

from scripts.check_pr_policy import validate
from scripts.configure_github import protection, trusted_event_policy, verify

REPO = "heetah/VLM-TrashProject"


def event(base, head, repo=REPO):
    return {
        "pull_request": {
            "base": {"ref": base, "repo": {"full_name": REPO}},
            "head": {"ref": head, "repo": {"full_name": repo}},
        }
    }


@pytest.mark.parametrize("branch", ["feature/video-packet", "fix/pts", "chores/ci"])
def test_topic_into_develop(branch):
    validate(event("develop/Phase-01", branch), REPO)


def test_only_develop_can_release():
    validate(event("main", "develop/Phase-01"), REPO)


@pytest.mark.parametrize(
    "base,head,repo",
    [
        ("main", "feature/bypass", REPO),
        ("main", "fix/hotfix", REPO),
        ("main", "develop/Phase-01", "someone/fork"),
        ("develop/Phase-01", "main", REPO),
        ("develop/Phase-01", "feature/", REPO),
        ("develop/Phase-01", "feature/bad;command", REPO),
        ("other", "feature/test", REPO),
    ],
)
def test_invalid_routes(base, head, repo):
    with pytest.raises(ValueError):
        validate(event(base, head, repo), REPO)


def test_protection_does_not_allow_admin_bypass():
    config = protection("enforced")
    assert config["enforce_admins"]
    assert {c["context"] for c in config["required_status_checks"]["checks"]} == {
        "quality",
        "branch-policy",
    }
    with pytest.raises(AssertionError):
        verify({"enforce_admins": {"enabled": False}}, config)


def test_target_event_permission_is_scoped_to_trusted_workflow():
    policy = trusted_event_policy()
    assert policy["conditions"]["workflow_path"] == {
        "include": [".github/workflows/pr-policy.yml"],
        "exclude": [],
    }
    assert policy["rules"][0]["parameters"]["allowed_events"] == ["pull_request_target"]
