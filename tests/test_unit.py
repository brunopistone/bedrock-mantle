"""
Unit tests for Amazon Bedrock Mantle CLI.

These tests require no credentials and make no API calls - they cover the
endpoint/region helpers, the authentication precedence in create_client(),
and shell completion script generation.

Run with: uv run pytest tests/ -v -m unit
"""

import click
import pytest

from main import (
    create_client,
    extract_response_text,
    generate_completion,
    mantle_base_url,
    region_from_base_url,
)

AUTH_ENV_VARS = [
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_PROFILE",
]


@pytest.fixture
def clean_env(monkeypatch):
    """Remove auth-related env vars so tests are not affected by .env or the shell."""
    for var in AUTH_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


class FakeSession:
    """Minimal stand-in for a boto3 Session."""

    def __init__(self, region_name=None, profile_name=None):
        self.region_name = region_name
        self.profile_name = profile_name


@pytest.fixture
def fake_aws(monkeypatch):
    """
    Patch the AWS entry points so no boto3 session or token minting happens.

    Returns a dict recording the profile requested and the region used to mint.
    """
    calls = {}

    def _build_aws_session(profile):
        calls["profile"] = profile
        return FakeSession(region_name=calls.get("session_region"), profile_name=profile)

    def _mint_bedrock_token(session, region):
        calls["mint_region"] = region
        return "minted-token"

    monkeypatch.setattr("main.build_aws_session", _build_aws_session)
    monkeypatch.setattr("main.mint_bedrock_token", _mint_bedrock_token)
    return calls


# =============================================================================
# Endpoint / Region Helpers
# =============================================================================


@pytest.mark.unit
class TestEndpointHelpers:
    """Tests for region_from_base_url() and mantle_base_url()."""

    @pytest.mark.parametrize(
        ("base_url", "expected"),
        [
            ("https://bedrock-mantle.us-east-1.api.aws/v1", "us-east-1"),
            ("https://bedrock-mantle.eu-central-1.api.aws/v1", "eu-central-1"),
            ("https://bedrock-mantle.ap-northeast-1.api.aws", "ap-northeast-1"),
            ("https://bedrock-runtime.us-east-1.amazonaws.com", None),
            ("http://localhost:8080/v1", None),
        ],
    )
    def test_region_from_base_url(self, base_url, expected):
        assert region_from_base_url(base_url) == expected

    def test_mantle_base_url(self):
        assert mantle_base_url("us-west-2") == "https://bedrock-mantle.us-west-2.api.aws/v1"

    def test_round_trip(self):
        assert region_from_base_url(mantle_base_url("sa-east-1")) == "sa-east-1"


# =============================================================================
# Authentication Precedence
# =============================================================================


@pytest.mark.unit
@pytest.mark.usefixtures("clean_env")
class TestCreateClientAuth:
    """Tests for the authentication precedence in create_client()."""

    def test_api_key_and_base_url(self, monkeypatch, fake_aws):
        """A static API key with an explicit endpoint never touches AWS."""
        monkeypatch.setenv("OPENAI_API_KEY", "static-key")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://bedrock-mantle.us-east-1.api.aws/v1")

        client = create_client()

        assert client.api_key == "static-key"
        assert str(client.base_url).rstrip("/") == "https://bedrock-mantle.us-east-1.api.aws/v1"
        assert fake_aws == {}

    def test_api_key_builds_endpoint_from_region(self, monkeypatch, fake_aws):
        """Without OPENAI_BASE_URL the endpoint is built from AWS_REGION."""
        monkeypatch.setenv("OPENAI_API_KEY", "static-key")
        monkeypatch.setenv("AWS_REGION", "eu-west-1")

        client = create_client()

        assert client.api_key == "static-key"
        assert str(client.base_url).rstrip("/") == "https://bedrock-mantle.eu-west-1.api.aws/v1"
        assert fake_aws == {}

    def test_profile_takes_precedence_over_api_key(self, monkeypatch, fake_aws):
        """--profile mints a token even when OPENAI_API_KEY is set."""
        monkeypatch.setenv("OPENAI_API_KEY", "static-key")
        monkeypatch.setenv("AWS_REGION", "us-east-2")

        client = create_client(profile="my-profile")

        assert client.api_key == "minted-token"
        assert fake_aws["profile"] == "my-profile"
        assert fake_aws["mint_region"] == "us-east-2"

    def test_no_api_key_falls_back_to_credential_chain(self, monkeypatch, fake_aws):
        """With no API key, the default credential chain is used."""
        monkeypatch.setenv("OPENAI_BASE_URL", "https://bedrock-mantle.us-west-2.api.aws/v1")

        client = create_client()

        assert client.api_key == "minted-token"
        assert fake_aws["profile"] is None
        assert fake_aws["mint_region"] == "us-west-2"

    def test_region_falls_back_to_profile_config(self, fake_aws):
        """The region configured for the profile is used when the env has none."""
        fake_aws["session_region"] = "ap-south-1"

        client = create_client(profile="my-profile")

        assert fake_aws["mint_region"] == "ap-south-1"
        assert str(client.base_url).rstrip("/") == "https://bedrock-mantle.ap-south-1.api.aws/v1"

    def test_missing_region_raises(self, fake_aws):
        """No region anywhere is a clear error, not a malformed endpoint."""
        with pytest.raises(click.ClickException, match="Could not determine an AWS region"):
            create_client(profile="my-profile")


# =============================================================================
# Response Text Extraction
# =============================================================================


class FakeContent:
    def __init__(self, text):
        self.text = text


class FakeOutput:
    def __init__(self, *texts):
        self.content = [FakeContent(t) for t in texts]


class FakeResponse:
    def __init__(self, output_text, output):
        self.output_text = output_text
        self.output = output


@pytest.mark.unit
class TestExtractResponseText:
    """Tests for extract_response_text()."""

    def test_prefers_output_text(self):
        response = FakeResponse("direct text", [FakeOutput("nested")])

        assert extract_response_text(response) == "direct text"

    def test_falls_back_to_nested_output_when_empty(self):
        response = FakeResponse("", [FakeOutput("part one ", "part two")])

        assert extract_response_text(response) == "part one part two"


# =============================================================================
# Shell Completion
# =============================================================================


@pytest.mark.unit
class TestCompletion:
    """Tests for completion script generation."""

    @pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
    def test_generate_completion(self, shell):
        script = generate_completion(shell)

        assert "_BEDROCK_MANTLE_COMPLETE" in script
        assert "bedrock-mantle" in script

    def test_generate_completion_unsupported_shell(self):
        with pytest.raises(click.ClickException, match="Unsupported shell"):
            generate_completion("powershell")

    def test_completion_command_prints_script(self, run_cli_no_auth):
        result = run_cli_no_auth(["completion", "bash"])

        assert result.exit_code == 0
        assert "_BEDROCK_MANTLE_COMPLETE" in result.output

    def test_completion_command_rejects_unknown_shell(self, run_cli_no_auth):
        result = run_cli_no_auth(["completion", "powershell"])

        assert result.exit_code != 0
