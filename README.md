# bedrock-mantle

A CLI for exploring [Amazon Bedrock OpenAI-compatible APIs](https://docs.aws.amazon.com/bedrock/latest/userguide/bedrock-mantle.html).

Amazon Bedrock now supports **OpenAI-compatible APIs** through Project Mantle:

- **Use familiar APIs** - Same endpoints and formats you know from OpenAI
- **Drop-in compatibility** - Existing OpenAI SDK code works with minimal changes
- **New capabilities** - Stateful conversations and background processing for long-running tasks

This CLI is an **exploration tool** to help you understand and test these new endpoints.

## Quick Start

```bash
# Install
uv tool install .

# Configure (get your API key from AWS console)
export OPENAI_BASE_URL=https://bedrock-mantle.us-east-1.api.aws/v1
export OPENAI_API_KEY=your-amazon-bedrock-api-key

# Start chatting
bedrock-mantle chat --model openai.gpt-oss-120b
```

Example session:

```
Starting chat session
  Model: openai.gpt-oss-120b
  API: Responses API
  Streaming: enabled
  Background: disabled

Type /quit or /q to exit, /clear to reset conversation
------------------------------------------------------------

You: What is the capital of France?
Assistant: The capital of France is Paris.

You: /quit
Goodbye!
```

## Two APIs, Different Strengths

Amazon Bedrock Mantle offers two OpenAI-compatible APIs:

### Responses API (Default)

**Stateful conversations** - The server remembers context automatically.

```bash
bedrock-mantle chat --model openai.gpt-oss-120b
```

The Responses API maintains conversation state server-side using `previous_response_id`. You don't need to send the full conversation history with each request.

**Background processing** - For complex tasks that take time:

```bash
bedrock-mantle chat --model openai.gpt-oss-120b --background
```

When enabled, requests are queued and processed asynchronously. The CLI polls for completion, which is useful for:

- Complex reasoning tasks that may take minutes
- Avoiding connection timeouts
- Building reliable async workflows

### Chat Completions API

**Stateless and simple** - You manage conversation history client-side.

```bash
bedrock-mantle chat --model openai.gpt-oss-120b --completions
```

Choose this when you need:

- Full control over conversation context
- Zero Data Retention (ZDR) compliance
- Maximum compatibility with existing OpenAI code

### Feature Comparison

| Feature               | Responses API              | Chat Completions API    |
| --------------------- | -------------------------- | ----------------------- |
| Model Support         | GPT-5.x, Grok, Gemma 4     | gpt-oss, GLM, Qwen, DeepSeek, Kimi, Mistral, Nemotron, MiniMax, Gemma 3 |
| State Management      | Server-side (stateful)     | Client-side (stateless) |
| Background Processing | ✓ Supported                | ✗ Not available         |
| ZDR Compatible        | ✗ Stores data ~30 days     | ✓ No data stored        |
| Conversation Context  | Automatic via ID           | Manual history          |
| Cancel Request        | ✓ Supported                | ✗ Not available         |

Model support is **disjoint**, not a subset: each model is served on exactly one
route and the wrong route returns HTTP 400. Claude is on a third route
(`/anthropic/v1/messages`) that this CLI does not implement.

## Installation

```bash
# Recommended: install as a uv tool
uv tool install .

# Or for development
uv sync

# Or using pip
pip install -e .
```

### Shell Completion

Enable tab completion for commands and options. Install it permanently for new shells:

```bash
bedrock-mantle completion bash --install   # or: zsh, fish
```

Then open a new shell (or `source` your profile). To enable it for the current
shell without installing, evaluate the script directly:

```bash
eval "$(bedrock-mantle completion bash)"
```

## Configuration

The endpoint URL is always required:

```bash
export OPENAI_BASE_URL=https://bedrock-mantle.us-east-1.api.aws/v1
```

For authentication, you have two options.

### Option 1: Bedrock API key

```bash
export OPENAI_API_KEY=your-amazon-bedrock-api-key
```

Get your API key from the [Amazon Bedrock console](https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html).

### Option 2: AWS profile / credentials

Authenticate with standard AWS credentials (no API key needed). The CLI mints a
short-term Bedrock token (valid ~12h) from your credentials on the fly:

```bash
# Use a named profile explicitly:
bedrock-mantle list-models --profile my-profile

# Or rely on the default credential chain (AWS_PROFILE, SSO, env vars, etc.):
export AWS_PROFILE=my-profile
bedrock-mantle list-models
```

When using AWS credentials, `OPENAI_BASE_URL` is optional — the endpoint is built
automatically from the region (`AWS_REGION`/`AWS_DEFAULT_REGION` or the profile's
configured region).

Authentication resolves in this order:

1. `--profile <name>` — mint a token from that AWS profile
2. `OPENAI_API_KEY` — a static Bedrock API key
3. Default AWS credential chain (honors `AWS_PROFILE`, SSO, env vars, etc.)

The region is taken from `AWS_REGION` / `AWS_DEFAULT_REGION`, or inferred from
the `OPENAI_BASE_URL` endpoint.

### Using a `.env` file

Or create a `.env` file (the CLI loads it automatically):

```bash
cp .env.example .env
# Edit .env with your values
```

## Commands

### List Models

```bash
bedrock-mantle list-models

# Only the models served on one route
bedrock-mantle list-models --route chat_completions
bedrock-mantle list-models --route responses
bedrock-mantle list-models --route anthropic
```

Each model is reported with the route that serves it.

### Chat Options

The API must match the model's route, or the request fails with HTTP 400. The CLI
checks this up front and tells you which flag to change.

```bash
# Responses API with streaming (default) - for a responses-route model
bedrock-mantle chat --model openai.gpt-5.6-terra

# Chat Completions API - required for gpt-oss, GLM, Qwen, DeepSeek, ...
bedrock-mantle chat --model openai.gpt-oss-120b --completions

# Background processing (Responses API only)
bedrock-mantle chat --model openai.gpt-5.6-terra --background

# Disable streaming
bedrock-mantle chat --model openai.gpt-oss-120b --completions --no-stream

# Custom system prompt
bedrock-mantle chat --model openai.gpt-oss-120b --completions --system "You are a pirate"
```

### In-Chat Commands

- `/quit` or `/q` - Exit
- `/clear` - Reset conversation
- `/status` - Show current settings

### API Info

```bash
bedrock-mantle info
```

## Available Models

A model is served on **exactly one** route. Sending it to another returns HTTP 400
(`model 'x' isn't supported on this route`), so check the route before choosing an
API. `list-models` reports it per model.

| Route                   | Count\* | Families                                                              |
| ----------------------- | ------: | --------------------------------------------------------------------- |
| `/v1/chat/completions`  |      38 | gpt-oss, GLM, Qwen, DeepSeek, Kimi, Mistral, Nemotron, MiniMax, Gemma 3 |
| `/openai/v1/responses`  |      11 | GPT-5.x, xAI Grok, Gemma 4                                             |
| `/anthropic/v1/messages`|       6 | Claude — not implemented by this CLI                                   |

\* us-east-1, and it will drift as models are added.

The split does not follow provider. Two vendors are split internally, by
generation or by licence:

```
google.gemma-3-*  chat_completions      google.gemma-4-*  responses
openai.gpt-oss-*  chat_completions      openai.gpt-5.*    responses
```

For Claude, use the Converse API on `bedrock-runtime` (see the `bedrock` CLI) or
call `/anthropic/v1/messages` directly.

Use `list-models` to see all available models in your region.

## Development

```bash
# Install dependencies
uv sync

# Run tests (requires credentials in .env or as env vars)
uv run pytest tests/ -v

# Run only the unit tests (no credentials needed)
uv run pytest tests/ -v -m unit

# Lint and format
uv run ruff check . --fix
uv run ruff format .

# Run all pre-commit checks
uv run pre-commit run --all-files
```

## License

MIT
