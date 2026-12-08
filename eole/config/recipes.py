"""Schemas for recipe orchestration settings, distinct from model run configs."""

from typing import Literal

from pydantic import Field

from eole.config.config import Config


class Qwen38ValidationConfig(Config):
    recipe_type: Literal["qwen38_validation"] = Field(description="Recipe name. Must be ``qwen38_validation``.")
    model_path: str = Field(description="Converted checkpoint, or HuggingFace model directory, being validated.")
    output_dir: str = Field(description="Directory the validation report and logs are written to.")
    baseline_config: str = Field(description="Predict config used for the baseline run.")
    mtp_config: str = Field(description="Predict config used for the multi-token-prediction run.")
    server_config: str = Field(description="Serve config the validation server is started with.")
    model_id: str = Field(description="Model name sent in requests and reported in the results.")
    port: int = Field(default=5010, ge=1, le=65535, description="Port the validation server listens on.")
    claude: bool = Field(default=False, description="Also run the Claude Code comparison against the same server.")


class LiveCodeBenchConfig(Config):
    recipe_type: Literal["livecodebench"] = Field(description="Recipe name. Must be ``livecodebench``.")
    upstream_dir: str = Field(description="Upstream LiveCodeBench checkout that provides the test cases.")
    output_dir: str = Field(description="Directory the generated tasks and results are written to.")
    release_version: Literal["release_v1", "release_v2", "release_v3", "release_v4", "release_v5", "release_v6"] = (
        Field(description="LiveCodeBench release whose task set is evaluated.")
    )
    start_date: str | None = Field(default=None, description="First task date to include (inclusive, ``YYYY-MM-DD``).")
    end_date: str | None = Field(default=None, description="Last task date to include (inclusive, ``YYYY-MM-DD``).")
    limit: int | None = Field(
        default=None, ge=1, description="Evaluate only the first N selected tasks (``null`` evaluates all of them)."
    )
    base_url: str = Field(description="OpenAI-compatible endpoint of the server being benchmarked.")
    model_id: str = Field(description="Model name sent in requests.")
    max_tokens: int = Field(default=8192, ge=1, description="Maximum number of tokens generated per task.")
    request_timeout: int = Field(default=1800, ge=1, description="Seconds to wait for a single generation request.")
    num_process_evaluate: int = Field(default=2, ge=1, description="Worker processes that run the test cases.")
    test_timeout: int = Field(default=6, ge=1, description="Seconds allowed for each test case.")
