"""Config precedence regressions from the Neon/Sol reviews of 37be3d6.

* ``codex_gpt55_autoraise_enabled`` was missing from ENV_FIELD_SPECS, so a
  plugin setting (plugins.entries.hermes-lcm.settings) was silently ignored.
* A malformed env value (``LCM_CONTEXT_THRESHOLD=abc``) still hid a valid
  plugin setting: from_plugin_context skipped any field whose env key existed.
* Non-finite floats were accepted: ``inf`` disables the sweep deadline and
  ``NaN`` clamps to zero.
"""

import logging

import pytest

from hermes_lcm.config import ENV_FIELD_SPECS, LCMConfig


class _Ctx:
    def __init__(self, settings):
        self._settings = settings

    def get_config(self, key, default=None):
        return self._settings.get(key, default)


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    for spec in ENV_FIELD_SPECS:
        monkeypatch.delenv(spec.env_key, raising=False)


def _write_yaml(tmp_path, text):
    home = tmp_path / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(text)


def test_codex_autoraise_is_a_declared_setting():
    assert "codex_gpt55_autoraise_enabled" in {spec.name for spec in ENV_FIELD_SPECS}


def test_codex_autoraise_plugin_setting_applies():
    config = LCMConfig.from_plugin_context(_Ctx({"codex_gpt55_autoraise_enabled": False}))
    assert config.codex_gpt55_autoraise_enabled is False
    assert config.config_sources["codex_gpt55_autoraise_enabled"] == (
        "plugin_config:codex_gpt55_autoraise_enabled"
    )


def test_codex_autoraise_plugin_setting_beats_hermes_yaml(tmp_path):
    _write_yaml(tmp_path, "compression:\n  codex_gpt55_autoraise: true\n")
    assert LCMConfig.from_env().codex_gpt55_autoraise_enabled is True
    config = LCMConfig.from_plugin_context(_Ctx({"codex_gpt55_autoraise_enabled": "off"}))
    assert config.codex_gpt55_autoraise_enabled is False


def test_codex_autoraise_valid_env_beats_plugin(monkeypatch):
    monkeypatch.setenv("LCM_CODEX_GPT55_AUTORAISE_ENABLED", "false")
    config = LCMConfig.from_plugin_context(_Ctx({"codex_gpt55_autoraise_enabled": True}))
    assert config.codex_gpt55_autoraise_enabled is False
    assert config.config_sources["codex_gpt55_autoraise_enabled"] == (
        "env:LCM_CODEX_GPT55_AUTORAISE_ENABLED"
    )


def test_codex_autoraise_lcm_yaml_key_applies(tmp_path):
    _write_yaml(
        tmp_path,
        "compression:\n  codex_gpt55_autoraise: true\ncontext:\n  lcm:\n    codex_gpt55_autoraise_enabled: false\n",
    )
    assert LCMConfig.from_env().codex_gpt55_autoraise_enabled is False


def test_malformed_env_falls_through_to_plugin_setting(monkeypatch, caplog):
    monkeypatch.setenv("LCM_CONTEXT_THRESHOLD", "abc")
    with caplog.at_level(logging.WARNING):
        config = LCMConfig.from_plugin_context(_Ctx({"context_threshold": 0.61}))
    assert config.context_threshold == 0.61
    assert config.config_sources["context_threshold"] == "plugin_config:context_threshold"
    assert any("LCM_CONTEXT_THRESHOLD" in w for w in config.config_source_warnings)
    assert "LCM_CONTEXT_THRESHOLD" in caplog.text


@pytest.mark.parametrize(
    ("env_key", "field", "bad", "plugin_value"),
    [
        ("LCM_LEAF_CHUNK_TOKENS", "leaf_chunk_tokens", "lots", 9_000),
        ("LCM_THRESHOLD_FULL_SWEEP_PARALLELISM", "threshold_full_sweep_parallelism", "x", 3),
        ("LCM_THRESHOLD_FULL_SWEEP_ENABLED", "threshold_full_sweep_enabled", "maybe", True),
        ("LCM_THRESHOLD_FULL_SWEEP_MAX_SECONDS", "threshold_full_sweep_max_seconds", "soon", 90.0),
    ],
)
def test_malformed_env_falls_through_for_uniform_fields(monkeypatch, env_key, field, bad, plugin_value):
    monkeypatch.setenv(env_key, bad)
    config = LCMConfig.from_plugin_context(_Ctx({field: plugin_value}))
    assert getattr(config, field) == plugin_value
    assert config.config_sources[field] == f"plugin_config:{field}"
    assert any(env_key in w for w in config.config_source_warnings)


def test_malformed_env_without_plugin_keeps_yaml(monkeypatch, tmp_path):
    _write_yaml(tmp_path, "context:\n  lcm:\n    leaf_chunk_tokens: 7000\n")
    monkeypatch.setenv("LCM_LEAF_CHUNK_TOKENS", "lots")
    assert LCMConfig.from_plugin_context(_Ctx({})).leaf_chunk_tokens == 7000


def test_valid_env_still_beats_plugin(monkeypatch):
    monkeypatch.setenv("LCM_CONTEXT_THRESHOLD", "0.72")
    config = LCMConfig.from_plugin_context(_Ctx({"context_threshold": 0.44}))
    assert config.context_threshold == 0.72


@pytest.mark.parametrize("bad", ["inf", "-inf", "nan", "Infinity", "NaN"])
def test_non_finite_env_float_rejected(monkeypatch, bad):
    monkeypatch.setenv("LCM_THRESHOLD_FULL_SWEEP_MAX_SECONDS", bad)
    monkeypatch.setenv("LCM_SUMMARY_SPEND_WINDOW_SECONDS", bad)
    monkeypatch.setenv("LCM_CONTEXT_THRESHOLD", bad)
    config = LCMConfig.from_env()
    assert config.threshold_full_sweep_max_seconds == LCMConfig().threshold_full_sweep_max_seconds
    assert config.summary_spend_window_seconds == LCMConfig().summary_spend_window_seconds
    assert config.context_threshold == LCMConfig().context_threshold
    assert sum("ignored" in w for w in config.config_source_warnings) >= 3


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), "inf", "nan"])
def test_non_finite_plugin_float_rejected(bad):
    config = LCMConfig.from_plugin_context(_Ctx({"threshold_full_sweep_max_seconds": bad}))
    assert config.threshold_full_sweep_max_seconds == LCMConfig().threshold_full_sweep_max_seconds
    assert any("threshold_full_sweep_max_seconds" in w for w in config.config_source_warnings)


# Unquoted ``inf``/``nan``/``1e999``: the fallback YAML parser (no PyYAML, as
# in CI) keeps them as strings that a plain float() accepts, and PyYAML reads
# ``.inf``/``.nan`` as floats. Either way only a finite-float check rejects them.
@pytest.mark.parametrize("bad", ["inf", "nan", "-inf", "1e999", ".inf", ".nan"])
def test_non_finite_yaml_float_rejected(tmp_path, bad):
    _write_yaml(tmp_path, f"context:\n  lcm:\n    threshold_full_sweep_max_seconds: {bad}\n")
    config = LCMConfig.from_env()
    assert config.threshold_full_sweep_max_seconds == LCMConfig().threshold_full_sweep_max_seconds
