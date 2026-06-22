import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


def _load_dashboard_ui_module():
    templates_module = ModuleType("almanak.framework.dashboard.templates")
    templates_module.get_rsi_config = lambda **kwargs: None
    templates_module.prepare_ta_session_state = lambda *args, **kwargs: {}
    templates_module.render_ta_dashboard = lambda *args, **kwargs: None
    sys.modules["almanak.framework.dashboard.templates"] = templates_module

    sys.modules.pop("dashboard.ui", None)
    return importlib.import_module("dashboard.ui")


def test_render_custom_dashboard_uses_ta_rsi_template_path() -> None:
    strategy_config = {
        "rsi_length": 21,
        "upper_cross": 60,
        "lower_cross": 40,
        "data_granularity": "15m",
        "base_token": "WMATIC",
        "quote_token": "USDC",
        "chain": "polygon",
        "protocol": "uniswap_v3",
    }
    initial_state = {"existing": "value"}
    api_client = object()
    config_obj = SimpleNamespace(
        base_token="ETH",
        quote_token="USDC",
        chain="base",
        protocol="uniswap_v3",
    )
    prepared_state = {"prepared": True}

    module = _load_dashboard_ui_module()

    with (
        patch.object(module, "get_rsi_config", return_value=config_obj) as mock_get_rsi_config,
        patch.object(module, "prepare_ta_session_state", return_value=prepared_state) as mock_prepare,
        patch.object(module, "render_ta_dashboard") as mock_render,
    ):
        module.render_custom_dashboard("dep-1", strategy_config, api_client, initial_state)

    mock_get_rsi_config.assert_called_once_with(
        period=21,
        overbought=60.0,
        oversold=40.0,
        timeframe="15m",
    )
    assert config_obj.base_token == "WMATIC"
    assert config_obj.quote_token == "USDC"
    assert config_obj.chain == "polygon"
    assert config_obj.protocol == "uniswap_v3"

    mock_prepare.assert_called_once_with(
        api_client,
        session_state=initial_state,
        config=config_obj,
        deployment_id="dep-1",
    )
    mock_render.assert_called_once_with("dep-1", strategy_config, prepared_state, config_obj)


def test_render_custom_dashboard_uses_defaults_when_keys_missing_or_none() -> None:
    strategy_config = {
        "rsi_length": 14,
        "upper_cross": 55,
        "lower_cross": 45,
        "data_granularity": None,
    }
    config_obj = SimpleNamespace(
        base_token="DEFAULT_BASE",
        quote_token="DEFAULT_QUOTE",
        chain="default-chain",
        protocol="default-protocol",
    )

    module = _load_dashboard_ui_module()

    with (
        patch.object(module, "get_rsi_config", return_value=config_obj) as mock_get_rsi_config,
        patch.object(module, "prepare_ta_session_state", return_value={}),
        patch.object(module, "render_ta_dashboard"),
    ):
        module.render_custom_dashboard("dep-2", strategy_config, object(), {})

    mock_get_rsi_config.assert_called_once_with(
        period=14,
        overbought=55.0,
        oversold=45.0,
        timeframe="5m",
    )
    assert config_obj.base_token == "DEFAULT_BASE"
    assert config_obj.quote_token == "DEFAULT_QUOTE"
    assert config_obj.chain == "default-chain"
    assert config_obj.protocol == "default-protocol"
