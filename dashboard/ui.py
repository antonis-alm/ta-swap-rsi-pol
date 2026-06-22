"""TA-Swap-RSI dashboard using the SDK TA template."""

from __future__ import annotations

from typing import Any

from almanak.framework.dashboard.templates import (
    get_rsi_config,
    prepare_ta_session_state,
    render_ta_dashboard,
)


def render_custom_dashboard(
    deployment_id: str,
    strategy_config: dict[str, Any],
    api_client: Any,
    session_state: dict[str, Any],
) -> None:
    config = get_rsi_config(
        period=int(strategy_config.get("rsi_length", 14)),
        overbought=float(strategy_config.get("upper_cross", 55)),
        oversold=float(strategy_config.get("lower_cross", 45)),
        timeframe=str(strategy_config.get("data_granularity") or "5m"),
    )
    config.base_token = str(strategy_config.get("base_token") or config.base_token)
    config.quote_token = str(strategy_config.get("quote_token") or config.quote_token)
    config.chain = str(strategy_config.get("chain") or config.chain)
    config.protocol = str(strategy_config.get("protocol") or config.protocol)

    session_state = prepare_ta_session_state(
        api_client,
        session_state=session_state,
        config=config,
        deployment_id=deployment_id,
    )

    render_ta_dashboard(deployment_id, strategy_config, session_state, config)
