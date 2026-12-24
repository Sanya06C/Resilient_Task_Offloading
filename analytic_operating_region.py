"""Closed-form operating-region, crossover, and energy-neutrality analysis.

Provides the theoretical foundation for conditional task offloading in MEC/IIoT:
1. Transmission-only and idle-adjusted UE-energy break-even capacities C*(d).
2. Stress-mapping sensitivity M*(alpha) for C_eff = C_nom / M^alpha.
3. Four-regime (C_eff, d, s) energy-and-feasibility phase classification.
4. Energy-Neutral Operation (ENO) duty-cycle threshold for solar EH nodes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from Config import Config


def tx_only_breakeven_capacity(
    density: float,
    p_tx: float = Config.UE_TRAN_ENERGY,
    p_local: float = Config.UE_COMP_ENERGY,
    c_local: float = Config.UE_COMP_CAP,
) -> float:
    """Minimum effective TX capacity for transmission energy < local CPU energy.

    Derived from:
        E_tx = P_tx * s / C_eff  <  E_local = P_local * s * d / C_local
        <=> C_eff > (P_tx * C_local) / (P_local * d)
    """
    return float((p_tx * c_local) / (p_local * density))


def idle_adjusted_breakeven_capacity(
    density: float,
    active_edge_ues: float = 1.0,
    p_tx: float = Config.UE_TRAN_ENERGY,
    p_local: float = Config.UE_COMP_ENERGY,
    p_idle: float = Config.UE_IDLE_ENERGY,
    c_local: float = Config.UE_COMP_CAP,
    c_edge: float = Config.EDGE_COMP_CAP,
) -> float:
    """Break-even TX capacity accounting for post-TX edge-execution idle energy.

    Under equal-share edge processing among m_edge active UEs (ignoring queue wait):
        E_offload = s * (P_tx / C_eff + P_idle * d * m_edge / C_edge)
        E_local   = s * (P_local * d / C_local)
    """
    net_local_coeff = (p_local * density / c_local) - (p_idle * density * active_edge_ues / c_edge)
    if net_local_coeff <= 0:
        return float("inf")
    return float(p_tx / net_local_coeff)


def crossover_load_multiplier(
    c_star: float,
    alpha: float = 0.5,
    c_nom: float = Config.UE_TRAN_CAP,
) -> float:
    """Offered-load multiplier M* where C_eff = C_nom / M^alpha equals C*."""
    if c_star >= c_nom:
        return 1.0
    return float((c_nom / c_star) ** (1.0 / alpha))


def task_feasibility_min_capacity(
    size: float,
    density: float,
    active_edge_ues: float = 1.0,
    max_delay_slots: int = Config.MAX_DELAY,
    duration: float = Config.DURATION,
    c_edge: float = Config.EDGE_COMP_CAP,
) -> float:
    """Minimum C_eff required for a single zero-backlog task to finish before deadline."""
    edge_slots = math.ceil(size * density / (c_edge * duration / max(active_edge_ues, 1.0)))
    available_tx_slots = max_delay_slots - edge_slots
    if available_tx_slots <= 0:
        return float("inf")
    return float(size / (available_tx_slots * duration))


def theoretical_beneficial_fraction(
    c_eff: float,
    active_edge_ues: float = 1.0,
    densities: tuple[float, ...] = tuple(Config.TASK_COMP_DENS),
) -> float:
    """Fraction of uniform task densities for which offloading saves UE energy."""
    beneficial = sum(
        1 for d in densities if c_eff > idle_adjusted_breakeven_capacity(d, active_edge_ues)
    )
    return float(beneficial / len(densities))


def eno_duty_cycle_threshold(
    mean_harvest_current_ma: float,
    full_duty_active_power_w: float,
    sleep_power_w: float = 0.005,
    v_nom: float = 3.7,
    eta_ch: float = 0.95,
    eta_dis: float = 0.95,
) -> float:
    """Analytic Energy-Neutral Operation (ENO) maximum sustainable duty cycle delta*.

    Battery neutrality requires net charge >= net discharge over a diurnal cycle:
        I_harvest * eta_ch >= [delta * I_active + (1 - delta) * I_sleep] / eta_dis
    """
    i_active_ma = (full_duty_active_power_w / v_nom) * 1000.0
    i_sleep_ma = (sleep_power_w / v_nom) * 1000.0
    effective_supply_ma = mean_harvest_current_ma * eta_ch * eta_dis
    if effective_supply_ma <= i_sleep_ma:
        return 0.0
    if i_active_ma <= i_sleep_ma:
        return 1.0
    delta_star = (effective_supply_ma - i_sleep_ma) / (i_active_ma - i_sleep_ma)
    return float(np.clip(delta_star, 0.0, 1.0))


def build_analytic_report(
    capacities: dict[str, float] | None = None,
    alphas: tuple[float, ...] = (1.0 / 3.0, 0.5, 2.0 / 3.0, 1.0),
) -> dict:
    """Compute complete closed-form operating-region report."""
    if capacities is None:
        capacities = {
            "Normal": 14.0,
            "Medium": 8.48769868957287,
            "High": 6.326878361484239,
        }

    densities = list(Config.TASK_COMP_DENS)
    tx_only = {str(d): tx_only_breakeven_capacity(d) for d in densities}
    idle_m1 = {str(d): idle_adjusted_breakeven_capacity(d, 1.0) for d in densities}
    idle_m5 = {str(d): idle_adjusted_breakeven_capacity(d, 5.0) for d in densities}
    idle_m10 = {str(d): idle_adjusted_breakeven_capacity(d, 10.0) for d in densities}

    mean_density = float(np.mean(densities))
    c_star_mean = tx_only_breakeven_capacity(mean_density)

    regime_classification = {}
    for name, cap in capacities.items():
        ben_m1 = theoretical_beneficial_fraction(cap, 1.0)
        ben_m5 = theoretical_beneficial_fraction(cap, 5.0)
        if cap > max(tx_only.values()):
            regime = "universal_energy_saving"
        elif cap > min(tx_only.values()):
            regime = "selective_density_dependent"
        else:
            regime = "feasibility_only_energy_penalty"
        regime_classification[name] = {
            "capacity": cap,
            "regime": regime,
            "beneficial_density_fraction_m1": ben_m1,
            "beneficial_density_fraction_m5": ben_m5,
            "beneficial_densities_tx_only": [d for d in densities if cap > tx_only_breakeven_capacity(d)],
        }

    alpha_sensitivity = {
        f"{alpha:.4f}": {
            "alpha": alpha,
            "mean_density_crossover_M": crossover_load_multiplier(c_star_mean, alpha),
            "per_density_crossover_M": {
                str(d): crossover_load_multiplier(tx_only_breakeven_capacity(d), alpha)
                for d in densities
            },
        }
        for alpha in alphas
    }

    return {
        "parameters": {
            "p_local_w": Config.UE_COMP_ENERGY,
            "p_tx_w": Config.UE_TRAN_ENERGY,
            "p_idle_w": Config.UE_IDLE_ENERGY,
            "c_local": Config.UE_COMP_CAP,
            "c_nom": Config.UE_TRAN_CAP,
            "c_edge": Config.EDGE_COMP_CAP,
            "densities": densities,
            "max_delay_slots": Config.MAX_DELAY,
            "duration_s": Config.DURATION,
        },
        "tx_only_breakeven_capacity": tx_only,
        "mean_density_breakeven_capacity": c_star_mean,
        "idle_adjusted_breakeven_capacity": {
            "m_edge_1": idle_m1,
            "m_edge_5": idle_m5,
            "m_edge_10": idle_m10,
        },
        "regime_classification": regime_classification,
        "alpha_sensitivity": alpha_sensitivity,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    report = build_analytic_report()
    out = root / "publication" / "evidence" / "analytic_operating_region.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
