"""Stochastic 5.2 GHz Industrial Indoor Wireless PHY/MAC Channel (Branch A2).

Models packet-level wireless effects distinct from Branch A1's macroscopic
traffic proxy:
- Large-scale log-distance path loss (d in [10, 60] m, n=2.8, 4 dB shadowing)
- Small-scale AR(1) temporally correlated Rician (K=3 dB, d<=35m) / Rayleigh
- External industrial interference tiers + intra-cell co-channel leakage
- MAC contention scaling on concurrent transmitters n_tx(t)
- 7-tier discrete MCS rate mapping (2 MHz RU)
- SINR-driven PER outage + bounded ARQ retransmissions (N_ARQ = 3)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


PHY_INTERFERENCE_TIERS_DBM = {
    "PHY_Normal": -92.0,
    "PHY_Medium": -80.0,
    "PHY_High": -73.0,
}

MCS_TIERS = (
    (2.0, 0.0, None),
    (6.0, 2.5, 1.5),
    (10.0, 5.0, 5.5),
    (14.0, 7.5, 9.5),
    (18.0, 10.5, 13.5),
    (22.0, 13.0, 17.5),
    (float("inf"), 16.0, 21.5),
)


def dbm_to_watts(dbm: float) -> float:
    return float(10.0 ** ((dbm - 30.0) / 10.0))


def dynamic_i_ext_from_multiplier(m_val: float) -> float:
    """Map smart-factory load multiplier M(t) to external RF interference I_ext (dBm)."""
    return float(-92.0 + 18.0 * min(math.log2(max(float(m_val), 1.0)) / 2.5, 1.2))


def map_sinr_to_mcs(sinr_db: float) -> tuple[float, float | None]:
    """Return (R_MCS_mbps, threshold_db) for instantaneous SINR in dB."""
    for upper_db, rate_mbps, gamma_th in MCS_TIERS:
        if sinr_db < upper_db:
            return float(rate_mbps), gamma_th
    return 16.0, 21.5


@dataclass
class PhySlotOutcome:
    c_phy_mbps: np.ndarray
    sinr_db: np.ndarray
    per: np.ndarray
    tx_success: np.ndarray
    n_tx: int
    eta_mac: float


class StochasticIndustrialPhyMac:
    """5.2 GHz industrial indoor PHY/MAC channel with AR(1) fading and bounded ARQ."""

    def __init__(
        self,
        n_ue: int = 20,
        seed: int = 1101,
        p_rf_dbm: float = 23.0,
        noise_dbm: float = -104.0,
        rho_ar1: float = 0.85,
        shadow_std_db: float = 4.0,
        max_arq_retries: int = 3,
    ) -> None:
        self.n_ue = int(n_ue)
        self.rng = np.random.default_rng(seed)
        self.p_rf_dbm = float(p_rf_dbm)
        self.noise_w = dbm_to_watts(noise_dbm)
        self.coch_per_interferer_w = 10.0 ** (-11.5)  # -85 dBm per concurrent interferer
        self.rho = float(rho_ar1)
        self.shadow_std_db = float(shadow_std_db)
        self.max_arq_retries = int(max_arq_retries)

        self.distances_m = np.zeros(self.n_ue, dtype=float)
        self.path_loss_db = np.zeros(self.n_ue, dtype=float)
        self.k_lin = np.zeros(self.n_ue, dtype=float)
        self.h_nlos = np.zeros(self.n_ue, dtype=np.complex128)
        self.arq_retries = np.zeros(self.n_ue, dtype=int)
        self.last_sinr_db = np.zeros(self.n_ue, dtype=float)
        self.last_c_phy_mbps = np.full(self.n_ue, 14.0, dtype=float)

        # Episode diagnostics
        self.arq_retransmissions = 0
        self.arq_drops = 0
        self.slot_sinr_samples: list[float] = []
        self.slot_c_phy_samples: list[float] = []
        self.slot_per_samples: list[float] = []

    def reset_episode(self, ep_seed: int | None = None) -> None:
        if ep_seed is not None:
            self.rng = np.random.default_rng(ep_seed)
        self.distances_m = self.rng.uniform(10.0, 60.0, size=self.n_ue)
        shadow_db = self.rng.normal(0.0, self.shadow_std_db, size=self.n_ue)
        self.path_loss_db = 46.8 + 28.0 * np.log10(self.distances_m) + shadow_db
        self.k_lin = np.where(self.distances_m <= 35.0, 10.0 ** 0.3, 0.0)
        re = self.rng.normal(0.0, math.sqrt(0.5), size=self.n_ue)
        im = self.rng.normal(0.0, math.sqrt(0.5), size=self.n_ue)
        self.h_nlos = re + 1j * im
        self.arq_retries[:] = 0
        self.arq_retransmissions = 0
        self.arq_drops = 0
        self.slot_sinr_samples = []
        self.slot_c_phy_samples = []
        self.slot_per_samples = []
        # Initialize last instantaneous capacity preview for slot 0
        self.preview_instantaneous_rates(-92.0, n_tx_est=1)

    def _advance_fading(self) -> np.ndarray:
        re = self.rng.normal(0.0, math.sqrt(0.5), size=self.n_ue)
        im = self.rng.normal(0.0, math.sqrt(0.5), size=self.n_ue)
        w = re + 1j * im
        self.h_nlos = self.rho * self.h_nlos + math.sqrt(1.0 - self.rho * self.rho) * w
        power_gain = (self.k_lin / (self.k_lin + 1.0)) + (1.0 / (self.k_lin + 1.0)) * (np.abs(self.h_nlos) ** 2)
        return power_gain

    def preview_instantaneous_rates(self, i_ext_dbm: float, n_tx_est: int = 4) -> np.ndarray:
        """Return instantaneous CSI rates (without advancing AR(1) fading state)."""
        power_gain = (self.k_lin / (self.k_lin + 1.0)) + (1.0 / (self.k_lin + 1.0)) * (np.abs(self.h_nlos) ** 2)
        i_ext_w = dbm_to_watts(i_ext_dbm)
        i_coch_w = max(n_tx_est - 1, 0) * self.coch_per_interferer_w
        eta_mac = 1.0 / (1.0 + 0.04 * max(n_tx_est - 4, 0))
        rates = np.zeros(self.n_ue, dtype=float)
        for u in range(self.n_ue):
            p_rx_w = dbm_to_watts(self.p_rf_dbm - self.path_loss_db[u]) * power_gain[u]
            sinr_lin = p_rx_w / (self.noise_w + i_ext_w + i_coch_w)
            sinr_db = 10.0 * math.log10(max(sinr_lin, 1e-18))
            self.last_sinr_db[u] = sinr_db
            r_mcs, _ = map_sinr_to_mcs(sinr_db)
            rates[u] = eta_mac * r_mcs
        self.last_c_phy_mbps = rates
        return rates

    def sample_slot(self, will_tx: np.ndarray, i_ext_dbm: float) -> PhySlotOutcome:
        """Advance fading by 1 slot and compute SINR, MCS rate, PER, and ARQ draw."""
        power_gain = self._advance_fading()
        n_tx = int(np.sum(will_tx))
        eta_mac = 1.0 / (1.0 + 0.04 * max(n_tx - 4, 0))
        i_ext_w = dbm_to_watts(i_ext_dbm)
        i_coch_w = max(n_tx - 1, 0) * self.coch_per_interferer_w

        c_phy = np.zeros(self.n_ue, dtype=float)
        sinr_db = np.zeros(self.n_ue, dtype=float)
        per = np.zeros(self.n_ue, dtype=float)
        tx_success = np.ones(self.n_ue, dtype=bool)

        for u in range(self.n_ue):
            p_rx_w = dbm_to_watts(self.p_rf_dbm - self.path_loss_db[u]) * power_gain[u]
            sinr_lin = p_rx_w / (self.noise_w + i_ext_w + i_coch_w)
            sdb = 10.0 * math.log10(max(sinr_lin, 1e-18))
            sinr_db[u] = sdb
            r_mcs, gamma_th = map_sinr_to_mcs(sdb)
            c_phy[u] = eta_mac * r_mcs

            if gamma_th is None or r_mcs <= 0.0:
                p_err = 1.0
            else:
                arg = 1.5 * (sdb - gamma_th)
                arg = max(min(arg, 60.0), -60.0)
                p_err = 1.0 / (1.0 + math.exp(arg))
            per[u] = p_err

            if bool(will_tx[u]):
                ok = bool(r_mcs > 0.0 and self.rng.random() >= p_err)
                tx_success[u] = ok
                self.slot_sinr_samples.append(sdb)
                self.slot_c_phy_samples.append(c_phy[u] if ok else 0.0)
                self.slot_per_samples.append(p_err)

        self.last_sinr_db = sinr_db
        self.last_c_phy_mbps = c_phy
        return PhySlotOutcome(
            c_phy_mbps=c_phy,
            sinr_db=sinr_db,
            per=per,
            tx_success=tx_success,
            n_tx=n_tx,
            eta_mac=eta_mac,
        )


def predict_active_transmitters(env, actions: np.ndarray) -> np.ndarray:
    """Determine which UEs will actively transmit in the current slot."""
    t = env.time_count
    will_tx = np.zeros(env.n_ue, dtype=bool)
    for u in range(env.n_ue):
        has_active = (
            np.isfinite(env.local_transmit_task[u]["REMAIN"])
            and float(env.local_transmit_task[u]["REMAIN"]) > 0.0
        )
        has_queued = not env.ue_transmission_queue[u].empty()
        new_offload = int(actions[u]) > 0 and float(env.arrive_task_size[t, u]) > 0.0
        will_tx[u] = has_active or has_queued or new_offload
    return will_tx


def step_mec_phy_mac(env, actions: np.ndarray, channel: StochasticIndustrialPhyMac, i_ext_dbm: float):
    """Execute one MEC slot under stochastic wireless PHY/MAC with bounded ARQ."""
    will_tx = predict_active_transmitters(env, actions)
    outcome = channel.sample_slot(will_tx, i_ext_dbm)

    # Set effective per-slot TX capacity for accounting.start_step and successful UEs
    for u in range(env.n_ue):
        eff_rate = max(float(outcome.c_phy_mbps[u]), 1.0)
        env.tran_cap_ue[u, :] = eff_rate * env.duration

    if getattr(env, "accounting", None) is not None:
        env.accounting.start_step(env, actions)

    ue_action_local = np.zeros([env.n_ue], np.int32)
    ue_action_offload = np.zeros([env.n_ue], np.int32)
    for ue_index in range(env.n_ue):
        ue_action = int(actions[ue_index])
        ue_action_offload[ue_index] = int(ue_action - 1)
        if ue_action == 0:
            ue_action_local[ue_index] = 1

    # 1. LOCAL COMPUTATION QUEUE UPDATE (identical to MEC_Env.step)
    for ue_index in range(env.n_ue):
        ue_comp_cap = np.squeeze(env.comp_cap_ue[ue_index])
        ue_arrive_task_size = np.squeeze(env.arrive_task_size[env.time_count, ue_index])
        ue_arrive_task_dens = np.squeeze(env.arrive_task_dens[env.time_count, ue_index])

        tmp_dict = {
            "DIV": 0,
            "UE_ID": ue_index,
            "TASK_ID": env.UE_TASK[ue_index],
            "SIZE": ue_arrive_task_size,
            "DENS": ue_arrive_task_dens,
            "TIME": env.time_count,
            "EDGE": ue_action_offload[ue_index],
        }
        if ue_action_local[ue_index] == 1:
            env.ue_computation_queue[ue_index].put(tmp_dict)

        if math.isnan(env.local_process_task[ue_index]["REMAIN"]) and (not env.ue_computation_queue[ue_index].empty()):
            while not env.ue_computation_queue[ue_index].empty():
                get_task = env.ue_computation_queue[ue_index].get()
                if get_task["SIZE"] != 0:
                    if env.time_count - get_task["TIME"] + 1 <= env.max_delay:
                        env.local_process_task[ue_index]["UE_ID"] = get_task["UE_ID"]
                        env.local_process_task[ue_index]["TASK_ID"] = get_task["TASK_ID"]
                        env.local_process_task[ue_index]["SIZE"] = get_task["SIZE"]
                        env.local_process_task[ue_index]["DENS"] = get_task["DENS"]
                        env.local_process_task[ue_index]["TIME"] = get_task["TIME"]
                        env.local_process_task[ue_index]["REMAIN"] = get_task["SIZE"]
                        env.local_process_task[ue_index]["DIV"] = get_task["DIV"]
                        break
                    else:
                        env.process_delay[get_task["TIME"], ue_index] = env.max_delay
                        env.unfinish_task[get_task["TIME"], ue_index] = 1

        if env.local_process_task[ue_index]["REMAIN"] > 0:
            if getattr(env, "accounting", None) is not None:
                env.accounting.service(
                    env, "local", env.local_process_task[ue_index], ue_index,
                    ue_comp_cap / env.local_process_task[ue_index]["DENS"],
                )
            cap_bits = ue_comp_cap / env.local_process_task[ue_index]["DENS"]
            if env.local_process_task[ue_index]["REMAIN"] >= cap_bits:
                env.ue_bit_processed[env.local_process_task[ue_index]["TIME"], ue_index] += cap_bits
                env.ue_comp_energy[env.local_process_task[ue_index]["TIME"], ue_index] += cap_bits * cap_bits
            else:
                rem = env.local_process_task[ue_index]["REMAIN"]
                env.ue_bit_processed[env.local_process_task[ue_index]["TIME"], ue_index] += rem
                env.ue_comp_energy[env.local_process_task[ue_index]["TIME"], ue_index] += (
                    rem / env.local_process_task[ue_index]["DENS"] * cap_bits
                )
            env.local_process_task[ue_index]["REMAIN"] -= cap_bits
            if env.local_process_task[ue_index]["REMAIN"] <= 0:
                env.process_delay[env.local_process_task[ue_index]["TIME"], ue_index] = (
                    env.time_count - env.local_process_task[ue_index]["TIME"] + 1
                )
                env.local_process_task[ue_index]["REMAIN"] = np.nan
            elif env.time_count - env.local_process_task[ue_index]["TIME"] + 1 == env.max_delay:
                env.local_process_task[ue_index]["REMAIN"] = np.nan
                env.process_delay[env.local_process_task[ue_index]["TIME"], ue_index] = env.max_delay
                env.unfinish_task[env.local_process_task[ue_index]["TIME"], ue_index] = 1
                env.drop_ue_count += 1

        if ue_arrive_task_size != 0:
            tmp_tilde = max(env.t_ue_comp[ue_index] + 1, env.time_count)
            env.t_ue_comp[ue_index] = min(
                tmp_tilde + math.ceil(ue_arrive_task_size * ue_action_local[ue_index] / (ue_comp_cap / ue_arrive_task_dens)) - 1,
                env.time_count + env.max_delay - 1,
            )

    # 2. EDGE COMPUTATION QUEUE UPDATE (identical to MEC_Env.step)
    for ue_index in range(env.n_ue):
        for edge_index in range(env.n_edge):
            edge_cap = env.comp_cap_edge[edge_index] / env.n_cycle
            if math.isnan(env.edge_process_task[ue_index][edge_index]["REMAIN"]) and (
                not env.edge_computation_queue[ue_index][edge_index].empty()
            ):
                while not env.edge_computation_queue[ue_index][edge_index].empty():
                    get_task = env.edge_computation_queue[ue_index][edge_index].get()
                    if env.time_count - get_task["TIME"] + 1 <= env.max_delay:
                        env.edge_process_task[ue_index][edge_index]["UE_ID"] = get_task["UE_ID"]
                        env.edge_process_task[ue_index][edge_index]["TASK_ID"] = get_task["TASK_ID"]
                        env.edge_process_task[ue_index][edge_index]["SIZE"] = get_task["SIZE"]
                        env.edge_process_task[ue_index][edge_index]["DENS"] = get_task["DENS"]
                        env.edge_process_task[ue_index][edge_index]["TIME"] = get_task["TIME"]
                        env.edge_process_task[ue_index][edge_index]["REMAIN"] = get_task["SIZE"]
                        env.edge_process_task[ue_index][edge_index]["DIV"] = get_task["DIV"]
                        break
                    else:
                        env.process_delay[get_task["TIME"], ue_index] = env.max_delay
                        env.unfinish_task[get_task["TIME"], ue_index] = 1

            env.edge_drop[ue_index, edge_index] = 0
            if env.edge_process_task[ue_index][edge_index]["REMAIN"] > 0:
                m_share = env.edge_ue_m[edge_index]
                cap_e = edge_cap / env.edge_process_task[ue_index][edge_index]["DENS"] / m_share
                if getattr(env, "accounting", None) is not None:
                    env.accounting.service(
                        env, "edge", env.edge_process_task[ue_index][edge_index], ue_index,
                        cap_e, edge=edge_index, share=m_share,
                    )
                if env.edge_process_task[ue_index][edge_index]["REMAIN"] >= cap_e:
                    env.edge_comp_energy[env.edge_process_task[ue_index][edge_index]["TIME"], ue_index, edge_index] += (
                        edge_cap / env.edge_process_task[ue_index][edge_index]["DENS"]
                    ) * (env.edge_p_comp * env.duration)
                    env.edge_bit_processed[env.edge_process_task[ue_index][edge_index]["TIME"], ue_index, edge_index] += cap_e
                    env.ue_idle_energy[env.edge_process_task[ue_index][edge_index]["TIME"], ue_index, edge_index] += cap_e
                else:
                    rem = env.edge_process_task[ue_index][edge_index]["REMAIN"]
                    env.edge_bit_processed[env.edge_process_task[ue_index][edge_index]["TIME"], ue_index, edge_index] += rem
                    env.edge_comp_energy[env.edge_process_task[ue_index][edge_index]["TIME"], ue_index, edge_index] += (
                        rem * (env.edge_p_comp * env.duration)
                    )
                    env.ue_idle_energy[env.edge_process_task[ue_index][edge_index]["TIME"], ue_index, edge_index] += (
                        rem / m_share
                    ) * env.ue_p_idle
                env.edge_process_task[ue_index][edge_index]["REMAIN"] -= cap_e
                if env.edge_process_task[ue_index][edge_index]["REMAIN"] <= 0:
                    env.process_delay[env.edge_process_task[ue_index][edge_index]["TIME"], ue_index] = (
                        env.time_count - env.edge_process_task[ue_index][edge_index]["TIME"] + 1
                    )
                    env.edge_process_task[ue_index][edge_index]["REMAIN"] = np.nan
                elif env.time_count - env.edge_process_task[ue_index][edge_index]["TIME"] + 1 == env.max_delay:
                    env.edge_drop[ue_index, edge_index] = env.edge_process_task[ue_index][edge_index]["REMAIN"]
                    env.process_delay[env.edge_process_task[ue_index][edge_index]["TIME"], ue_index] = env.max_delay
                    env.unfinish_task[env.edge_process_task[ue_index][edge_index]["TIME"], ue_index] = 1
                    env.edge_process_task[ue_index][edge_index]["REMAIN"] = np.nan
                    env.drop_edge_count += 1

            if env.edge_ue_m[edge_index] != 0:
                dens_ref = env.arrive_task_dens[env.time_count, ue_index]
                if dens_ref <= 0:
                    dens_ref = 0.297
                env.b_edge_comp[ue_index, edge_index] = max(
                    env.b_edge_comp[ue_index, edge_index]
                    - env.comp_cap_edge[edge_index] / dens_ref / env.edge_ue_m[edge_index]
                    - env.edge_drop[ue_index, edge_index],
                    0.0,
                )

    # 3. TRANSMISSION QUEUE UPDATE WITH PHY/MAC RATE & BOUNDED ARQ
    for ue_index in range(env.n_ue):
        ue_arrive_task_size = np.squeeze(env.arrive_task_size[env.time_count, ue_index])
        ue_arrive_task_dens = np.squeeze(env.arrive_task_dens[env.time_count, ue_index])
        tmp_dict = {
            "DIV": 0,
            "UE_ID": ue_index,
            "TASK_ID": env.UE_TASK[ue_index],
            "SIZE": ue_arrive_task_size,
            "DENS": ue_arrive_task_dens,
            "TIME": env.time_count,
            "EDGE": ue_action_offload[ue_index],
        }
        if ue_action_local[ue_index] == 0:
            env.ue_transmission_queue[ue_index].put(tmp_dict)

        if math.isnan(env.local_transmit_task[ue_index]["REMAIN"]) and (
            not env.ue_transmission_queue[ue_index].empty()
        ):
            while not env.ue_transmission_queue[ue_index].empty():
                get_task = env.ue_transmission_queue[ue_index].get()
                if get_task["SIZE"] != 0:
                    if env.time_count - get_task["TIME"] + 1 <= env.max_delay:
                        env.local_transmit_task[ue_index]["UE_ID"] = get_task["UE_ID"]
                        env.local_transmit_task[ue_index]["TASK_ID"] = get_task["TASK_ID"]
                        env.local_transmit_task[ue_index]["SIZE"] = get_task["SIZE"]
                        env.local_transmit_task[ue_index]["DENS"] = get_task["DENS"]
                        env.local_transmit_task[ue_index]["TIME"] = get_task["TIME"]
                        env.local_transmit_task[ue_index]["EDGE"] = int(get_task["EDGE"])
                        env.local_transmit_task[ue_index]["REMAIN"] = get_task["SIZE"]
                        env.local_transmit_task[ue_index]["DIV"] = get_task["DIV"]
                        channel.arq_retries[ue_index] = 0
                        break
                    else:
                        env.process_delay[get_task["TIME"], ue_index] = env.max_delay
                        env.unfinish_task[get_task["TIME"], ue_index] = 1

        if env.local_transmit_task[ue_index]["REMAIN"] > 0:
            tx_task = env.local_transmit_task[ue_index]
            t_arr = int(tx_task["TIME"])
            if outcome.tx_success[ue_index] and outcome.c_phy_mbps[ue_index] > 0.0:
                channel.arq_retries[ue_index] = 0
                cap_slot = float(outcome.c_phy_mbps[ue_index] * env.duration)
                if getattr(env, "accounting", None) is not None:
                    env.accounting.service(env, "tx", tx_task, ue_index, cap_slot)
                if tx_task["REMAIN"] >= cap_slot:
                    env.ue_tran_energy[t_arr, ue_index] += cap_slot * env.ue_p_tran
                    env.ue_bit_transmitted[t_arr, ue_index] += cap_slot
                else:
                    env.ue_tran_energy[t_arr, ue_index] += cap_slot * env.ue_p_tran
                    env.ue_bit_transmitted[t_arr, ue_index] += tx_task["REMAIN"]
                tx_task["REMAIN"] -= cap_slot

                if tx_task["REMAIN"] <= 0:
                    edge_idx = int(tx_task["EDGE"])
                    edge_dict = {
                        "UE_ID": tx_task["UE_ID"],
                        "TASK_ID": tx_task["TASK_ID"],
                        "SIZE": tx_task["SIZE"],
                        "DENS": tx_task["DENS"],
                        "TIME": t_arr,
                        "EDGE": edge_idx,
                        "DIV": tx_task["DIV"],
                    }
                    env.edge_computation_queue[ue_index][edge_idx].put(edge_dict)
                    env.task_count_edge += 1
                    env.b_edge_comp[ue_index, edge_idx] += tx_task["SIZE"]
                    env.process_delay_trans[t_arr, ue_index] = env.time_count - t_arr + 1
                    tx_task["REMAIN"] = np.nan
                    channel.arq_retries[ue_index] = 0
                elif env.time_count - t_arr + 1 == env.max_delay:
                    tx_task["REMAIN"] = np.nan
                    env.process_delay[t_arr, ue_index] = env.max_delay
                    env.unfinish_task[t_arr, ue_index] = 1
                    env.drop_trans_count += 1
                    channel.arq_retries[ue_index] = 0
            else:
                # Failed ARQ slot: UE burns full slot TX energy, advances 0 useful bits
                channel.arq_retransmissions += 1
                channel.arq_retries[ue_index] += 1
                if getattr(env, "accounting", None) is not None:
                    acc = env.accounting
                    acc.task_active_seconds["tx"][t_arr, ue_index] += env.duration
                    acc.tx_fraction[env.time_count, ue_index] += 1.0
                    acc.events.append((env.time_count, t_arr, ue_index, -1, "tx", 0.0, 1.0, 1.0))
                env.ue_tran_energy[t_arr, ue_index] += env.ue_p_tran * env.duration

                if channel.arq_retries[ue_index] > channel.max_arq_retries or (
                    env.time_count - t_arr + 1 == env.max_delay
                ):
                    if channel.arq_retries[ue_index] > channel.max_arq_retries:
                        channel.arq_drops += 1
                    tx_task["REMAIN"] = np.nan
                    env.process_delay[t_arr, ue_index] = env.max_delay
                    env.unfinish_task[t_arr, ue_index] = 1
                    env.drop_trans_count += 1
                    channel.arq_retries[ue_index] = 0

    # 4. EDGE CONGESTION & TIME UPDATE
    env.edge_ue_m_observe = env.edge_ue_m
    env.edge_ue_m = np.zeros(env.n_edge)
    for edge_index in range(env.n_edge):
        for ue_index in range(env.n_ue):
            if (not env.edge_computation_queue[ue_index][edge_index].empty()) or env.edge_process_task[ue_index][edge_index]["REMAIN"] > 0:
                env.edge_ue_m[edge_index] += 1

    env.time_count += 1
    done = False
    if env.time_count >= env.n_time:
        done = True
        for time_index in range(env.n_time):
            for ue_index in range(env.n_ue):
                if env.process_delay[time_index, ue_index] == 0 and env.arrive_task_size[time_index, ue_index] != 0:
                    env.process_delay[time_index, ue_index] = (env.time_count - 1) - time_index + 1
                    env.unfinish_task[time_index, ue_index] = 1

    UEs_OBS_ = np.zeros([env.n_ue, env.n_features])
    UEs_lstm_state_ = np.zeros([env.n_ue, env.n_lstm_state])
    if not done:
        for ue_index in range(env.n_ue):
            if env.arrive_task_size[env.time_count, ue_index] != 0:
                UEs_OBS_[ue_index, :] = np.hstack([
                    env.arrive_task_size[env.time_count, ue_index],
                    env.t_ue_comp[ue_index] - env.time_count + 1,
                    env.t_ue_tran[ue_index] - env.time_count + 1,
                    env.b_edge_comp[ue_index, :],
                    env.ue_energy_state[ue_index],
                ])
            UEs_lstm_state_[ue_index, :] = np.hstack(env.edge_ue_m_observe)

    if getattr(env, "accounting", None) is not None:
        env.accounting.finish_step(env)

    return UEs_OBS_, UEs_lstm_state_, done, outcome
