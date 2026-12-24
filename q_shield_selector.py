"""Q-Shield: Q-Value-Guided, Congestion-Aware Stress Shield for MEC Task Offloading.

Extends the purely myopic StressAwareSelector with four principled mechanisms:
1. Exact causal infeasible-task wasted-energy & queue-blocking minimization:
   when no action can satisfy the deadline, selects the route minimizing wasted
   UE battery expenditure and collateral queue disruption rather than retaining
   a doomed nominal offload or blindly jamming an idle local queue.
2. Queue-headroom (deadline-slack) shadow pricing: penalizes near-saturation
   actions (low deadline slack) that would cause cascading deadline failures on
   subsequent stochastic task arrivals.
3. Edge load balancing: incorporates active-user load into edge scoring to
   eliminate deterministic edge-0 herding bias.
4. Stress-gated D3QN-LSTM Q-value regularization: integrates the learned policy's
   normalized multi-step Q-values (which encode 10-slot LSTM edge-load history)
   with an automatic OOD attenuation gate gamma_Q(C_eff) = gamma_0 * (C_eff/C_nom)^2.
5. Optional decentralized OnlineCapacityEstimator (EWMA) that infers effective
   uplink capacity purely from each UE's own observed transmission service rates,
   requiring zero oracle knowledge of instantaneous network stress.
"""

from __future__ import annotations

import math
import time
import numpy as np

from Config import Config
from stress_aware_selector import StressAwareSelector


class OnlineCapacityEstimator:
    """Decentralized per-UE EWMA estimator of effective uplink capacity."""

    def __init__(
        self,
        n_ue: int = Config.N_UE,
        initial_capacity: float = Config.UE_TRAN_CAP,
        alpha_up: float = 0.25,
        alpha_down: float = 0.50,
        beta_innovation: float = 0.40,
        min_capacity: float = 1.0,
        max_capacity: float = 28.0,
        beacon_drop_prob: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.n_ue = int(n_ue)
        self.initial_capacity = float(initial_capacity)
        self.alpha_up = float(alpha_up)
        self.alpha_down = float(alpha_down)
        self.beta_innovation = float(beta_innovation)
        self.min_capacity = float(min_capacity)
        self.max_capacity = float(max_capacity)
        self.beacon_drop_prob = float(beacon_drop_prob)
        self.rng = rng
        self.estimates = np.full(self.n_ue, self.initial_capacity, dtype=float)
        self.global_estimate = float(self.initial_capacity)
        self.innovations = np.zeros(self.n_ue, dtype=float)
        self.global_innovation = 0.0
        self.observations = 0

    def reset(self, initial_capacity: float | None = None) -> None:
        init = self.initial_capacity if initial_capacity is None else float(initial_capacity)
        self.estimates[:] = init
        self.global_estimate = init
        self.innovations[:] = 0.0
        self.global_innovation = 0.0
        self.observations = 0

    def get_capacity(self, ue: int) -> float:
        """Return estimated per-second transmission capacity for UE u."""
        return float(self.estimates[ue])

    def get_innovation(self, ue: int) -> float:
        """Return smoothed normalized EWMA tracking innovation |r - C_hat| / C_hat."""
        return float(self.innovations[ue])

    def update_from_accounting(
        self,
        env,
        slot: int,
        beacon_drop_prob: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Update capacity estimates from observed TX service in the completed slot.

        Uses only realized transmitted volume and slot activity fraction:
            r_obs = volume / (fraction * dt)
        which equals the exact realized service rate without reading env.tran_cap_ue.
        """
        acc = getattr(env, "accounting", None)
        if acc is None:
            return
        # Aggregate per-UE tx volume served in this slot from accounting events.
        slot_tx_vol = np.zeros(self.n_ue, dtype=float)
        slot_tx_frac = acc.tx_fraction[slot]
        # Walk backwards through recent events for this slot (O(active_UEs)).
        for ev in reversed(acc.events):
            ev_t, _, ev_u, _, ev_kind, ev_vol, _, _ = ev
            if ev_t < slot:
                break
            if ev_t == slot and ev_kind == "tx":
                slot_tx_vol[ev_u] += ev_vol

        observed_rates = []
        for u in range(self.n_ue):
            frac = float(slot_tx_frac[u])
            if frac > 1e-6:
                rate = float(np.clip(
                    slot_tx_vol[u] / (frac * env.duration),
                    self.min_capacity,
                    self.max_capacity,
                ))
                rel_err = abs(rate - self.estimates[u]) / max(self.estimates[u], 1.0)
                self.innovations[u] = (
                    (1.0 - self.beta_innovation) * self.innovations[u]
                    + self.beta_innovation * rel_err
                )
                alpha = self.alpha_down if rate < self.estimates[u] else self.alpha_up
                self.estimates[u] = (1.0 - alpha) * self.estimates[u] + alpha * rate
                observed_rates.append(rate)
                self.observations += 1

        if observed_rates:
            mean_obs = float(np.mean(observed_rates))
            rel_err_g = abs(mean_obs - self.global_estimate) / max(self.global_estimate, 1.0)
            self.global_innovation = (
                (1.0 - self.beta_innovation) * self.global_innovation
                + self.beta_innovation * rel_err_g
            )
            alpha_g = self.alpha_down if mean_obs < self.global_estimate else self.alpha_up
            self.global_estimate = (1.0 - alpha_g) * self.global_estimate + alpha_g * mean_obs
            # Gently pull idle UEs (no TX this slot) toward shared cell-level rate estimate
            # (models lightweight periodic BS/AP beacon broadcast of aggregate uplink stress).
            p_drop = self.beacon_drop_prob if beacon_drop_prob is None else float(beacon_drop_prob)
            drop_rng = self.rng if rng is None else rng
            for u in range(self.n_ue):
                if float(slot_tx_frac[u]) <= 1e-6:
                    if p_drop > 0.0:
                        draw = drop_rng.random() if drop_rng is not None else np.random.random()
                        if draw < p_drop:
                            continue
                    self.estimates[u] = 0.85 * self.estimates[u] + 0.15 * self.global_estimate
                    self.innovations[u] = 0.85 * self.innovations[u] + 0.15 * self.global_innovation


class QShieldSelector(StressAwareSelector):
    """Q-Value-Guided, Congestion-Aware Stress Shield."""

    def __init__(
        self,
        *,
        lambda_slack: float = 0.0,
        lambda_edge_balance: float = 0.06,
        gamma_q: float = 0.06,
        eta_block: float = 0.04,
        use_q_guidance: bool = True,
        use_stress_gate: bool = True,
        use_waste_fallback: bool = True,
        use_edge_tiebreak: bool = True,
        gate_mode: str = "nominal",
        c_nom: float = Config.UE_TRAN_CAP,
        c_train_min: float = 5.5,
        c_train_max: float = 14.5,
        kappa_ood: float = 25.0,
        innovation_scale: float = 0.25,
        use_innovation_gate: bool = True,
        energy_tolerance: float = 1e-12,
    ) -> None:
        super().__init__(energy_tolerance=energy_tolerance)
        self.lambda_slack = float(lambda_slack)
        self.lambda_edge_balance = float(lambda_edge_balance)
        self.gamma_q = float(gamma_q)
        self.eta_block = float(eta_block)
        self.use_q_guidance = bool(use_q_guidance)
        self.use_stress_gate = bool(use_stress_gate)
        self.use_waste_fallback = bool(use_waste_fallback)
        self.use_edge_tiebreak = bool(use_edge_tiebreak)
        self.gate_mode = str(gate_mode)
        self.c_nom = float(c_nom)
        self.c_train_min = float(c_train_min)
        self.c_train_max = float(c_train_max)
        self.kappa_ood = float(kappa_ood)
        self.innovation_scale = float(innovation_scale)
        self.use_innovation_gate = bool(use_innovation_gate)
        self.decision_times_s: list[float] = []

    def compute_trust_gate(self, eff_cap: float, capacity_innovation: float = 0.0) -> float:
        """Compute capacity + innovation trust gate in [0, 1].

        - gate_mode == 'nominal': Zero-Retrain Mode for legacy frozen QECO checkpoints,
          g_cap = min(1, C / C_nom)^2.
        - gate_mode == 'envelope': Unified Co-Trained Q-Shield mode,
          g_cap = 1.0 inside [c_train_min, c_train_max], smoothly decaying via
          exp(-kappa_ood * rel_oob^2) outside the training support.
        - Innovation gate: g_inn = 1 / (1 + (innovation / innovation_scale)^2)
          attenuates Q-trust automatically during sudden bursts / whipsaws.
        """
        if not self.use_stress_gate or self.gate_mode == "none":
            g_cap = 1.0
        elif self.gate_mode == "envelope":
            if eff_cap < self.c_train_min:
                rel = (self.c_train_min - eff_cap) / max(self.c_train_min, 1e-6)
                g_cap = math.exp(-self.kappa_ood * rel * rel)
            elif eff_cap > self.c_train_max:
                rel = (eff_cap - self.c_train_max) / max(self.c_train_max, 1e-6)
                g_cap = math.exp(-self.kappa_ood * rel * rel)
            else:
                g_cap = 1.0
        else:
            g_cap = min(1.0, max(eff_cap, 0.0) / max(self.c_nom, 1e-6)) ** 2

        if self.use_innovation_gate and capacity_innovation > 0.0 and self.innovation_scale > 0.0:
            g_inn = 1.0 / (1.0 + (capacity_innovation / self.innovation_scale) ** 2)
        else:
            g_inn = 1.0
        return float(g_cap * g_inn)

    def reset_episode(self) -> None:
        super().reset_episode()
        self.decision_times_s = []

    @staticmethod
    def _queued(queue_object):
        # Fast shallow copy of task dicts (keys/values are immutable scalars).
        with queue_object.mutex:
            return [dict(task) for task in queue_object.queue]

    @staticmethod
    def _serve_fifo_with_waste(
        jobs,
        start_slot: int,
        last_slot: int,
        capacity_for_job,
        collect_completions: bool = False,
    ) -> dict:
        """Causal FIFO simulation tracking both feasibility and infeasible active service."""
        jobs = [dict(j) for j in jobs]
        slot = int(start_slot)
        completions = []
        candidate_result = None
        candidate_active_slots = 0.0
        candidate_blocked_slots = 0

        while slot <= last_slot and jobs:
            job = jobs[0]
            deadline = job["arrival"] + (last_slot - start_slot)
            if slot > deadline:
                jobs.pop(0)
                if job["candidate"]:
                    candidate_result = {
                        "feasible": False,
                        "wasted_slot_equivalent": candidate_active_slots,
                        "blocking_slots": candidate_blocked_slots,
                    }
                    break
                continue

            capacity = float(capacity_for_job(job))
            if not np.isfinite(capacity) or capacity <= 0:
                raise ValueError("Nonpositive/nonfinite predicted capacity")

            served = min(job["remaining"], capacity)
            fraction = served / capacity
            job["remaining"] -= served
            if job["candidate"]:
                candidate_active_slots += fraction
                candidate_blocked_slots += 1

            if job["remaining"] <= 1e-12:
                finished = jobs.pop(0)
                event = {
                    "completion_slot": slot,
                    "available_slot": slot + 1,
                    "edge": finished["edge"],
                    "job": {**finished, "remaining": finished["size"]},
                    "last_fraction": fraction,
                }
                if collect_completions:
                    completions.append(event)
                if finished["candidate"]:
                    candidate_result = {
                        "feasible": True,
                        "completion_slot": slot,
                        "last_fraction": fraction,
                        "wasted_slot_equivalent": 0.0,
                        "blocking_slots": 0,
                    }
                    break
            elif slot == deadline:
                dropped = jobs.pop(0)
                if dropped["candidate"]:
                    candidate_result = {
                        "feasible": False,
                        "wasted_slot_equivalent": candidate_active_slots,
                        "blocking_slots": candidate_blocked_slots,
                    }
                    break
            slot += 1

        if candidate_result is None:
            candidate_result = {
                "feasible": False,
                "wasted_slot_equivalent": candidate_active_slots,
                "blocking_slots": candidate_blocked_slots,
            }
        candidate_result["completions"] = completions
        return candidate_result

    def estimate_local_detailed(self, env, ue: int) -> dict:
        task = self._candidate(env, ue)
        candidate = self._copy_job(task, candidate=True)
        jobs = self._existing_jobs(
            env.local_process_task[ue], env.ue_computation_queue[ue]
        )
        jobs.append(candidate)
        t = env.time_count
        deadline = t + env.max_delay - 1
        result = self._serve_fifo_with_waste(
            jobs,
            t,
            deadline,
            lambda job: env.comp_cap_ue[ue] / job["density"],
        )
        active_seconds = (task["SIZE"] / (env.comp_cap_ue[ue] / task["DENS"])) * env.duration
        full_energy = float(env.ue_p_comp * active_seconds)
        wasted_energy = float(
            env.ue_p_comp * env.duration * result.get("wasted_slot_equivalent", 0.0)
        )
        delay_slots = (
            int(result["completion_slot"] - t + 1)
            if result["feasible"]
            else int(env.max_delay + 1)
        )
        slack = max(env.max_delay - delay_slots, 0) if result["feasible"] else -1
        result.update(
            action=0,
            action_name="local",
            ue_energy=full_energy,
            objective_energy=full_energy if result["feasible"] else float("inf"),
            wasted_energy=wasted_energy,
            blocking_slots=int(result.get("blocking_slots", 0)),
            predicted_delay_slots=delay_slots,
            deadline_slack=slack,
            edge_active_users=0.0,
        )
        result.pop("completions", None)
        return result

    def estimate_edge_detailed(
        self, env, ue: int, edge: int, capacity_override_per_sec: float | None = None
    ) -> dict:
        t = env.time_count
        action = edge + 1
        task = self._candidate(env, ue, edge=edge)
        cap_per_slot = (
            float(capacity_override_per_sec) * env.duration
            if capacity_override_per_sec is not None
            else float(env.tran_cap_ue[ue, edge])
        )
        candidate = self._copy_job(task, candidate=True)
        jobs = self._existing_jobs(
            env.local_transmit_task[ue], env.ue_transmission_queue[ue]
        )
        jobs.append(candidate)
        deadline = t + env.max_delay - 1

        def tx_cap_fn(job):
            if capacity_override_per_sec is not None:
                return cap_per_slot
            return float(env.tran_cap_ue[ue, job["edge"]])

        tx = self._serve_fifo_with_waste(
            jobs, t, deadline, tx_cap_fn, collect_completions=True
        )
        tx_seconds = (task["SIZE"] / cap_per_slot) * env.duration
        full_tx_energy = float(env.ue_p_tran * tx_seconds)

        result = {
            "action": action,
            "action_name": self.ACTION_NAMES.get(action, f"edge_{edge}"),
            "tx_energy": full_tx_energy,
            "idle_energy": float("inf"),
            "ue_energy": float("inf"),
            "objective_energy": float("inf"),
            "feasible": False,
            "tx_feasible": bool(tx["feasible"]),
            "deadline_slack": -1,
            "edge_active_users": float(env.edge_ue_m[edge]),
        }

        if not tx["feasible"]:
            wasted_tx_energy = float(
                env.ue_p_tran * env.duration * tx.get("wasted_slot_equivalent", 0.0)
            )
            result["wasted_energy"] = wasted_tx_energy
            result["blocking_slots"] = int(tx.get("blocking_slots", 0))
            result["predicted_delay_slots"] = int(env.max_delay + 1)
            return result

        edge_result = self._simulate_edge(
            env, ue, edge, tx["completions"], tx["completion_slot"]
        )
        result["edge_active_users"] = float(edge_result["active_users"])

        if not edge_result["feasible"]:
            # TX finished, so full TX energy was spent, plus waiting idle until deadline.
            wait_slots = max(deadline - int(tx["completion_slot"]), 0)
            wasted_idle = float(env.ue_p_idle * env.duration * wait_slots)
            result["wasted_energy"] = full_tx_energy + wasted_idle
            result["blocking_slots"] = int(math.ceil(task["SIZE"] / cap_per_slot))
            result["predicted_delay_slots"] = int(env.max_delay + 1)
            return result

        idle_energy = float(
            env.ue_p_idle * env.duration * edge_result["idle_slot_equivalent"]
        )
        delay_slots = int(edge_result["completion_slot"] - t + 1)
        result.update(
            feasible=True,
            idle_energy=idle_energy,
            ue_energy=full_tx_energy + idle_energy,
            objective_energy=full_tx_energy + idle_energy,
            wasted_energy=0.0,
            blocking_slots=0,
            tx_completion_slot=int(tx["completion_slot"]),
            edge_completion_slot=int(edge_result["completion_slot"]),
            predicted_delay_slots=delay_slots,
            deadline_slack=max(env.max_delay - delay_slots, 0),
        )
        return result

    def select(
        self,
        env,
        ue: int,
        original_action: int,
        q_values: np.ndarray | None = None,
        capacity_override_per_sec: float | None = None,
        capacity_innovation: float = 0.0,
    ):
        t0 = time.perf_counter()
        original_action = int(original_action)
        size = float(env.arrive_task_size[env.time_count, ue])
        density = float(env.arrive_task_dens[env.time_count, ue])
        if size <= 0:
            return original_action, None
        if density <= 0:
            raise ValueError("Arriving task must have positive computation density")

        eff_cap = (
            float(capacity_override_per_sec)
            if capacity_override_per_sec is not None
            else float(env.tran_cap_ue[ue, 0] / env.duration)
        )

        estimates = [self.estimate_local_detailed(env, ue)]
        estimates.extend(
            self.estimate_edge_detailed(
                env, ue, edge, capacity_override_per_sec=capacity_override_per_sec
            )
            for edge in range(env.n_edge)
        )

        feasible = [item for item in estimates if item["feasible"]]
        q_arr = None
        if q_values is not None:
            q_arr = np.asarray(q_values, dtype=float).reshape(-1)
            if q_arr.shape[0] != env.n_actions or not np.all(np.isfinite(q_arr)):
                q_arr = None

        trust_gate = self.compute_trust_gate(eff_cap, capacity_innovation=capacity_innovation)
        feasible_mask = [bool(item["feasible"]) for item in estimates]

        if feasible:
            # Compute stress/envelope/innovation-gated Q-value bonus over feasible actions.
            q_bonus = {item["action"]: 0.0 for item in feasible}
            if self.use_q_guidance and q_arr is not None and len(feasible) > 1:
                feas_qs = np.array([q_arr[item["action"]] for item in feasible], dtype=float)
                q_span = float(np.max(feas_qs) - np.min(feas_qs))
                if q_span > 1e-12:
                    q_min = float(np.min(feas_qs))
                    for item in feasible:
                        norm_adv = (q_arr[item["action"]] - q_min) / q_span
                        q_bonus[item["action"]] = self.gamma_q * trust_gate * norm_adv

            scored = []
            for item in feasible:
                slack_pen = self.lambda_slack / (item["deadline_slack"] + 1.0)
                edge_pen = (
                    self.lambda_edge_balance * (item["edge_active_users"] / max(env.n_ue, 1))
                    if item["action"] > 0
                    else 0.0
                )
                score = item["ue_energy"] + slack_pen + edge_pen - q_bonus[item["action"]]
                item["q_shield_score"] = float(score)
                scored.append((score, item))

            best_score = min(s for s, _ in scored)
            orig_item = estimates[original_action]
            orig_score = orig_item.get("q_shield_score", float("inf"))
            if orig_item["feasible"] and orig_score <= best_score + self.energy_tolerance:
                chosen = original_action
                reason = "retain_original_optimal"
            else:
                # Deterministic tie-breaking: optionally prefer lower edge load, then Q-value (if guided), then action.
                best_candidates = [
                    it for s, it in scored if s <= best_score + self.energy_tolerance
                ]
                best = min(
                    best_candidates,
                    key=lambda it: (
                        it["edge_active_users"] if self.use_edge_tiebreak else 0.0,
                        -(q_arr[it["action"]] if (self.use_q_guidance and q_arr is not None) else 0.0),
                        it["action"],
                    ),
                )
                chosen = best["action"]
                reason = (
                    "override_original_infeasible"
                    if not orig_item["feasible"]
                    else "override_q_shield_score"
                )
        else:
            # No action is predicted deadline-feasible.
            if self.use_waste_fallback:
                # Minimize wasted battery energy and collateral queue blocking.
                # A route whose backlog already exceeds deadline has wasted_energy=0,
                # blocking_slots=0, preventing energy waste and cascading failures.
                best = min(
                    estimates,
                    key=lambda it: (
                        it["wasted_energy"] + self.eta_block * it["blocking_slots"],
                        it["wasted_energy"],
                        it["action"],
                    ),
                )
                chosen = best["action"]
                reason = (
                    "retain_infeasible_min_waste"
                    if chosen == original_action
                    else "override_infeasible_min_waste"
                )
            else:
                chosen = original_action
                reason = "retain_no_feasible_action"

        self.decision_times_s.append(time.perf_counter() - t0)
        decision = {
            "time": int(env.time_count),
            "ue": int(ue),
            "size": size,
            "density": density,
            "effective_transmission_capacity": eff_cap,
            "trust_gate": trust_gate,
            "capacity_innovation": float(capacity_innovation),
            "feasible_mask": feasible_mask,
            "original_action": original_action,
            "selected_action": int(chosen),
            "overridden": bool(chosen != original_action),
            "reason": reason,
            "estimates": estimates,
        }
        self.decisions.append(decision)
        return int(chosen), decision
