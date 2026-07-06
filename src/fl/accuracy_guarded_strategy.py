"""
Deterministic accuracy-guarded adaptive strategy for Experiment 12.

This strategy keeps FedAvg aggregation, client training, data, and evaluation
unchanged. It only adapts per-round server decisions already supported by the
client protocol:
  - client participation
  - FP32 vs configured 16-bit low precision training
  - FP32 vs INT8 delta transport
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from flwr.common import FitIns, FitRes, Parameters, Scalar
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy

from src.fl.strategy import FedAvgQuant

log = logging.getLogger(__name__)


@dataclass
class ClientRuntimeState:
    client_id: int
    profile: str
    selected_rounds: int = 0
    completed_rounds: int = 0
    failed_rounds: int = 0
    dropout_rounds: int = 0
    consecutive_failures: int = 0
    cooldown_rounds_remaining: int = 0
    last_train_time_s: Optional[float] = None
    ema_train_time_s: Optional[float] = None
    last_loss: Optional[float] = None
    ema_loss: Optional[float] = None
    fallback_count: int = 0
    decode_fail_count: int = 0
    last_precision: str = "fp32"
    last_transport: str = "fp32"

    @property
    def success_rate(self) -> float:
        if self.selected_rounds <= 0:
            return 1.0
        return float(self.completed_rounds) / float(self.selected_rounds)


@dataclass
class AccuracyGuardState:
    round_idx: int = 0
    prev_global_accuracy: float = 0.0
    prev_accuracy_delta: float = 0.0
    ema_accuracy_delta: float = 0.0
    bad_delta_streak: int = 0
    recovery_mode: bool = False


class AccuracyGuardedFedAvgQuant(FedAvgQuant):
    """
    Experiment 12 strategy.

    The policy is intentionally small and deterministic. It uses an accuracy
    guard to decide whether efficiency choices are allowed, then scores clients
    using recent completion, runtime, fallback, and decode signals.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.guard_state = AccuracyGuardState()
        self.client_runtime: Dict[int, ClientRuntimeState] = {
            int(p.id): ClientRuntimeState(
                client_id=int(p.id),
                profile=str(p.profile),
            )
            for p in self.cfg.clients.profiles
        }
        self._last_exp12_policy: Dict[str, dict] = {}
        self._last_exp12_recovery_mode = False
        self._last_exp12_client_scores: Dict[str, float] = {}
        self._last_exp12_selected: List[str] = []

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: ClientManager,
    ) -> List[Tuple[ClientProxy, FitIns]]:
        records = self._available_client_records(client_manager)
        if not records:
            log.warning("[Exp12] round=%d no available clients", server_round)
            self._clear_last_policy()
            return []

        available_ids = [logical_id for logical_id, _, _ in records]
        scores = {
            cid: self._score_client(cid, server_round)
            for cid in available_ids
        }
        selected_ids = self._select_clients(available_ids, scores, server_round)
        selected_set = set(selected_ids)

        instructions: List[Tuple[ClientProxy, FitIns]] = []
        round_assignment: Dict[str, int] = {}
        round_transport: Dict[str, str] = {}
        proxy_map: Dict[str, str] = {}
        policy_rows: Dict[str, dict] = {}

        for logical_id, proxy_cid, proxy in records:
            if logical_id not in selected_set:
                continue
            bits = self._assign_training_bits(logical_id, server_round)
            transport = self._assign_transport(logical_id, server_round)
            policy_action = self._policy_action(bits, transport)
            fit_cfg: Dict[str, Scalar] = {
                "quant_bits": int(bits),
                "transport_dtype": str(transport),
                "policy_action": int(policy_action),
                "round": int(server_round),
            }
            instructions.append((proxy, FitIns(parameters, fit_cfg)))

            cid = str(logical_id)
            round_assignment[cid] = int(bits)
            round_transport[cid] = str(transport)
            proxy_map[str(proxy.cid)] = cid
            policy_rows[cid] = {
                "client_id": logical_id,
                "score": float(scores.get(logical_id, 0.0)),
                "selected": 1,
                "quant_bits": int(bits),
                "transport_dtype": str(transport),
                "recovery_mode": int(self.guard_state.recovery_mode),
                "cooldown_remaining": int(
                    self.client_runtime[logical_id].cooldown_rounds_remaining
                ),
                "success_rate": float(self.client_runtime[logical_id].success_rate),
            }

        # Absolute guard: never return no clients if any are available.
        if not instructions:
            logical_id, _, proxy = max(
                records,
                key=lambda item: scores.get(item[0], 0.0),
            )
            cid = str(logical_id)
            fit_cfg = {
                "quant_bits": 32,
                "transport_dtype": "fp32",
                "policy_action": 1,
                "round": int(server_round),
            }
            instructions.append((proxy, FitIns(parameters, fit_cfg)))
            round_assignment[cid] = 32
            round_transport[cid] = "fp32"
            proxy_map[str(proxy.cid)] = cid
            policy_rows[cid] = {
                "client_id": logical_id,
                "score": float(scores.get(logical_id, 0.0)),
                "selected": 1,
                "quant_bits": 32,
                "transport_dtype": "fp32",
                "recovery_mode": int(self.guard_state.recovery_mode),
                "cooldown_remaining": int(
                    self.client_runtime[logical_id].cooldown_rounds_remaining
                ),
                "success_rate": float(self.client_runtime[logical_id].success_rate),
            }

        self._last_fit_quant_assignment = round_assignment
        self._last_fit_transport_assignment = round_transport
        self._last_fit_proxy_map = proxy_map
        self._last_ppo_actions = {}
        self._last_exp12_policy = policy_rows
        self._last_exp12_recovery_mode = bool(self.guard_state.recovery_mode)
        self._last_exp12_client_scores = {
            str(cid): float(score) for cid, score in scores.items()
        }
        self._last_exp12_selected = sorted(round_assignment.keys(), key=lambda x: int(x))

        log.info(
            "[Exp12] round=%d selected=%s recovery=%d policy=%s",
            server_round,
            self._last_exp12_selected,
            int(self.guard_state.recovery_mode),
            list(policy_rows.values()),
        )
        return instructions

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        metrics_by_cid = self._collect_result_metrics(results)
        aggregated_params, metrics = super().aggregate_fit(
            server_round, results, failures
        )
        self._update_policy_state(server_round, metrics_by_cid)
        self._append_exp12_diagnostics(server_round)
        return aggregated_params, metrics

    def _available_client_records(
        self,
        client_manager: ClientManager,
    ) -> List[Tuple[int, str, ClientProxy]]:
        try:
            min_required = max(1, int(self.cfg.fl.min_clients_per_round))
            if int(client_manager.num_available()) < min_required:
                client_manager.wait_for(num_clients=min_required, timeout=30)
        except Exception:
            pass

        records = self._client_records_snapshot(client_manager)
        stable_available = sum(
            1
            for logical_id, _, _ in records
            if self.client_runtime[logical_id].profile in ("strong", "medium")
        )
        min_required = max(1, int(self.cfg.fl.min_clients_per_round))
        if stable_available < min_required:
            try:
                client_manager.wait_for(
                    num_clients=int(self.cfg.clients.count),
                    timeout=60,
                )
            except Exception:
                pass
            records = self._client_records_snapshot(client_manager)
        return records

    def _client_records_snapshot(
        self,
        client_manager: ClientManager,
    ) -> List[Tuple[int, str, ClientProxy]]:
        used_ids: set[int] = set()
        records: List[Tuple[int, str, ClientProxy]] = []
        for proxy_cid, proxy in dict(client_manager.all()).items():
            logical_id = self._resolve_logical_client_id_for_fit(
                proxy_cid=str(proxy_cid),
                client_proxy=proxy,
                used_ids=used_ids,
            )
            used_ids.add(logical_id)
            records.append((logical_id, str(proxy_cid), proxy))
        records.sort(key=lambda item: item[0])
        return records

    def _select_clients(
        self,
        available_ids: List[int],
        scores: Dict[int, float],
        server_round: int,
    ) -> List[int]:
        min_required = max(1, int(self.cfg.fl.min_clients_per_round))
        target = max(min_required, int(self.cfg.strategy.target_selected_clients))
        target = min(target, len(available_ids))

        preferred_ids = [
            cid for cid in available_ids
            if self.client_runtime[cid].profile in ("strong", "medium")
        ]
        selection_pool = preferred_ids if len(preferred_ids) >= min_required else available_ids
        target = min(target, len(selection_pool))

        eligible = [
            cid for cid in selection_pool
            if self.client_runtime[cid].cooldown_rounds_remaining <= 0
        ]
        if len(eligible) < min_required:
            eligible = list(selection_pool)

        if server_round <= int(self.cfg.strategy.warmup_rounds):
            ranked = sorted(selection_pool, key=lambda cid: self._profile_rank(cid), reverse=True)
        else:
            ranked = sorted(
                eligible,
                key=lambda cid: (scores.get(cid, 0.0), -cid),
                reverse=True,
            )

        selected = ranked[:target]
        if len(selected) < min_required:
            fill = [
                cid for cid in sorted(
                    selection_pool,
                    key=lambda c: (scores.get(c, 0.0), -c),
                    reverse=True,
                )
                if cid not in selected
            ]
            selected.extend(fill[: min_required - len(selected)])
        return sorted(selected)

    def _score_client(self, cid: int, server_round: int) -> float:
        state = self.client_runtime[cid]
        score = self._profile_rank(cid)
        score += 0.8 * state.success_rate
        if state.ema_loss is not None:
            score += min(0.4, max(0.0, float(state.ema_loss) / 5.0))

        median_time = self._median_ema_train_time()
        if state.ema_train_time_s is not None and median_time is not None:
            slow_ratio = state.ema_train_time_s / max(1e-6, median_time)
            if slow_ratio > float(self.cfg.strategy.slow_time_multiplier):
                score -= min(0.8, 0.2 * slow_ratio)

        score -= 0.4 * min(3, state.consecutive_failures)
        score -= 0.2 * min(3, state.fallback_count)
        score -= 0.4 * min(3, state.decode_fail_count)
        if state.cooldown_rounds_remaining > 0:
            score -= 1.0
        if self.guard_state.recovery_mode and state.success_rate >= 0.8:
            score += 0.3
        return float(score)

    def _assign_training_bits(self, cid: int, server_round: int) -> int:
        state = self.client_runtime[cid]
        if state.fallback_count > int(self.cfg.strategy.max_fallbacks_for_bf16):
            return 32
        return 32

    def _assign_transport(self, cid: int, server_round: int) -> str:
        state = self.client_runtime[cid]
        if self.cfg.quantization.transport_mode != "delta":
            return "fp32"
        if server_round <= int(self.cfg.strategy.warmup_rounds):
            return "fp32"
        if self.guard_state.recovery_mode:
            return "fp32"
        if state.decode_fail_count > int(self.cfg.strategy.max_decode_failures_for_int8):
            return "fp32"
        if state.success_rate < float(self.cfg.strategy.min_success_rate_for_int8_transport):
            return "fp32"
        if state.profile in ("weak", "extreme_weak", "ultra_extreme"):
            return "int8"
        median_time = self._median_ema_train_time()
        if state.ema_train_time_s is not None and median_time is not None:
            if state.ema_train_time_s > median_time * float(self.cfg.strategy.slow_time_multiplier):
                return "int8"
        return "fp32"

    def _update_policy_state(
        self,
        server_round: int,
        metrics_by_cid: Dict[int, Dict[str, Scalar]],
    ) -> None:
        round_log = self.last_round_log or {}
        selected_raw = round_log.get(
            "fit_requested_clients",
            round_log.get("selected_clients", []),
        )
        completed_raw = round_log.get(
            "fit_completed_clients",
            round_log.get("selected_clients", []),
        )
        failed_raw = round_log.get("fit_failed_clients", [])
        if not failed_raw:
            failed_raw = [
                item.get("client_id")
                for item in round_log.get("fit_failures", [])
                if isinstance(item, dict) and item.get("client_id") is not None
            ]
        selected = {int(cid) for cid in selected_raw}
        completed = {int(cid) for cid in completed_raw}
        failed = {int(cid) for cid in failed_raw}
        dropped = {int(cid) for cid in round_log.get("dropout_clients", [])}

        for state in self.client_runtime.values():
            if state.cooldown_rounds_remaining > 0:
                state.cooldown_rounds_remaining -= 1

        for cid in selected:
            state = self.client_runtime[cid]
            state.selected_rounds += 1
            if cid in completed and cid not in dropped:
                state.completed_rounds += 1
                state.consecutive_failures = 0
            else:
                state.failed_rounds += 1
                state.consecutive_failures += 1
                if state.consecutive_failures >= 2:
                    state.cooldown_rounds_remaining = int(self.cfg.strategy.cooldown_rounds)
            if cid in dropped or cid in failed:
                state.dropout_rounds += 1

            m = metrics_by_cid.get(cid, {})
            self._update_client_metrics(state, m, round_log)

        acc_delta = float(round_log.get("accuracy_delta", 0.0) or 0.0)
        global_acc = float(round_log.get("global_accuracy", 0.0) or 0.0)
        alpha = float(self.cfg.strategy.ema_alpha)
        if server_round <= 1:
            self.guard_state.ema_accuracy_delta = acc_delta
        else:
            self.guard_state.ema_accuracy_delta = (
                alpha * acc_delta + (1.0 - alpha) * self.guard_state.ema_accuracy_delta
            )

        if acc_delta < -0.001 or self.guard_state.ema_accuracy_delta < -0.0005:
            self.guard_state.bad_delta_streak += 1
        else:
            self.guard_state.bad_delta_streak = 0

        self.guard_state.round_idx = int(server_round)
        self.guard_state.prev_global_accuracy = global_acc
        self.guard_state.prev_accuracy_delta = acc_delta
        self.guard_state.recovery_mode = (
            self.guard_state.bad_delta_streak >= int(self.cfg.strategy.recovery_patience)
        )

    def _update_client_metrics(
        self,
        state: ClientRuntimeState,
        metrics: Dict[str, Scalar],
        round_log: dict,
    ) -> None:
        alpha = float(self.cfg.strategy.ema_alpha)
        train_time = metrics.get("train_time_s")
        if train_time is not None:
            state.last_train_time_s = float(train_time)
            state.ema_train_time_s = self._ema(state.ema_train_time_s, float(train_time), alpha)
        loss = metrics.get("train_loss")
        if loss is not None and float(loss) >= 0.0:
            state.last_loss = float(loss)
            state.ema_loss = self._ema(state.ema_loss, float(loss), alpha)

        fallback_reason = str(metrics.get("quant_fallback_reason", "")).strip()
        if fallback_reason:
            state.fallback_count += 1

        cid = str(state.client_id)
        decode_success = round_log.get("decode_success", {})
        if isinstance(decode_success, dict) and cid in decode_success:
            if int(decode_success.get(cid, 1)) != 1:
                state.decode_fail_count += 1

        precision_actual = str(metrics.get("training_precision_actual", "")).strip()
        transport_actual = str(metrics.get("transport_dtype_actual", "")).strip()
        if precision_actual:
            state.last_precision = precision_actual
        if transport_actual:
            state.last_transport = transport_actual

    def _collect_result_metrics(
        self,
        results: List[Tuple[ClientProxy, FitRes]],
    ) -> Dict[int, Dict[str, Scalar]]:
        out: Dict[int, Dict[str, Scalar]] = {}
        for _, fit_res in results:
            metrics = dict(fit_res.metrics or {})
            cid_raw = metrics.get("client_id")
            cid = self._parse_logical_cid(cid_raw)
            if cid is not None:
                out[cid] = metrics
        return out

    def _append_exp12_diagnostics(self, server_round: int) -> None:
        if not self.last_round_log:
            return
        self.last_round_log["exp12_policy"] = {
            "name": "accuracy_guarded",
            "recovery_mode": int(self._last_exp12_recovery_mode),
            "ema_accuracy_delta": float(self.guard_state.ema_accuracy_delta),
            "bad_delta_streak": int(self.guard_state.bad_delta_streak),
            "selected_clients": self._last_exp12_selected,
            "client_scores": self._last_exp12_client_scores,
            "decisions": self._last_exp12_policy,
            "client_state": {
                str(cid): {
                    "success_rate": float(state.success_rate),
                    "selected_rounds": int(state.selected_rounds),
                    "completed_rounds": int(state.completed_rounds),
                    "failed_rounds": int(state.failed_rounds),
                    "consecutive_failures": int(state.consecutive_failures),
                    "cooldown_rounds_remaining": int(state.cooldown_rounds_remaining),
                    "ema_train_time_s": state.ema_train_time_s,
                    "ema_loss": state.ema_loss,
                    "fallback_count": int(state.fallback_count),
                    "decode_fail_count": int(state.decode_fail_count),
                    "last_precision": state.last_precision,
                    "last_transport": state.last_transport,
                }
                for cid, state in sorted(self.client_runtime.items())
            },
        }
        log_path = Path(self.output_dir) / f"round_{server_round:03d}.json"
        try:
            with open(log_path, "w") as f:
                json.dump(self.last_round_log, f, indent=2)
        except Exception as err:
            log.warning("[Exp12] failed to append diagnostics: %s: %s", type(err).__name__, err)

    def _clear_last_policy(self) -> None:
        self._last_fit_quant_assignment = {}
        self._last_fit_transport_assignment = {}
        self._last_fit_proxy_map = {}
        self._last_exp12_policy = {}
        self._last_exp12_client_scores = {}
        self._last_exp12_selected = []

    def _profile_rank(self, cid: int) -> float:
        profile = self.client_runtime[cid].profile
        ranks = {
            "strong": 1.2,
            "medium": 1.0,
            "medium_low": 0.9,
            "weak": 0.75,
            "extreme_weak": 0.55,
            "ultra_extreme": 0.4,
        }
        return float(ranks.get(profile, 0.8))

    def _median_ema_train_time(self) -> Optional[float]:
        vals = [
            s.ema_train_time_s for s in self.client_runtime.values()
            if s.ema_train_time_s is not None and s.ema_train_time_s > 0.0
        ]
        if not vals:
            return None
        vals = sorted(float(v) for v in vals)
        mid = len(vals) // 2
        if len(vals) % 2:
            return vals[mid]
        return (vals[mid - 1] + vals[mid]) / 2.0

    @staticmethod
    def _ema(old: Optional[float], new: float, alpha: float) -> float:
        if old is None:
            return float(new)
        return float(alpha * new + (1.0 - alpha) * old)

    @staticmethod
    def _policy_action(bits: int, transport: str) -> int:
        if bits == 32:
            return 1
        if bits == 16 and transport == "int8":
            return 3
        if bits == 16:
            return 2
        return 1
