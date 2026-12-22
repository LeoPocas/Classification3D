import json
import math
import os
import re
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from utils import LOGS_DIR

# Regex dinâmica para detectar qualquer partição no padrão "_TrainData_<N>pct"
# (ex.: _TrainData_10pct, _TrainData_20pct, _TrainData_30pct, _TrainData_50pct, etc.)
TRAIN_SUBSET_PATTERN = re.compile(r"_TrainData_(\d+pct)$")

# Filtro de datasets ativos (use ("incor", "mms") ou None para incluir todos)
ACTIVE_DATASETS: Optional[Tuple[str, ...]] = ("incor",)

# ==============================================================================
# TOGGLES DE EXECUÇÃO E MÉTRICA INICIAL
# ==============================================================================
# False -> Inicia em Benefício Clínico ponderado (B_cand, B_ref, ΔB_rel)
# True  -> Inicia em Acurácia normal (Acc_cand, Acc_ref, ΔAcc_rel)
# (Também alternável dinamicamente via toggle no dashboard HTML)
USE_STANDARD_ACCURACY: bool = False

# Toggle simples para habilitar/desabilitar a geração dos arquivos PNG estáticos
SAVE_STATIC_PNGS: bool = False
OPEN_INTERACTIVE_DASHBOARD: bool = True

TIME_TOLERANCE_MIN = 0.1  # 6s de tolerância para evitar degraus verticais na fronteira empírica

# ==============================================================================
# 1. PESOS DE RISCO CLÍNICO (CUSTO RELATIVO DOS ERROS NA MATRIZ DE CONFUSÃO)
# ==============================================================================
BASE_WEIGHTS = {
    "w_fn": 2.0,     # Falso Negativo (doente -> normal): maior gravidade clínica
    "w_cross": 1.5,  # Erro Cruzado (HCM <-> DCM): detecta doença, mas erra o subtipo
    "w_fp": 1.0,     # Falso Positivo (normal -> doente): menor gravidade imediata
}

# ==============================================================================
# 2. PARÂMETROS DA CURVA HÍBRIDA E DA PROJEÇÃO ORTOGONAL POR ESTRATO
# ==============================================================================
# Nota: "acc_ref": None calcula automaticamente a acurácia do classificador majoritário
#       max(n_nor, n_hcm, n_dcm) / n_total. Defina um float (ex.: 0.55) para fixar.
HYBRID_CLINICAL_CONFIG: Dict[Tuple[str, str], Dict[str, Optional[float]]] = {
    ("incor", "100pct"): {
        "delta_b_max": 0.81,
        "t_sat_min": 4.0,
        "slope_lambda": 0.0005,
        "t_budget_min": None,
        "delta_b_per_min": 0.025,
        "alpha_orth": 4.0,
        "b_ref": 0.55,
        "acc_ref": None,
    },
    ("incor", "50pct"): {
        "delta_b_max": 0.74,
        "t_sat_min": 3.5,
        "slope_lambda": 0.0007,
        "t_budget_min": None,
        "delta_b_per_min": 0.028,
        "alpha_orth": 3.5,
        "b_ref": 0.55,
        "acc_ref": None,
    },
    ("incor", "30pct"): {
        "delta_b_max": 0.65,
        "t_sat_min": 3.0,
        "slope_lambda": 0.0010,
        "t_budget_min": None,
        "delta_b_per_min": 0.030,
        "alpha_orth": 3.0,
        "b_ref": 0.55,
        "acc_ref": None,
    },
    ("incor", "20pct"): {
        "delta_b_max": 0.58,
        "t_sat_min": 2.5,
        "slope_lambda": 0.0012,
        "t_budget_min": None,
        "delta_b_per_min": 0.032,
        "alpha_orth": 3.0,
        "b_ref": 0.55,
        "acc_ref": None,
    },
    ("incor", "10pct"): {
        "delta_b_max": 0.48,
        "t_sat_min": 2.0,
        "slope_lambda": 0.0015,
        "t_budget_min": None,
        "delta_b_per_min": 0.035,
        "alpha_orth": 3.0,
        "b_ref": 0.55,
        "acc_ref": None,
    },
    ("incor", "default"): {
        "delta_b_max": 0.65,
        "t_sat_min": 3.0,
        "slope_lambda": 0.0010,
        "t_budget_min": None,
        "delta_b_per_min": 0.030,
        "alpha_orth": 3.0,
        "b_ref": 0.55,
        "acc_ref": None,
    },
    ("mms", "100pct"): {
        "delta_b_max": 0.62,
        "t_sat_min": 6.0,
        "slope_lambda": 0.0004,
        "t_budget_min": None,
        "delta_b_per_min": 0.020,
        "alpha_orth": 3.0,
        "b_ref": None,
        "acc_ref": None,
    },
    ("mms", "30pct"): {
        "delta_b_max": 0.55,
        "t_sat_min": 4.0,
        "slope_lambda": 0.0008,
        "t_budget_min": None,
        "delta_b_per_min": 0.025,
        "alpha_orth": 3.0,
        "b_ref": None,
        "acc_ref": None,
    },
    ("default", "default"): {
        "delta_b_max": 0.75,
        "t_sat_min": 5.0,
        "slope_lambda": 0.0005,
        "t_budget_min": None,
        "delta_b_per_min": 0.025,
        "alpha_orth": 3.0,
        "b_ref": None,
        "acc_ref": None,
    },
}


def _get_stratum_config(dataset: str, regime: str) -> Dict[str, Optional[float]]:
    """Busca a configuração do estrato com fallback hierárquico para novas partições."""
    if (dataset, regime) in HYBRID_CLINICAL_CONFIG:
        return HYBRID_CLINICAL_CONFIG[(dataset, regime)]
    if (dataset, "default") in HYBRID_CLINICAL_CONFIG:
        return HYBRID_CLINICAL_CONFIG[(dataset, "default")]
    return HYBRID_CLINICAL_CONFIG[("default", "default")]


def _regime_sort_key(regime: str) -> Tuple[int, str]:
    """Ordena partições numericamente de forma decrescente (100pct -> 50pct -> 30pct -> 20pct -> 10pct)."""
    match = re.match(r"^(\d+)pct$", regime)
    if match:
        return (-int(match.group(1)), regime)
    return (0, regime)


@dataclass
class RunMetrics:
    """Métricas brutas de uma única execução (seed/fold)."""

    name: str
    fn: float
    fp: float
    cross_err: float
    n_nor: float
    n_hcm: float
    n_dcm: float
    accuracy: float
    train_seconds: float

    @property
    def n_total(self) -> float:
        return self.n_nor + self.n_hcm + self.n_dcm

    @property
    def train_minutes(self) -> float:
        return self.train_seconds / 60.0

    def compute_clinical_metrics(
        self,
        w_fn: float = 2.0,
        w_cross: float = 1.5,
        w_fp: float = 1.0,
        b_ref_override: Optional[float] = None,
    ) -> Tuple[float, float, float, float, float]:
        """Calcula (b_ref, b_cand, delta_b_rel, loss_ref, loss_cand) para esta execução."""
        max_w = max(w_fn, w_cross, w_fp)
        if b_ref_override is not None:
            b_ref = float(b_ref_override)
            loss_ref = max(0.0, 1.0 - b_ref)
        else:
            loss_ref = (w_fn * 0.0 + w_cross * self.n_dcm + w_fp * self.n_nor) / (self.n_total * max_w)
            b_ref = max(0.0, 1.0 - loss_ref)

        loss_cand = (w_fn * self.fn + w_cross * self.cross_err + w_fp * self.fp) / (self.n_total * max_w)
        b_cand = max(0.0, 1.0 - loss_cand)

        rem_margin = 1.0 - b_ref
        delta_b_rel = 0.0 if rem_margin <= 1e-9 else max(0.0, (b_cand - b_ref) / rem_margin)
        return b_ref, b_cand, delta_b_rel, loss_ref, loss_cand

    def compute_accuracy_metrics(
        self,
        acc_ref_override: Optional[float] = None,
    ) -> Tuple[float, float, float, float, float]:
        """Calcula (acc_ref, acc_cand, delta_acc_rel, err_ref, err_cand) para esta execução."""
        if acc_ref_override is not None:
            acc_ref = float(acc_ref_override)
        else:
            acc_ref = max(self.n_nor, self.n_hcm, self.n_dcm) / self.n_total

        acc_cand = float(self.accuracy)
        err_ref = max(0.0, 1.0 - acc_ref)
        err_cand = max(0.0, 1.0 - acc_cand)

        rem_margin = 1.0 - acc_ref
        delta_acc_rel = 0.0 if rem_margin <= 1e-9 else max(0.0, (acc_cand - acc_ref) / rem_margin)
        return acc_ref, acc_cand, delta_acc_rel, err_ref, err_cand


def _clinical_hybrid_scalar(t: float, delta_b_max: float, k: float, slope_lambda: float) -> float:
    return delta_b_max * (1.0 - math.exp(-k * t)) + slope_lambda * t


def _clinical_hybrid_array(t: np.ndarray, delta_b_max: float, k: float, slope_lambda: float) -> np.ndarray:
    return delta_b_max * (1.0 - np.exp(-k * t)) + slope_lambda * t


def _loss_hybrid_scalar(t: float, loss_ref: float, delta_l_max: float, k: float, slope_lambda_loss: float) -> float:
    val = loss_ref - delta_l_max * (1.0 - math.exp(-k * t)) - slope_lambda_loss * t
    return max(0.0, val)


def _loss_hybrid_array(
    t: np.ndarray, loss_ref: float, delta_l_max: float, k: float, slope_lambda_loss: float
) -> np.ndarray:
    vals = loss_ref - delta_l_max * (1.0 - np.exp(-k * t)) - slope_lambda_loss * t
    return np.maximum(0.0, vals)


def _classify_projection_direction(
    t_val: float,
    t_closest: float,
    y_val: float,
    y_closest: float,
    t_budget: float,
    y_scale: float,
    d_perp: float,
    higher_is_better: bool = True,
) -> str:
    """Classifica a orientação e o lado da projeção ortogonal no espaço normalizado."""
    if abs(d_perp) <= 1e-5:
        return "Sobre a curva"
    if d_perp < 0:
        return "Acima da curva (bônus)" if higher_is_better else "Abaixo da curva (bônus)"

    dt_norm = abs(t_val - t_closest) / max(1e-6, t_budget)
    dy_norm = abs(y_closest - y_val) / max(1e-6, y_scale)
    ratio_t = dt_norm / max(1e-9, dt_norm + dy_norm)

    if ratio_t >= 0.65:
        return "Horizontal (subida)" if higher_is_better else "Horizontal (descida)"
    if ratio_t <= 0.35:
        return "Vertical (cauda)"
    return "Mista (joelho)"


def _dataset_from_group(group_name: str) -> str:
    lower = group_name.lower()
    if lower.startswith("incor_"):
        return "incor"
    if lower.startswith("mms_"):
        return "mms"
    return "unknown"


def _parse_group_structure(group_name: str) -> Tuple[str, str, str]:
    subset_tag = ""
    regime = "100pct"
    base_name = group_name

    subset_match = TRAIN_SUBSET_PATTERN.search(group_name)
    if subset_match:
        subset_tag = subset_match.group(0)
        regime = subset_match.group(1)
        base_name = group_name[: subset_match.start()]

    tech_match = re.match(
        r"^(?P<dataset>incor|mms)_(?P<model>dual|concat|early_channel)_"
        r"(?P<stopping>full|earlyStop)(?:_|$)",
        base_name,
    )
    core_technique = tech_match.group(0).rstrip("_") if tech_match else base_name
    technique = f"{core_technique}{subset_tag}"
    preprocessing = base_name.removeprefix(f"{core_technique}_") or "Baseline_Raw"
    return technique, regime, preprocessing


def _compact_label(name: str, max_len: int = 40) -> str:
    compact = (
        name.replace("CLAHE_Norm_min_max_Aug_", "CLAHE+MM+Aug_")
        .replace("CLAHE_Norm_min_max", "CLAHE+MM")
        .replace("Norm_min_max", "Norm_MM")
    )
    return compact if len(compact) <= max_len else compact[: max_len - 2] + ".."


def _model_and_stopping_label(technique: str) -> str:
    match = re.match(
        r"^(?:incor|mms)_(?P<model>dual|concat|early_channel)_(?P<stopping>full|earlyStop)(?:_|$)",
        technique,
    )
    if not match:
        return technique

    stopping = "early_stop" if match.group("stopping") == "earlyStop" else "full"
    return f"{match.group('model')} / {stopping}"


def _extract_train_seconds(timing: dict) -> float:
    preferred_keys = (
        "training_seconds",
        "train_seconds",
        "training_time_seconds",
        "train_time_seconds",
        "training_time",
        "train_time",
        "fit_seconds",
    )
    for key in preferred_keys:
        val = timing.get(key)
        if isinstance(val, (int, float)) and float(val) > 0:
            return float(val)

    for key, val in timing.items():
        if "train" in key.lower() and isinstance(val, (int, float)) and float(val) > 0:
            return float(val)

    return 0.0


def _metrics_from_json(data: dict, name: str) -> Optional[RunMetrics]:
    results = data.get("results", {})
    matrix = np.asarray(results.get("confusion_matrix", []), dtype=float)
    timing = results.get("timing", {})

    if matrix.ndim != 2 or matrix.shape[0] < 3 or matrix.shape[1] < 3:
        return None

    train_seconds = _extract_train_seconds(timing)
    n_total = float(matrix.sum())
    if train_seconds <= 0 or n_total <= 0:
        return None

    fn = float(matrix[1:, 0].sum())
    fp = float(matrix[0, 1:].sum())
    cross_err = float(matrix[1, 2] + matrix[2, 1])
    accuracy = float(np.trace(matrix) / n_total)

    n_nor = float(matrix[0, :].sum())
    n_hcm = float(matrix[1, :].sum())
    n_dcm = float(matrix[2, :].sum())

    return RunMetrics(
        name=name,
        fn=fn,
        fp=fp,
        cross_err=cross_err,
        n_nor=n_nor,
        n_hcm=n_hcm,
        n_dcm=n_dcm,
        accuracy=accuracy,
        train_seconds=train_seconds,
    )


def load_aggregated_groups(
    logs_dir: str = LOGS_DIR,
    w_fn: float = 2.0,
    w_cross: float = 1.5,
    w_fp: float = 1.0,
    active_datasets: Optional[Tuple[str, ...]] = ACTIVE_DATASETS,
    use_standard_accuracy: bool = USE_STANDARD_ACCURACY,
) -> pd.DataFrame:
    mode_label = "Acurácia Normal (Acc)" if use_standard_accuracy else "Benefício Clínico (B_cand)"
    print(f"[1/4] Buscando arquivos JSON em: {logs_dir} | Modo inicial: {mode_label}", flush=True)
    if not os.path.isdir(logs_dir):
        raise FileNotFoundError(f"Diretório de logs não encontrado: {logs_dir}")

    json_files = [
        p for p in sorted(Path(logs_dir).rglob("*.json"))
        if not p.name.startswith("analysis_")
    ]

    records: List[dict] = []
    for path in json_files:
        group_name = path.parent.name
        dataset = _dataset_from_group(group_name)
        if active_datasets is not None and dataset not in active_datasets:
            continue

        technique, regime, preprocessing = _parse_group_structure(group_name)
        try:
            with path.open("r", encoding="utf-8") as stream:
                data = json.load(stream)

            metrics = _metrics_from_json(data, group_name)
            if metrics is not None:
                records.append(
                    {
                        "Dataset": dataset,
                        "Train_Regime": regime,
                        "Technique": technique,
                        "Group": group_name,
                        "Preprocessing": preprocessing,
                        "metrics": metrics,
                    }
                )
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as err:
            print(f"      Erro ao ler {path}: {err}", flush=True)

    if not records:
        return pd.DataFrame()

    raw_df = pd.DataFrame(records)
    rows: List[dict] = []
    group_cols = ["Dataset", "Train_Regime", "Technique", "Group", "Preprocessing"]
    for (dataset, regime, technique, group_name, preprocessing), gdf in raw_df.groupby(group_cols):
        ms: List[RunMetrics] = list(gdf["metrics"])
        cfg = _get_stratum_config(dataset, regime)
        b_ref_override = cfg.get("b_ref")
        acc_ref_override = cfg.get("acc_ref")

        per_run_clinical = [
            m.compute_clinical_metrics(w_fn=w_fn, w_cross=w_cross, w_fp=w_fp, b_ref_override=b_ref_override)
            for m in ms
        ]
        b_refs = [x[0] for x in per_run_clinical]
        b_cands = [x[1] for x in per_run_clinical]
        delta_bs = [x[2] for x in per_run_clinical]
        loss_refs = [x[3] for x in per_run_clinical]
        loss_cands = [x[4] for x in per_run_clinical]

        per_run_acc = [
            m.compute_accuracy_metrics(acc_ref_override=acc_ref_override)
            for m in ms
        ]
        acc_refs = [x[0] for x in per_run_acc]
        acc_cands = [x[1] for x in per_run_acc]
        delta_accs = [x[2] for x in per_run_acc]
        err_refs = [x[3] for x in per_run_acc]
        err_cands = [x[4] for x in per_run_acc]

        if use_standard_accuracy:
            active_refs, active_cands, active_deltas = acc_refs, acc_cands, delta_accs
            active_loss_refs, active_loss_cands = err_refs, err_cands
        else:
            active_refs, active_cands, active_deltas = b_refs, b_cands, delta_bs
            active_loss_refs, active_loss_cands = loss_refs, loss_cands

        rows.append(
            {
                "Dataset": dataset,
                "Train_Regime": regime,
                "Technique": technique,
                "Group": group_name,
                "Preprocessing": preprocessing,
                "Runs": len(ms),
                "accuracy": float(np.mean(acc_cands)),
                "accuracy_std": float(np.std(acc_cands, ddof=1)) if len(ms) > 1 else 0.0,
                "acc_ref": float(np.mean(acc_refs)),
                "delta_acc_rel": float(np.mean(delta_accs)),
                "b_ref_clinical": float(np.mean(b_refs)),
                "b_cand_clinical": float(np.mean(b_cands)),
                "delta_b_rel_clinical": float(np.mean(delta_bs)),
                "loss_ref_clinical": float(np.mean(loss_refs)),
                "loss_cand_clinical": float(np.mean(loss_cands)),
                "b_ref": float(np.mean(active_refs)),
                "b_candidate": float(np.mean(active_cands)),
                "delta_b_rel": float(np.mean(active_deltas)),
                "delta_b_std": float(np.std(active_deltas, ddof=1)) if len(ms) > 1 else 0.0,
                "loss_ref": float(np.mean(active_loss_refs)),
                "loss_cand": float(np.mean(active_loss_cands)),
                "loss_std": float(np.std(active_loss_cands, ddof=1)) if len(ms) > 1 else 0.0,
                "train_seconds": float(np.mean([m.train_seconds for m in ms])),
                "train_minutes": float(np.mean([m.train_minutes for m in ms])),
            }
        )

    detected_regimes = sorted({r["Train_Regime"] for r in rows}, key=_regime_sort_key)
    print(
        f"[2/4] {len(rows)} grupos agregados | Datasets: {active_datasets or 'todos'} | "
        f"Partições detectadas: {detected_regimes}",
        flush=True,
    )
    return pd.DataFrame(rows)


def mark_nondominated(df: pd.DataFrame, time_tol: float = TIME_TOLERANCE_MIN) -> pd.DataFrame:
    res = df.copy().reset_index(drop=True)
    times = res["train_minutes"].to_numpy(dtype=float)
    gains = res["delta_b_rel"].to_numpy(dtype=float)
    losses = res["loss_cand"].to_numpy(dtype=float)
    n = len(res)

    is_pareto = np.ones(n, dtype=bool)
    is_pareto_loss = np.ones(n, dtype=bool)

    for i in range(n):
        strict_dom = (times <= times[i]) & (gains >= gains[i]) & ((times < times[i]) | (gains > gains[i]))
        eps_dom = (times <= times[i] + time_tol) & (gains > gains[i] + 1e-6)
        dom = strict_dom | eps_dom
        dom[i] = False
        if np.any(dom):
            is_pareto[i] = False

        strict_dom_l = (times <= times[i]) & (losses <= losses[i]) & ((times < times[i]) | (losses < losses[i]))
        eps_dom_l = (times <= times[i] + time_tol) & (losses < losses[i] - 1e-6)
        dom_l = strict_dom_l | eps_dom_l
        dom_l[i] = False
        if np.any(dom_l):
            is_pareto_loss[i] = False

    res["is_pareto"] = is_pareto
    res["is_pareto_loss"] = is_pareto_loss
    return res


def _resolve_t_budget(cfg: Dict[str, Optional[float]], delta_b_max: float) -> Tuple[float, str]:
    if cfg.get("t_budget_min") is not None:
        return max(1e-3, float(cfg["t_budget_min"])), "t_budget_min (prioritário)"

    delta_b_per_min = max(1e-6, float(cfg.get("delta_b_per_min", 0.025)))
    return delta_b_max / delta_b_per_min, "delta_b_per_min (fallback)"


def evaluate_clinical_orthogonal_hybrid(
    df: pd.DataFrame,
    cfg: Dict[str, Optional[float]],
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    res = df.copy()

    delta_b_max = max(1e-4, float(cfg["delta_b_max"]))
    t_sat = max(1e-3, float(cfg["t_sat_min"]))
    slope_lambda = float(cfg["slope_lambda"])
    alpha = float(cfg.get("alpha_orth", 3.0))

    k = math.log(20.0) / t_sat
    t_budget, budget_source = _resolve_t_budget(cfg, delta_b_max)

    loss_ref_mean = float(res["loss_ref"].mean())
    delta_l_max = max(1e-4, loss_ref_mean * delta_b_max)
    slope_lambda_loss = loss_ref_mean * slope_lambda

    t_closests, db_closests, directions, d_perps, eta_orths, scores = [], [], [], [], [], []
    t_closests_loss, loss_closests, directions_loss, d_perps_loss, eta_orths_loss = [], [], [], [], []

    for row in res.itertuples():
        t_val = float(row.train_minutes)
        db_val = max(0.0, float(row.delta_b_rel))
        loss_val = max(0.0, float(row.loss_cand))
        row_loss_ref = float(row.loss_ref)
        row_dl_max = max(1e-4, row_loss_ref * delta_b_max)
        row_lambda_loss = row_loss_ref * slope_lambda

        db_expected = _clinical_hybrid_scalar(t_val, delta_b_max, k, slope_lambda)

        def norm_sq_dist_db(t_cand: float) -> float:
            dt = (t_val - t_cand) / t_budget
            ddb = (db_val - _clinical_hybrid_scalar(t_cand, delta_b_max, k, slope_lambda)) / delta_b_max
            return dt * dt + ddb * ddb

        upper_t = max(t_val * 1.5, t_sat * 2.0, t_budget * 1.5)
        opt = minimize_scalar(norm_sq_dist_db, bounds=(0.0, upper_t), method="bounded")
        raw_dist = math.sqrt(max(0.0, float(opt.fun)))
        t_closest = float(opt.x)
        db_closest = _clinical_hybrid_scalar(t_closest, delta_b_max, k, slope_lambda)

        sign_db = -1.0 if db_val > db_expected else 1.0
        d_perp = sign_db * raw_dist
        active_alpha = 1.0 if d_perp < 0 else alpha

        direction = _classify_projection_direction(
            t_val, t_closest, db_val, db_closest, t_budget, delta_b_max, d_perp, higher_is_better=True
        )
        eta_orth = math.exp(-active_alpha * d_perp)
        i_final = min(1.0, db_val * eta_orth)

        t_closests.append(round(t_closest, 3))
        db_closests.append(round(db_closest, 5))
        directions.append(direction)
        d_perps.append(round(d_perp, 5))
        eta_orths.append(round(eta_orth, 5))
        scores.append(round(i_final, 5))

        loss_expected = _loss_hybrid_scalar(t_val, row_loss_ref, row_dl_max, k, row_lambda_loss)

        def norm_sq_dist_loss(t_cand: float) -> float:
            dt = (t_val - t_cand) / t_budget
            dl = (loss_val - _loss_hybrid_scalar(t_cand, row_loss_ref, row_dl_max, k, row_lambda_loss)) / row_dl_max
            return dt * dt + dl * dl

        opt_l = minimize_scalar(norm_sq_dist_loss, bounds=(0.0, upper_t), method="bounded")
        raw_dist_l = math.sqrt(max(0.0, float(opt_l.fun)))
        t_closest_l = float(opt_l.x)
        loss_closest = _loss_hybrid_scalar(t_closest_l, row_loss_ref, row_dl_max, k, row_lambda_loss)

        sign_loss = -1.0 if loss_val < loss_expected else 1.0
        d_perp_l = sign_loss * raw_dist_l
        active_alpha_l = 1.0 if d_perp_l < 0 else alpha

        direction_l = _classify_projection_direction(
            t_val, t_closest_l, loss_val, loss_closest, t_budget, row_dl_max, d_perp_l, higher_is_better=False
        )
        eta_orth_l = math.exp(-active_alpha_l * d_perp_l)

        t_closests_loss.append(round(t_closest_l, 3))
        loss_closests.append(round(loss_closest, 5))
        directions_loss.append(direction_l)
        d_perps_loss.append(round(d_perp_l, 5))
        eta_orths_loss.append(round(eta_orth_l, 5))

    res["t_closest_min"] = t_closests
    res["delta_b_closest"] = db_closests
    res["proj_direction"] = directions
    res["d_orthogonal_norm"] = d_perps
    res["eta_orthogonal"] = eta_orths
    res["i_hybrid_orthogonal"] = scores

    res["t_closest_loss_min"] = t_closests_loss
    res["loss_closest"] = loss_closests
    res["proj_direction_loss"] = directions_loss
    res["d_orthogonal_loss_norm"] = d_perps_loss
    res["eta_orthogonal_loss"] = eta_orths_loss

    params = {
        "delta_b_max": delta_b_max,
        "k": k,
        "t_sat_min": t_sat,
        "t_budget_min": t_budget,
        "budget_source": budget_source,
        "slope_lambda": slope_lambda,
        "alpha": alpha,
        "loss_ref_mean": loss_ref_mean,
        "delta_l_max": delta_l_max,
        "slope_lambda_loss": slope_lambda_loss,
    }
    return res, params


def print_nondominated_projections(df_val: pd.DataFrame, params: Dict[str, float], stratum_title: str) -> pd.DataFrame:
    pareto_df = df_val[df_val["is_pareto"]].copy().reset_index(drop=True)
    pareto_df.insert(0, "Rank", [f"#{i + 1}" for i in range(len(pareto_df))])

    gain_sym = "ΔAcc_rel" if USE_STANDARD_ACCURACY else "ΔB_rel"
    max_sym = "ΔAcc_max" if USE_STANDARD_ACCURACY else "ΔB_max"

    print("\n" + "=" * 116, flush=True)
    print(
        f"PROJEÇÃO NUMÉRICA DOS NÃO DOMINADOS ({gain_sym}) — {stratum_title}\n"
        f"Parâmetros: {max_sym}={params['delta_b_max']:.2f} | T_sat={params['t_sat_min']:.1f}m | "
        f"T_budget={params['t_budget_min']:.1f}m [{params['budget_source']}] | "
        f"λ={params['slope_lambda']} | α_pen={params['alpha']} | α_bonus=1.0",
        flush=True,
    )
    print("=" * 116, flush=True)

    display_cols = [
        "Rank",
        "Technique",
        "Preprocessing",
        "train_minutes",
        "b_ref",
        "b_candidate",
        "delta_b_rel",
        "loss_cand",
        "t_closest_min",
        "delta_b_closest",
        "loss_closest",
        "proj_direction",
        "d_orthogonal_norm",
        "eta_orthogonal",
        "i_hybrid_orthogonal",
    ]
    print(pareto_df[display_cols].to_string(index=False), flush=True)
    print("-" * 116, flush=True)
    return pareto_df


def plot_clinical_hybrid_dashboard(
    df: pd.DataFrame,
    params: Dict[str, float],
    stratum_title: str,
    output_path: str,
) -> None:
    gain_sym = "ΔAcc_rel" if USE_STANDARD_ACCURACY else "ΔB_rel"
    max_sym = "ΔAcc_max" if USE_STANDARD_ACCURACY else "ΔB_max"
    gain_label = "Ganho de Acurácia Relativo" if USE_STANDARD_ACCURACY else "Ganho Clínico Relativo"

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.4))

    dom_df = df[~df["is_pareto"]]
    pareto_ranked = df[df["is_pareto"]].sort_values("i_hybrid_orthogonal", ascending=False).reset_index(drop=True)
    pareto_by_time = pareto_ranked.sort_values("train_minutes")

    vmax_color = max(0.15, float(df["i_hybrid_orthogonal"].max()))

    ax1 = axes[0]
    sc1 = ax1.scatter(
        dom_df["train_minutes"],
        dom_df["delta_b_rel"],
        c=dom_df["i_hybrid_orthogonal"],
        cmap="plasma",
        vmin=0.0,
        vmax=vmax_color,
        s=65,
        alpha=0.85,
        edgecolors="black",
        linewidths=0.4,
        zorder=3,
        label="Modelos Dominados",
    )

    ax1.plot(
        pareto_by_time["train_minutes"],
        pareto_by_time["delta_b_rel"],
        color="black",
        linestyle="-",
        linewidth=1.4,
        alpha=0.75,
        zorder=4,
        label=f"Fronteira Empírica ({gain_sym} × T)",
    )

    t_max = float(df["train_minutes"].max()) * 1.04
    t_grid = np.linspace(0.0, t_max, 300)
    y_hib = _clinical_hybrid_array(
        t_grid,
        params["delta_b_max"],
        params["k"],
        params["slope_lambda"],
    )

    ax1.plot(
        t_grid,
        y_hib,
        color="crimson",
        linestyle="--",
        linewidth=2.1,
        zorder=4,
        label=(
            f"Curva Híbrida ({max_sym}={params['delta_b_max']:.2f}, "
            f"T_sat={params['t_sat_min']:.0f}m, T_budget={params['t_budget_min']:.0f}m)"
        ),
    )

    y_min_data = float(df["delta_b_rel"].min())
    y_max_data = max(float(df["delta_b_rel"].max()), float(y_hib.max()))
    y_pad = max(0.02, (y_max_data - y_min_data) * 0.14)
    ax1.set_ylim(max(0.0, y_min_data - y_pad), min(1.02, y_max_data + y_pad))

    for row in df.itertuples():
        if abs(row.d_orthogonal_norm) > 1e-4:
            is_bonus = row.d_orthogonal_norm < 0
            line_alpha = 0.75 if row.is_pareto else 0.25
            line_color = "seagreen" if is_bonus else ("crimson" if row.is_pareto else "gray")
            ax1.plot(
                [row.train_minutes, row.t_closest_min],
                [row.delta_b_rel, row.delta_b_closest],
                color=line_color,
                linestyle=":",
                linewidth=1.2 if row.is_pareto else 0.8,
                alpha=line_alpha,
                zorder=2,
            )

    ax1.scatter(
        pareto_ranked["train_minutes"],
        pareto_ranked["delta_b_rel"],
        c=pareto_ranked["i_hybrid_orthogonal"],
        cmap="plasma",
        vmin=0.0,
        vmax=vmax_color,
        marker="D",
        s=130,
        edgecolors="crimson",
        linewidths=1.6,
        zorder=5,
    )

    legend_lines = ["Não Dominados (Ranking):"]
    for idx, row in pareto_ranked.iterrows():
        rank_num = idx + 1
        ax1.annotate(
            f"{rank_num}",
            xy=(row["train_minutes"], row["delta_b_rel"]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="darkred",
            bbox=dict(boxstyle="circle,pad=0.14", fc="white", ec="crimson", lw=0.9, alpha=0.95),
            zorder=7,
        )
        model_label = _model_and_stopping_label(row["Technique"])
        short_name = _compact_label(row["Preprocessing"], max_len=40)
        legend_lines.append(
            f" {rank_num}. [{model_label}] {short_name} ({row['i_hybrid_orthogonal']:.3f})"
        )

    ax1.text(
        0.98,
        0.03,
        "\n".join(legend_lines),
        transform=ax1.transAxes,
        fontsize=7.2,
        va="bottom",
        ha="right",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="lightgray", alpha=0.93),
        zorder=8,
    )

    plt.colorbar(sc1, ax=ax1, label="I_hybrid_orthogonal")
    ax1.set_title(f"1. {gain_label} ({gain_sym}) × Tempo e Projeção Ortogonal", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Tempo médio de treinamento (min)")
    ax1.set_ylabel(f"{gain_label} médio ({gain_sym})")
    ax1.legend(loc="upper left", fontsize=7.6)
    ax1.grid(alpha=0.25, linestyle="--")

    ax2 = axes[1]
    ax2.scatter(
        dom_df["train_minutes"],
        dom_df["i_hybrid_orthogonal"],
        color="royalblue",
        alpha=0.75,
        s=65,
        zorder=3,
        label="Modelos Dominados",
    )
    ax2.scatter(
        pareto_ranked["train_minutes"],
        pareto_ranked["i_hybrid_orthogonal"],
        color="crimson",
        marker="D",
        s=115,
        edgecolors="black",
        linewidths=1.0,
        zorder=5,
        label="Pontos Não Dominados",
    )
    for idx, row in pareto_ranked.iterrows():
        ax2.annotate(
            f"{idx + 1}",
            xy=(row["train_minutes"], row["i_hybrid_orthogonal"]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="darkred",
        )

    ax2.axvline(
        params["t_sat_min"],
        color="teal",
        linestyle=":",
        linewidth=1.3,
        alpha=0.85,
        label=f"Joelho T_sat = {params['t_sat_min']:.0f} min",
    )
    ax2.axvline(
        params["t_budget_min"],
        color="darkorange",
        linestyle="--",
        linewidth=1.2,
        alpha=0.80,
        label=f"Orçamento T_budget = {params['t_budget_min']:.0f} min",
    )
    ax2.set_title(
        f"2. Índice Ortogonal vs. Tempo (α_pen = {params['alpha']:.1f}, α_bonus = 1.0)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Tempo médio de treinamento (min)")
    ax2.set_ylabel("I_hybrid_orthogonal [0, 1]")
    ax2.set_ylim(-0.04, 1.05)
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.25, linestyle="--")

    fig.suptitle(
        f"Avaliação Unificada ({gain_sym} × Tempo) — {stratum_title}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"      Gráfico ({gain_sym}) salvo em: {output_path}", flush=True)


def plot_clinical_loss_dashboard(
    df: pd.DataFrame,
    params: Dict[str, float],
    stratum_title: str,
    output_path: str,
) -> None:
    loss_sym = "Erro (1 - Acc)" if USE_STANDARD_ACCURACY else "Loss"
    loss_title = "Taxa de Erro (1 - Acc)" if USE_STANDARD_ACCURACY else "Perda Clínica (Loss)"
    loss_ylabel = "Taxa de Erro média (1 - Acc)" if USE_STANDARD_ACCURACY else "Perda Clínica Ponderada média (Loss)"

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.4))

    dom_df = df[~df["is_pareto_loss"]]
    pareto_ranked = df[df["is_pareto_loss"]].sort_values("i_hybrid_orthogonal", ascending=False).reset_index(drop=True)
    pareto_by_time = pareto_ranked.sort_values("train_minutes")

    vmax_color = max(0.15, float(df["i_hybrid_orthogonal"].max()))

    ax1 = axes[0]
    sc1 = ax1.scatter(
        dom_df["train_minutes"],
        dom_df["loss_cand"],
        c=dom_df["i_hybrid_orthogonal"],
        cmap="plasma",
        vmin=0.0,
        vmax=vmax_color,
        s=65,
        alpha=0.85,
        edgecolors="black",
        linewidths=0.4,
        zorder=3,
        label="Modelos Dominados",
    )

    ax1.plot(
        pareto_by_time["train_minutes"],
        pareto_by_time["loss_cand"],
        color="black",
        linestyle="-",
        linewidth=1.4,
        alpha=0.75,
        zorder=4,
        label=f"Fronteira Empírica ({loss_sym} × T)",
    )

    t_max = float(df["train_minutes"].max()) * 1.04
    t_grid = np.linspace(0.0, t_max, 300)
    y_loss_hib = _loss_hybrid_array(
        t_grid,
        params["loss_ref_mean"],
        params["delta_l_max"],
        params["k"],
        params["slope_lambda_loss"],
    )

    ax1.plot(
        t_grid,
        y_loss_hib,
        color="crimson",
        linestyle="--",
        linewidth=2.1,
        zorder=4,
        label=(
            f"Curva Híbrida Decrescente (L_ref={params['loss_ref_mean']:.2f}, "
            f"ΔL_max={params['delta_l_max']:.2f}, T_sat={params['t_sat_min']:.0f}m)"
        ),
    )

    y_min_data = min(float(df["loss_cand"].min()), float(y_loss_hib.min()))
    y_max_data = max(float(df["loss_cand"].max()), float(y_loss_hib.max()))
    y_pad = max(0.01, (y_max_data - y_min_data) * 0.14)
    ax1.set_ylim(max(0.0, y_min_data - y_pad), min(1.02, y_max_data + y_pad))

    for row in df.itertuples():
        if abs(row.d_orthogonal_loss_norm) > 1e-4:
            is_bonus = row.d_orthogonal_loss_norm < 0
            line_alpha = 0.75 if row.is_pareto_loss else 0.25
            line_color = "seagreen" if is_bonus else ("crimson" if row.is_pareto_loss else "gray")
            ax1.plot(
                [row.train_minutes, row.t_closest_loss_min],
                [row.loss_cand, row.loss_closest],
                color=line_color,
                linestyle=":",
                linewidth=1.2 if row.is_pareto_loss else 0.8,
                alpha=line_alpha,
                zorder=2,
            )

    ax1.scatter(
        pareto_ranked["train_minutes"],
        pareto_ranked["loss_cand"],
        c=pareto_ranked["i_hybrid_orthogonal"],
        cmap="plasma",
        vmin=0.0,
        vmax=vmax_color,
        marker="D",
        s=130,
        edgecolors="crimson",
        linewidths=1.6,
        zorder=5,
    )

    legend_lines = [f"Não Dominados (Menor {loss_sym} × T):"]
    for idx, row in pareto_ranked.iterrows():
        rank_num = idx + 1
        ax1.annotate(
            f"{rank_num}",
            xy=(row["train_minutes"], row["loss_cand"]),
            xytext=(0, -13),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="darkred",
            bbox=dict(boxstyle="circle,pad=0.14", fc="white", ec="crimson", lw=0.9, alpha=0.95),
            zorder=7,
        )
        model_label = _model_and_stopping_label(row["Technique"])
        short_name = _compact_label(row["Preprocessing"], max_len=40)
        legend_lines.append(
            f" {rank_num}. [{model_label}] {short_name} "
            f"(L={row['loss_cand']:.3f} | I={row['i_hybrid_orthogonal']:.3f})"
        )

    ax1.text(
        0.98,
        0.97,
        "\n".join(legend_lines),
        transform=ax1.transAxes,
        fontsize=7.0,
        va="top",
        ha="right",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="lightgray", alpha=0.93),
        zorder=8,
    )

    plt.colorbar(sc1, ax=ax1, label="I_hybrid_orthogonal")
    ax1.set_title(f"1. {loss_title} × Tempo e Curva Híbrida Decrescente", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Tempo médio de treinamento (min)")
    ax1.set_ylabel(loss_ylabel)
    ax1.legend(loc="lower left", fontsize=7.6)
    ax1.grid(alpha=0.25, linestyle="--")

    ax2 = axes[1]
    ax2.scatter(
        dom_df["train_minutes"],
        dom_df["i_hybrid_orthogonal"],
        color="royalblue",
        alpha=0.75,
        s=65,
        zorder=3,
        label="Modelos Dominados",
    )
    ax2.scatter(
        pareto_ranked["train_minutes"],
        pareto_ranked["i_hybrid_orthogonal"],
        color="crimson",
        marker="D",
        s=115,
        edgecolors="black",
        linewidths=1.0,
        zorder=5,
        label=f"Pontos Não Dominados ({loss_sym} × T)",
    )
    for idx, row in pareto_ranked.iterrows():
        ax2.annotate(
            f"{idx + 1}",
            xy=(row["train_minutes"], row["i_hybrid_orthogonal"]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="darkred",
        )

    ax2.axvline(
        params["t_sat_min"],
        color="teal",
        linestyle=":",
        linewidth=1.3,
        alpha=0.85,
        label=f"Joelho T_sat = {params['t_sat_min']:.0f} min",
    )
    ax2.axvline(
        params["t_budget_min"],
        color="darkorange",
        linestyle="--",
        linewidth=1.2,
        alpha=0.80,
        label=f"Orçamento T_budget = {params['t_budget_min']:.0f} min",
    )
    ax2.set_title(
        f"2. Índice Ortogonal vs. Tempo (α_pen = {params['alpha']:.1f}, α_bonus = 1.0)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Tempo médio de treinamento (min)")
    ax2.set_ylabel("I_hybrid_orthogonal [0, 1]")
    ax2.set_ylim(-0.04, 1.05)
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.25, linestyle="--")

    fig.suptitle(
        f"Avaliação Irmã no Espaço de {loss_title} ({loss_sym} × Tempo) — {stratum_title}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"      Gráfico irmão ({loss_sym}) salvo em: {output_path}", flush=True)


def _enrich_metadata_columns(df: pd.DataFrame) -> pd.DataFrame:
    res = df.copy()
    models, stoppings = [], []
    for tech in res["Technique"]:
        m = re.match(
            r"^(?:incor|mms)_(?P<model>dual|concat|early_channel)_(?P<stopping>full|earlyStop)(?:_|$)",
            str(tech),
        )
        if m:
            models.append(m.group("model"))
            stoppings.append("early_stop" if m.group("stopping") == "earlyStop" else "full")
        else:
            models.append("outro")
            stoppings.append("outro")
    res["Model"] = models
    res["Stopping"] = stoppings
    return res


def export_interactive_html_dashboard(
    df_all: pd.DataFrame,
    output_html_path: str,
    open_browser: bool = True,
) -> None:
    df_enriched = _enrich_metadata_columns(df_all)

    cols_to_export = [
        "Dataset",
        "Train_Regime",
        "Model",
        "Stopping",
        "Technique",
        "Group",
        "Preprocessing",
        "Runs",
        "accuracy",
        "acc_ref",
        "b_ref_clinical",
        "b_cand_clinical",
        "loss_cand_clinical",
        "b_ref",
        "b_candidate",
        "delta_b_rel",
        "loss_ref",
        "loss_cand",
        "train_minutes",
    ]
    records_json = df_enriched[cols_to_export].to_json(orient="records")

    configs_json = json.dumps(
        {f"{k[0]}|{k[1]}": v for k, v in HYBRID_CLINICAL_CONFIG.items()}
    )
    time_tol_js = float(TIME_TOLERANCE_MIN)
    default_metric_mode_js = "accuracy" if USE_STANDARD_ACCURACY else "clinical"

    html_template = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Índice Clínico Ortogonal — Explorador Interativo</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-alt: #273549;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-alt: #a78bfa;
      --danger: #f43f5e;
      --success: #10b981;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: grid;
      grid-template-columns: 340px 1fr;
      min-height: 100vh;
    }}
    aside {{
      background: var(--panel);
      border-right: 1px solid var(--border);
      padding: 16px;
      overflow-y: auto;
      max-height: 100vh;
      position: sticky;
      top: 0;
    }}
    main {{
      padding: 18px 22px;
      overflow-x: hidden;
    }}
    h1 {{ font-size: 1.05rem; margin: 0 0 12px 0; color: var(--accent); }}
    h2 {{ font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin: 16px 0 8px 0; border-bottom: 1px solid var(--border); padding-bottom: 4px; }}
    .filter-block {{ margin-bottom: 12px; }}
    .filter-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 5px; font-size: 0.82rem; font-weight: 600; }}
    .mini-btn {{
      background: var(--panel-alt);
      color: var(--accent);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 2px 6px;
      font-size: 0.72rem;
      cursor: pointer;
    }}
    .mini-btn:hover {{ background: #334155; }}
    .checkbox-list {{
      max-height: 135px;
      overflow-y: auto;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px;
    }}
    .checkbox-item {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 0.78rem;
      padding: 2px 3px;
      border-radius: 4px;
    }}
    .checkbox-item:hover {{ background: var(--panel-alt); }}
    .checkbox-item label {{
      display: flex;
      align-items: center;
      gap: 6px;
      cursor: pointer;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      flex: 1;
    }}
    .only-btn {{
      opacity: 0.65;
      font-size: 0.68rem;
      background: transparent;
      color: var(--accent);
      border: 1px solid transparent;
      cursor: pointer;
      padding: 1px 4px;
      border-radius: 3px;
    }}
    .checkbox-item:hover .only-btn {{ opacity: 1; border-color: var(--border); }}
    .param-row {{ margin-bottom: 9px; font-size: 0.78rem; }}
    .param-top {{ display: flex; justify-content: space-between; margin-bottom: 2px; }}
    .param-top span.val {{ color: var(--accent); font-family: monospace; font-weight: bold; }}
    input[type="range"] {{ width: 100%; accent-color: var(--accent); cursor: pointer; }}
    .toolbar {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      justify-content: space-between;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 14px;
      margin-bottom: 14px;
    }}
    .switch-group {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }}
    .mode-switch {{
      display: inline-flex;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 2px;
      gap: 2px;
    }}
    .mode-switch button {{
      background: transparent;
      color: var(--muted);
      border: none;
      padding: 6px 11px;
      border-radius: 5px;
      cursor: pointer;
      font-size: 0.80rem;
      font-weight: 600;
      transition: all 0.15s ease;
    }}
    .mode-switch button:hover {{
      color: var(--text);
    }}
    .mode-switch button.active {{
      background: var(--accent);
      color: #0f172a;
    }}
    .mode-switch.metric-toggle button.active {{
      background: var(--accent-alt);
      color: #0f172a;
    }}
    .plots-grid {{
      display: grid;
      grid-template-columns: 1.25fr 1fr;
      gap: 14px;
      margin-bottom: 16px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.78rem;
      background: var(--panel);
      border-radius: 8px;
      overflow: hidden;
    }}
    th, td {{ padding: 7px 9px; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ background: var(--panel-alt); color: var(--accent); font-weight: 600; }}
    tr:hover td {{ background: rgba(56, 189, 248, 0.08); }}
    .badge-pareto {{ background: rgba(244, 63, 94, 0.2); color: #fda4af; padding: 2px 6px; border-radius: 4px; font-weight: 600; }}
    @media (max-width: 1150px) {{
      body {{ grid-template-columns: 1fr; }}
      aside {{ position: static; max-height: none; }}
      .plots-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <aside>
    <h1>Filtros &amp; Parâmetros</h1>

    <div style="display:flex; gap:6px; margin-bottom:10px;">
      <button type="button" class="mini-btn" style="flex:1; padding:5px;" onclick="resetAllFilters()">Resetar Filtros</button>
      <button type="button" class="mini-btn" style="flex:1; padding:5px;" onclick="loadPresetForSelection()">Preset do Estrato</button>
    </div>

    <h2>Filtros de Experimentos</h2>
    <div id="filters-container"></div>

    <h2>Parâmetros da Curva Híbrida</h2>
    <div class="param-row">
      <div class="param-top"><span id="lbl-dbmax">ΔB_max (Teto assintótico)</span><span class="val" id="val-dbmax">0.81</span></div>
      <input type="range" id="param-dbmax" min="0.20" max="1.00" step="0.01" value="0.81" />
    </div>
    <div class="param-row">
      <div class="param-top"><span>T_sat (Joelho em min)</span><span class="val" id="val-tsat">4.0</span></div>
      <input type="range" id="param-tsat" min="0.5" max="20.0" step="0.5" value="4.0" />
    </div>
    <div class="param-row">
      <div class="param-top"><span>T_budget (Orçamento em min)</span><span class="val" id="val-tbudget">32.4</span></div>
      <input type="range" id="param-tbudget" min="2.0" max="120.0" step="0.5" value="32.4" />
    </div>
    <div class="param-row">
      <div class="param-top"><span>λ (Inclinação linear)</span><span class="val" id="val-lambda">0.0005</span></div>
      <input type="range" id="param-lambda" min="0.0000" max="0.0050" step="0.0001" value="0.0005" />
    </div>
    <div class="param-row">
      <div class="param-top"><span>α_pen (Penalidade déficit)</span><span class="val" id="val-alpha">4.0</span></div>
      <input type="range" id="param-alpha" min="0.5" max="10.0" step="0.5" value="4.0" />
    </div>
    <div class="param-row">
      <div class="param-top">
        <label style="display:flex; align-items:center; gap:5px; cursor:pointer;">
          <input type="checkbox" id="use-bref-override" checked />
          <span id="lbl-bref">Sobrescrever b_ref</span>
        </label>
        <span class="val" id="val-bref">0.55</span>
      </div>
      <input type="range" id="param-bref" min="0.10" max="0.90" step="0.01" value="0.55" />
    </div>
  </aside>

  <main>
    <div class="toolbar">
      <div class="switch-group">
        <div class="mode-switch metric-toggle" title="Alterna entre Benefício Clínico ponderado e Acurácia padrão">
          <button type="button" id="btn-metric-clinical" class="active" onclick="setMetricMode('clinical')">Benefício Clínico (B_cand)</button>
          <button type="button" id="btn-metric-accuracy" onclick="setMetricMode('accuracy')">Acurácia Normal (Acc)</button>
        </div>
        <div class="mode-switch">
          <button type="button" id="btn-mode-db" class="active" onclick="setSpaceMode('db')">Espaço Ganho (ΔB_rel × Tempo)</button>
          <button type="button" id="btn-mode-loss" onclick="setSpaceMode('loss')">Espaço Perda (Loss × Tempo)</button>
        </div>
      </div>
      <div style="font-size:0.82rem; color:var(--muted);">
        Exibindo <strong id="count-visible" style="color:var(--text);">0</strong> de <strong id="count-total">0</strong> grupos
        | <label style="cursor:pointer;"><input type="checkbox" id="show-projections" checked /> Linhas de projeção</label>
      </div>
    </div>

    <div class="plots-grid">
      <div class="card"><div id="plot-main" style="height:490px;"></div></div>
      <div class="card"><div id="plot-score" style="height:490px;"></div></div>
    </div>

    <div class="card">
      <div style="font-size:0.85rem; font-weight:600; margin-bottom:8px; color:var(--accent);">
        Ranking Dinâmico (Pontos Não Dominados no Filtro Atual em Destaque)
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Pareto</th>
              <th>Partição</th>
              <th>Modelo</th>
              <th>Método</th>
              <th>Pré-processamento (Group)</th>
              <th>Tempo (m)</th>
              <th id="th-cand">B_cand (B_ref)</th>
              <th id="th-delta">ΔB_rel</th>
              <th id="th-loss">Loss</th>
              <th>d_⊥</th>
              <th>η_orth</th>
              <th>I_hybrid</th>
            </tr>
          </thead>
          <tbody id="ranking-body"></tbody>
        </table>
      </div>
    </div>
  </main>

<script>
const RAW_DATA = {records_json};
const PRESETS = {configs_json};
const TIME_TOL = {time_tol_js};
const DEFAULT_METRIC_MODE = '{default_metric_mode_js}';
const STORAGE_KEY = 'clinical_hybrid_dashboard_state_v3';

let metricMode = DEFAULT_METRIC_MODE;
let spaceMode = 'db';
let renderPending = false;

const FILTER_DEFS = [
  {{ key: 'Dataset', label: 'Dataset' }},
  {{ key: 'Train_Regime', label: '% TrainData (Partição)' }},
  {{ key: 'Model', label: 'Modelo (Arquitetura)' }},
  {{ key: 'Stopping', label: 'Método (Stopping)' }},
  {{ key: 'Preprocessing', label: 'Pré-processamento' }},
  {{ key: 'Group', label: 'Grupo / Experimento' }}
];

const filterState = {{}};

function syncToolbarButtons() {{
  const isAcc = metricMode === 'accuracy';
  document.getElementById('btn-metric-clinical').classList.toggle('active', !isAcc);
  document.getElementById('btn-metric-accuracy').classList.toggle('active', isAcc);

  document.getElementById('btn-mode-db').classList.toggle('active', spaceMode === 'db');
  document.getElementById('btn-mode-loss').classList.toggle('active', spaceMode === 'loss');

  document.getElementById('btn-mode-db').textContent = isAcc
    ? 'Espaço Ganho (ΔAcc_rel × Tempo)'
    : 'Espaço Ganho (ΔB_rel × Tempo)';
  document.getElementById('btn-mode-loss').textContent = isAcc
    ? 'Espaço Erro ((1 - Acc) × Tempo)'
    : 'Espaço Perda (Loss × Tempo)';

  document.getElementById('lbl-dbmax').textContent = isAcc
    ? 'ΔAcc_max (Teto assintótico)'
    : 'ΔB_max (Teto assintótico)';
  document.getElementById('lbl-bref').textContent = isAcc
    ? 'Sobrescrever Acc_ref'
    : 'Sobrescrever b_ref';

  document.getElementById('th-cand').textContent = isAcc ? 'Acc (Acc_ref)' : 'B_cand (B_ref)';
  document.getElementById('th-delta').textContent = isAcc ? 'ΔAcc_rel' : 'ΔB_rel';
  document.getElementById('th-loss').textContent = isAcc ? 'Erro (1-Acc)' : 'Loss';
}}

function saveState() {{
  try {{
    const serializedFilters = {{}};
    FILTER_DEFS.forEach(f => {{
      serializedFilters[f.key] = [...filterState[f.key]];
    }});
    const payload = {{
      metricMode,
      spaceMode,
      filters: serializedFilters,
      params: {{
        dbMax: document.getElementById('param-dbmax').value,
        tSat: document.getElementById('param-tsat').value,
        tBudget: document.getElementById('param-tbudget').value,
        lambda: document.getElementById('param-lambda').value,
        alpha: document.getElementById('param-alpha').value,
        useBref: document.getElementById('use-bref-override').checked,
        brefVal: document.getElementById('param-bref').value,
        showProj: document.getElementById('show-projections').checked
      }}
    }};
    localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  }} catch (e) {{}}
}}

function restoreState() {{
  try {{
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return false;
    const saved = JSON.parse(raw);

    if (saved.filters) {{
      FILTER_DEFS.forEach(f => {{
        const validSet = new Set(RAW_DATA.map(d => d[f.key]));
        const restored = (saved.filters[f.key] || []).filter(v => validSet.has(v));
        filterState[f.key] = new Set(restored);
        syncCheckboxes(f.key);
      }});
    }}
    if (saved.params) {{
      document.getElementById('param-dbmax').value = saved.params.dbMax;
      document.getElementById('param-tsat').value = saved.params.tSat;
      document.getElementById('param-tbudget').value = saved.params.tBudget;
      document.getElementById('param-lambda').value = saved.params.lambda;
      document.getElementById('param-alpha').value = saved.params.alpha;
      document.getElementById('use-bref-override').checked = saved.params.useBref;
      document.getElementById('param-bref').value = saved.params.brefVal;
      document.getElementById('show-projections').checked = saved.params.showProj;
    }}
    if (saved.metricMode) {{
      metricMode = saved.metricMode;
    }}
    if (saved.spaceMode) {{
      spaceMode = saved.spaceMode;
    }}
    syncToolbarButtons();
    return true;
  }} catch (e) {{
    return false;
  }}
}}

function initFilters() {{
  const container = document.getElementById('filters-container');
  container.innerHTML = '';

  FILTER_DEFS.forEach(f => {{
    const uniqueVals = [...new Set(RAW_DATA.map(d => d[f.key]))].sort((a, b) => {{
      if (f.key === 'Train_Regime') {{
        const na = parseInt(a) || 0, nb = parseInt(b) || 0;
        return nb - na;
      }}
      return String(a).localeCompare(String(b));
    }});

    filterState[f.key] = new Set(uniqueVals);

    const block = document.createElement('div');
    block.className = 'filter-block';
    block.innerHTML = `
      <div class="filter-header">
        <span>${{f.label}}</span>
        <div>
          <button type="button" class="mini-btn" onclick="selectAll('${{f.key}}')">Todos</button>
          <button type="button" class="mini-btn" onclick="clearAll('${{f.key}}')">Nenhum</button>
        </div>
      </div>
      <div class="checkbox-list" id="list-${{f.key}}"></div>
    `;
    container.appendChild(block);

    const listEl = block.querySelector(`#list-${{f.key}}`);
    uniqueVals.forEach(val => {{
      const item = document.createElement('div');
      item.className = 'checkbox-item';

      const label = document.createElement('label');
      label.title = val;

      const chk = document.createElement('input');
      chk.type = 'checkbox';
      chk.checked = true;
      chk.dataset.val = val;
      chk.addEventListener('change', () => toggleFilter(f.key, val, chk.checked));

      const span = document.createElement('span');
      span.textContent = val;

      label.appendChild(chk);
      label.appendChild(span);

      const onlyBtn = document.createElement('button');
      onlyBtn.type = 'button';
      onlyBtn.className = 'only-btn';
      onlyBtn.title = 'Exibir apenas este';
      onlyBtn.textContent = 'Apenas';
      onlyBtn.addEventListener('click', (e) => {{
        e.preventDefault();
        e.stopPropagation();
        selectOnly(f.key, val);
      }});

      item.appendChild(label);
      item.appendChild(onlyBtn);
      listEl.appendChild(item);
    }});
  }});
  document.getElementById('count-total').textContent = RAW_DATA.length;
}}

function syncCheckboxes(key) {{
  const listEl = document.getElementById(`list-${{key}}`);
  listEl.querySelectorAll('input[type="checkbox"]').forEach(chk => {{
    chk.checked = filterState[key].has(chk.dataset.val);
  }});
}}

function toggleFilter(key, val, isChecked) {{
  if (isChecked) filterState[key].add(val);
  else filterState[key].delete(val);
  scheduleUpdate();
}}

function selectOnly(key, val) {{
  filterState[key] = new Set([val]);
  syncCheckboxes(key);
  if (key === 'Train_Regime' || key === 'Dataset') loadPresetForSelection();
  else scheduleUpdate();
}}

function selectAll(key) {{
  const allVals = RAW_DATA.map(d => d[key]);
  filterState[key] = new Set(allVals);
  syncCheckboxes(key);
  scheduleUpdate();
}}

function clearAll(key) {{
  filterState[key] = new Set();
  syncCheckboxes(key);
  scheduleUpdate();
}}

function resetAllFilters() {{
  localStorage.removeItem(STORAGE_KEY);
  FILTER_DEFS.forEach(f => {{
    filterState[f.key] = new Set(RAW_DATA.map(d => d[f.key]));
    syncCheckboxes(f.key);
  }});
  loadPresetForSelection();
}}

function loadPresetForSelection() {{
  const datasets = [...filterState['Dataset']];
  const regimes = [...filterState['Train_Regime']];
  const ds = datasets.length === 1 ? datasets[0] : 'incor';
  const rg = regimes.length === 1 ? regimes[0] : 'default';

  const cfg = PRESETS[`${{ds}}|${{rg}}`] || PRESETS[`${{ds}}|default`] || PRESETS['default|default'];
  if (!cfg) return;

  const dbMax = cfg.delta_b_max ?? 0.75;
  const tSat = cfg.t_sat_min ?? 4.0;
  const lambda = cfg.slope_lambda ?? 0.0005;
  const tBudget = cfg.t_budget_min != null ? cfg.t_budget_min : (dbMax / (cfg.delta_b_per_min ?? 0.025));
  const alpha = cfg.alpha_orth ?? 3.0;

  document.getElementById('param-dbmax').value = dbMax;
  document.getElementById('param-tsat').value = tSat;
  document.getElementById('param-tbudget').value = tBudget.toFixed(1);
  document.getElementById('param-lambda').value = lambda;
  document.getElementById('param-alpha').value = alpha;

  const refPreset = metricMode === 'accuracy' ? cfg.acc_ref : cfg.b_ref;
  if (refPreset != null) {{
    document.getElementById('use-bref-override').checked = true;
    document.getElementById('param-bref').value = refPreset;
  }} else {{
    document.getElementById('use-bref-override').checked = false;
  }}
  syncToolbarButtons();
  scheduleUpdate();
}}

function setMetricMode(mode) {{
  if (metricMode === mode) return;
  metricMode = mode;
  syncToolbarButtons();
  scheduleUpdate();
}}

function setSpaceMode(mode) {{
  if (spaceMode === mode) return;
  spaceMode = mode;
  syncToolbarButtons();
  scheduleUpdate();
}}

function scheduleUpdate() {{
  saveState();
  if (renderPending) return;
  renderPending = true;
  requestAnimationFrame(() => {{
    renderPending = false;
    updateAll();
  }});
}}

function minimizeScalarBounded(fn, a, b, tol = 1e-5) {{
  const gr = (Math.sqrt(5) + 1) / 2;
  let c = b - (b - a) / gr;
  let d = a + (b - a) / gr;
  while (Math.abs(b - a) > tol) {{
    if (fn(c) < fn(d)) b = d;
    else a = c;
    c = b - (b - a) / gr;
    d = a + (b - a) / gr;
  }}
  const x = (a + b) / 2;
  return {{ x, fun: fn(x) }};
}}

function clinicalHybrid(t, dbMax, k, lambda) {{
  return dbMax * (1.0 - Math.exp(-k * t)) + lambda * t;
}}

function lossHybrid(t, lossRef, dlMax, k, lambdaLoss) {{
  return Math.max(0.0, lossRef - dlMax * (1.0 - Math.exp(-k * t)) - lambdaLoss * t);
}}

function evaluateFilteredData() {{
  const isAcc = metricMode === 'accuracy';
  const dbMax = parseFloat(document.getElementById('param-dbmax').value);
  const tSat = parseFloat(document.getElementById('param-tsat').value);
  const tBudget = parseFloat(document.getElementById('param-tbudget').value);
  const lambda = parseFloat(document.getElementById('param-lambda').value);
  const alpha = parseFloat(document.getElementById('param-alpha').value);
  const useBref = document.getElementById('use-bref-override').checked;
  const brefVal = parseFloat(document.getElementById('param-bref').value);

  document.getElementById('val-dbmax').textContent = dbMax.toFixed(2);
  document.getElementById('val-tsat').textContent = tSat.toFixed(1);
  document.getElementById('val-tbudget').textContent = tBudget.toFixed(1);
  document.getElementById('val-lambda').textContent = lambda.toFixed(4);
  document.getElementById('val-alpha').textContent = alpha.toFixed(1);

  const k = Math.log(20.0) / tSat;

  const filtered = RAW_DATA.filter(row =>
    FILTER_DEFS.every(f => filterState[f.key].has(row[f.key]))
  );

  const evaluated = filtered.map(row => {{
    const defaultRef = isAcc ? row.acc_ref : row.b_ref_clinical;
    const activeCand = isAcc ? row.accuracy : row.b_cand_clinical;
    const activeBref = useBref ? brefVal : defaultRef;
    const activeLossRef = Math.max(0.0, 1.0 - activeBref);
    const remMargin = 1.0 - activeBref;
    const activeDb = remMargin <= 1e-9 ? 0.0 : Math.max(0.0, (activeCand - activeBref) / remMargin);
    const activeLoss = isAcc ? Math.max(0.0, 1.0 - row.accuracy) : row.loss_cand_clinical;
    const tVal = row.train_minutes;

    const upperT = Math.max(tVal * 1.5, tSat * 2.0, tBudget * 1.5);

    const dbExp = clinicalHybrid(tVal, dbMax, k, lambda);
    const optDb = minimizeScalarBounded(tc => {{
      const dt = (tVal - tc) / tBudget;
      const ddb = (activeDb - clinicalHybrid(tc, dbMax, k, lambda)) / dbMax;
      return dt * dt + ddb * ddb;
    }}, 0.0, upperT);

    const signDb = activeDb > dbExp ? -1.0 : 1.0;
    const dPerpDb = signDb * Math.sqrt(Math.max(0.0, optDb.fun));
    const etaDb = Math.exp(-(dPerpDb < 0 ? 1.0 : alpha) * dPerpDb);
    const iHybrid = Math.min(1.0, activeDb * etaDb);

    const dlMax = Math.max(1e-4, activeLossRef * dbMax);
    const lambdaLoss = activeLossRef * lambda;
    const lossExp = lossHybrid(tVal, activeLossRef, dlMax, k, lambdaLoss);
    const optLoss = minimizeScalarBounded(tc => {{
      const dt = (tVal - tc) / tBudget;
      const dl = (activeLoss - lossHybrid(tc, activeLossRef, dlMax, k, lambdaLoss)) / dlMax;
      return dt * dt + dl * dl;
    }}, 0.0, upperT);

    const signLoss = activeLoss < lossExp ? -1.0 : 1.0;
    const dPerpLoss = signLoss * Math.sqrt(Math.max(0.0, optLoss.fun));
    const etaLoss = Math.exp(-(dPerpLoss < 0 ? 1.0 : alpha) * dPerpLoss);

    return {{
      ...row,
      activeCand,
      activeBref,
      activeLossRef,
      activeDb,
      activeLoss,
      tClosestDb: optDb.x,
      dbClosest: clinicalHybrid(optDb.x, dbMax, k, lambda),
      dPerpDb,
      etaDb,
      iHybrid,
      tClosestLoss: optLoss.x,
      lossClosest: lossHybrid(optLoss.x, activeLossRef, dlMax, k, lambdaLoss),
      dPerpLoss,
      etaLoss,
      isParetoDb: true,
      isParetoLoss: true
    }};
  }});

  if (useBref) {{
    document.getElementById('val-bref').textContent = brefVal.toFixed(2);
  }} else {{
    const avgRef = evaluated.length
      ? evaluated.reduce((s, d) => s + d.activeBref, 0) / evaluated.length
      : brefVal;
    document.getElementById('val-bref').textContent = `${{avgRef.toFixed(2)}} (auto)`;
  }}

  for (let i = 0; i < evaluated.length; i++) {{
    for (let j = 0; j < evaluated.length; j++) {{
      if (i === j) continue;
      const ti = evaluated[i].train_minutes, tj = evaluated[j].train_minutes;
      const gi = evaluated[i].activeDb, gj = evaluated[j].activeDb;
      const li = evaluated[i].activeLoss, lj = evaluated[j].activeLoss;

      if (((tj <= ti) && (gj >= gi) && ((tj < ti) || (gj > gi))) ||
          ((tj <= ti + TIME_TOL) && (gj > gi + 1e-6))) {{
        evaluated[i].isParetoDb = false;
      }}
      if (((tj <= ti) && (lj <= li) && ((tj < ti) || (lj < li))) ||
          ((tj <= ti + TIME_TOL) && (lj < li - 1e-6))) {{
        evaluated[i].isParetoLoss = false;
      }}
    }}
  }}

  evaluated.sort((a, b) => b.iHybrid - a.iHybrid);
  return {{ evaluated, params: {{ dbMax, tSat, tBudget, lambda, alpha, k }} }};
}}

function renderRankingTable(evaluated, paretoKey) {{
  const tbody = document.getElementById('ranking-body');
  tbody.innerHTML = '';

  evaluated.forEach((d, idx) => {{
    const isPareto = d[paretoKey];
    const dPerp = spaceMode === 'db' ? d.dPerpDb : d.dPerpLoss;
    const eta = spaceMode === 'db' ? d.etaDb : d.etaLoss;

    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>#${{idx + 1}}</strong></td>
      <td>${{isPareto ? '<span class="badge-pareto">Pareto</span>' : '<span style="color:var(--muted)">—</span>'}}</td>
      <td>${{d.Train_Regime}}</td>
      <td>${{d.Model}}</td>
      <td>${{d.Stopping}}</td>
      <td title="${{d.Group}}">${{d.Preprocessing}}</td>
      <td>${{d.train_minutes.toFixed(2)}}</td>
      <td>${{d.activeCand.toFixed(4)}} <span style="color:var(--muted)">(${{d.activeBref.toFixed(2)}})</span></td>
      <td><strong>${{d.activeDb.toFixed(4)}}</strong></td>
      <td>${{d.activeLoss.toFixed(4)}}</td>
      <td>${{dPerp.toFixed(4)}}</td>
      <td>${{eta.toFixed(4)}}</td>
      <td><strong style="color:var(--accent)">${{d.iHybrid.toFixed(4)}}</strong></td>
    `;
    tbody.appendChild(tr);
  }});
}}

function updateAll() {{
  const {{ evaluated, params }} = evaluateFilteredData();
  document.getElementById('count-visible').textContent = evaluated.length;

  const isAcc = metricMode === 'accuracy';
  const isDb = spaceMode === 'db';
  const paretoKey = isDb ? 'isParetoDb' : 'isParetoLoss';
  const yKey = isDb ? 'activeDb' : 'activeLoss';
  const tCloseKey = isDb ? 'tClosestDb' : 'tClosestLoss';
  const yCloseKey = isDb ? 'dbClosest' : 'lossClosest';
  const dPerpKey = isDb ? 'dPerpDb' : 'dPerpLoss';

  const gainLabel = isAcc ? 'ΔAcc_rel' : 'ΔB_rel';
  const candLabel = isAcc ? 'Acc' : 'B_cand';
  const refLabel = isAcc ? 'Acc_ref' : 'B_ref';
  const lossLabel = isAcc ? 'Erro (1 - Acc)' : 'Loss';

  const dom = evaluated.filter(d => !d[paretoKey]);
  const pareto = evaluated.filter(d => d[paretoKey]);
  const paretoByTime = [...pareto].sort((a, b) => a.train_minutes - b.train_minutes);

  const hoverFmt = d =>
    `<b>${{d.Group}}</b><br>` +
    `Modelo: ${{d.Model}} (${{d.Stopping}}) | Partição: ${{d.Train_Regime}}<br>` +
    `Tempo: ${{d.train_minutes.toFixed(2)}} min | ${{candLabel}}: ${{d.activeCand.toFixed(4)}} (${{refLabel}}: ${{d.activeBref.toFixed(2)}})<br>` +
    `${{gainLabel}}: ${{d.activeDb.toFixed(4)}} | ${{lossLabel}}: ${{d.activeLoss.toFixed(4)}}<br>` +
    `d_⊥: ${{d[dPerpKey].toFixed(4)}} | I_hybrid: <b>${{d.iHybrid.toFixed(4)}}</b>`;

  const showProj = document.getElementById('show-projections').checked;
  const bonusX = [], bonusY = [];
  const paretoProjX = [], paretoProjY = [];
  const domProjX = [], domProjY = [];

  if (showProj) {{
    evaluated.forEach(d => {{
      if (d[dPerpKey] < 0) {{
        bonusX.push(d.train_minutes, d[tCloseKey], null);
        bonusY.push(d[yKey], d[yCloseKey], null);
      }} else if (d[paretoKey]) {{
        paretoProjX.push(d.train_minutes, d[tCloseKey], null);
        paretoProjY.push(d[yKey], d[yCloseKey], null);
      }} else {{
        domProjX.push(d.train_minutes, d[tCloseKey], null);
        domProjY.push(d[yKey], d[yCloseKey], null);
      }}
    }});
  }}

  const maxT = evaluated.length ? Math.max(...evaluated.map(d => d.train_minutes)) * 1.06 : params.tBudget;
  const gridT = Array.from({{ length: 200 }}, (_, i) => (i / 199) * maxT);
  const meanLossRef = evaluated.length
    ? evaluated.reduce((s, d) => s + d.activeLossRef, 0) / evaluated.length
    : 0.45;
  const gridY = gridT.map(t =>
    isDb
      ? clinicalHybrid(t, params.dbMax, params.k, params.lambda)
      : lossHybrid(t, meanLossRef, meanLossRef * params.dbMax, params.k, meanLossRef * params.lambda)
  );

  const cMax = evaluated.length ? Math.max(0.2, ...evaluated.map(d => d.iHybrid)) : 1.0;

  const tracesMain = [
    {{
      x: domProjX, y: domProjY, mode: 'lines',
      line: {{ dash: 'dot', width: 0.9, color: 'rgba(148,163,184,0.32)' }},
      hoverinfo: 'skip', showlegend: false
    }},
    {{
      x: paretoProjX, y: paretoProjY, mode: 'lines',
      line: {{ dash: 'dot', width: 1.5, color: 'rgba(244,63,94,0.75)' }},
      hoverinfo: 'skip', showlegend: false
    }},
    {{
      x: bonusX, y: bonusY, mode: 'lines',
      line: {{ dash: 'dot', width: 1.5, color: 'rgba(16,185,129,0.80)' }},
      hoverinfo: 'skip', showlegend: false
    }},
    {{
      x: gridT, y: gridY, mode: 'lines', name: 'Curva Híbrida',
      line: {{ color: '#f43f5e', dash: 'dash', width: 2.5 }}
    }},
    {{
      x: paretoByTime.map(d => d.train_minutes),
      y: paretoByTime.map(d => d[yKey]),
      mode: 'lines', name: 'Fronteira Empírica',
      line: {{ color: '#e2e8f0', width: 1.6 }}
    }},
    {{
      x: dom.map(d => d.train_minutes),
      y: dom.map(d => d[yKey]),
      hovertext: dom.map(hoverFmt),
      hovertemplate: '%{{hovertext}}<extra></extra>',
      mode: 'markers', name: 'Dominados',
      marker: {{
        size: 9,
        color: dom.map(d => d.iHybrid),
        colorscale: 'Plasma',
        cmin: 0,
        cmax: cMax,
        line: {{ color: '#0f172a', width: 0.8 }}
      }}
    }},
    {{
      x: pareto.map(d => d.train_minutes),
      y: pareto.map(d => d[yKey]),
      text: pareto.map((_, i) => `#${{i + 1}}`),
      hovertext: pareto.map(hoverFmt),
      hovertemplate: '%{{hovertext}}<extra></extra>',
      mode: 'markers+text',
      textposition: isDb ? 'top center' : 'bottom center',
      textfont: {{ color: '#fda4af', size: 11 }},
      name: 'Não Dominados',
      marker: {{
        symbol: 'diamond',
        size: 13,
        color: pareto.map(d => d.iHybrid),
        colorscale: 'Plasma',
        cmin: 0,
        cmax: cMax,
        colorbar: {{ title: 'I_hybrid', thickness: 14 }},
        line: {{ color: '#f43f5e', width: 2 }}
      }}
    }}
  ];

  const yAxisTitle = isDb
    ? (isAcc ? 'Ganho de Acurácia Relativo (ΔAcc_rel)' : 'Ganho Clínico Relativo (ΔB_rel)')
    : (isAcc ? 'Taxa de Erro de Classificação (1 - Acc)' : 'Perda Clínica Ponderada (Loss)');

  const darkLayout = {{
    uirevision: `${{spaceMode}}|${{metricMode}}`,
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: '#0f172a',
    font: {{ color: '#f1f5f9', size: 11 }},
    margin: {{ l: 55, r: 20, t: 42, b: 48 }},
    xaxis: {{ title: 'Tempo médio de treinamento (min)', gridcolor: '#1e293b' }},
    yaxis: {{ title: yAxisTitle, gridcolor: '#1e293b' }},
    legend: {{ orientation: 'h', y: 1.12 }},
    hovermode: 'closest'
  }};

  const tracesScore = [
    {{
      x: dom.map(d => d.train_minutes),
      y: dom.map(d => d.iHybrid),
      hovertext: dom.map(hoverFmt),
      hovertemplate: '%{{hovertext}}<extra></extra>',
      mode: 'markers',
      name: 'Dominados',
      marker: {{ size: 8, color: '#38bdf8', opacity: 0.75 }}
    }},
    {{
      x: pareto.map(d => d.train_minutes),
      y: pareto.map(d => d.iHybrid),
      text: pareto.map((_, i) => `#${{i + 1}}`),
      hovertext: pareto.map(hoverFmt),
      hovertemplate: '%{{hovertext}}<extra></extra>',
      mode: 'markers+text',
      textposition: 'top center',
      textfont: {{ color: '#fda4af', size: 10 }},
      name: 'Não Dominados',
      marker: {{ symbol: 'diamond', size: 12, color: '#f43f5e', line: {{ color: '#fff', width: 1 }} }}
    }}
  ];

  const layoutScore = {{
    uirevision: `${{spaceMode}}|${{metricMode}}`,
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: '#0f172a',
    font: {{ color: '#f1f5f9', size: 11 }},
    margin: {{ l: 55, r: 20, t: 42, b: 48 }},
    xaxis: {{ title: 'Tempo médio de treinamento (min)', gridcolor: '#1e293b' }},
    yaxis: {{ title: 'I_hybrid_orthogonal [0, 1]', range: [-0.04, 1.06], gridcolor: '#1e293b' }},
    legend: {{ orientation: 'h', y: 1.12 }},
    hovermode: 'closest',
    shapes: [
      {{
        type: 'line',
        x0: params.tSat, x1: params.tSat,
        y0: 0, y1: 1,
        line: {{ color: '#2dd4bf', width: 1.5, dash: 'dot' }}
      }},
      {{
        type: 'line',
        x0: params.tBudget, x1: params.tBudget,
        y0: 0, y1: 1,
        line: {{ color: '#fb923c', width: 1.5, dash: 'dash' }}
      }}
    ],
    annotations: [
      {{
        x: params.tSat, y: 1.02, text: `T_sat=${{params.tSat.toFixed(1)}}m`,
        showarrow: false, font: {{ color: '#2dd4bf', size: 10 }}
      }},
      {{
        x: params.tBudget, y: 0.96, text: `T_budget=${{params.tBudget.toFixed(1)}}m`,
        showarrow: false, font: {{ color: '#fb923c', size: 10 }}
      }}
    ]
  }};

  Plotly.react('plot-main', tracesMain, darkLayout, {{ responsive: true }});
  Plotly.react('plot-score', tracesScore, layoutScore, {{ responsive: true }});
  renderRankingTable(evaluated, paretoKey);
}}

[
  'param-dbmax',
  'param-tsat',
  'param-tbudget',
  'param-lambda',
  'param-alpha',
  'param-bref'
].forEach(id => {{
  document.getElementById(id).addEventListener('input', scheduleUpdate);
}});

['use-bref-override', 'show-projections'].forEach(id => {{
  document.getElementById(id).addEventListener('change', scheduleUpdate);
}});

window.addEventListener('DOMContentLoaded', () => {{
  initFilters();
  const restored = restoreState();
  if (!restored) {{
    loadPresetForSelection();
  }} else {{
    updateAll();
  }}
}});
</script>
</body>
</html>
"""

    os.makedirs(os.path.dirname(output_html_path), exist_ok=True)
    with open(output_html_path, "w", encoding="utf-8") as f:
        f.write(html_template)

    print(f"      Dashboard interativo salvo em: {output_html_path}", flush=True)
    if open_browser:
        webbrowser.open(Path(output_html_path).resolve().as_uri())


def main() -> pd.DataFrame:
    df_groups = load_aggregated_groups(
        logs_dir=LOGS_DIR,
        **BASE_WEIGHTS,
        active_datasets=ACTIVE_DATASETS,
        use_standard_accuracy=USE_STANDARD_ACCURACY,
    )
    if df_groups.empty:
        print("Nenhum dado válido encontrado para os datasets ativos.", flush=True)
        return pd.DataFrame()

    print("[3/4] Avaliando curvas híbridas e projeções ortogonais por estrato...", flush=True)
    evaluated_parts: List[pd.DataFrame] = []
    pareto_parts: List[pd.DataFrame] = []

    strata = sorted(
        df_groups.groupby(["Dataset", "Train_Regime"], sort=False),
        key=lambda item: (item[0][0], _regime_sort_key(item[0][1])),
    )

    for (dataset, regime), sub_df in strata:
        cfg = _get_stratum_config(dataset, regime)
        marked_df = mark_nondominated(sub_df)
        eval_df, params = evaluate_clinical_orthogonal_hybrid(marked_df, cfg)
        eval_df = eval_df.sort_values("i_hybrid_orthogonal", ascending=False).reset_index(drop=True)

        stratum_title = f"{dataset.upper()} ({regime})"
        pareto_df = print_nondominated_projections(eval_df, params, stratum_title)

        evaluated_parts.append(eval_df)
        pareto_parts.append(pareto_df)

        if SAVE_STATIC_PNGS:
            png_gain = os.path.join(LOGS_DIR, f"hybrid_orthogonal_{dataset}_{regime}.png")
            png_loss = os.path.join(LOGS_DIR, f"loss_hybrid_orthogonal_{dataset}_{regime}.png")
            plot_clinical_hybrid_dashboard(eval_df, params, stratum_title, png_gain)
            plot_clinical_loss_dashboard(eval_df, params, stratum_title, png_loss)

    df_all = pd.concat(evaluated_parts, ignore_index=True)
    df_pareto_all = pd.concat(pareto_parts, ignore_index=True)

    print("[4/4] Exportando resultados tabulares e dashboard interativo...", flush=True)
    csv_all_path = os.path.join(LOGS_DIR, "hybrid_orthogonal_efficiency.csv")
    csv_pareto_path = os.path.join(LOGS_DIR, "hybrid_nondominated_projections.csv")
    html_path = os.path.join(LOGS_DIR, "hybrid_orthogonal_dashboard.html")

    df_all.to_csv(csv_all_path, index=False)
    df_pareto_all.to_csv(csv_pareto_path, index=False)
    print(f"      CSV completo salvo em: {csv_all_path}", flush=True)
    print(f"      CSV não dominados salvo em: {csv_pareto_path}", flush=True)

    export_interactive_html_dashboard(
        df_all=df_all,
        output_html_path=html_path,
        open_browser=OPEN_INTERACTIVE_DASHBOARD,
    )
    return df_all


if __name__ == "__main__":
    main()
