import json
import math
import os
import re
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

TIME_TOLERANCE_MIN = 0.1  # 6s de tolerância para evitar degraus verticais na fronteira empírica

# ==============================================================================
# 1. PESOS DE RISCO CLÍNICO (CUSTO RELATIVO DOS ERROS NA MATRIZ DE CONFUSÃO)
# ==============================================================================
# Normalizados pelo maior peso (max_w) para produzir loss_cand em [0, 1] e
# benefício clínico B = 1 - loss_cand em [0, 1].
BASE_WEIGHTS = {
    "w_fn": 2.0,     # Falso Negativo (doente -> normal): maior gravidade clínica
    "w_cross": 1.5,  # Erro Cruzado (HCM <-> DCM): detecta doença, mas erra o subtipo
    "w_fp": 1.0,     # Falso Positivo (normal -> doente): menor gravidade imediata
}

# ==============================================================================
# 2. PARÂMETROS DA CURVA HÍBRIDA E DA PROJEÇÃO ORTOGONAL POR ESTRATO
# ==============================================================================
# Equação ascendente (Ganho Clínico Relativo):
#   DeltaB_hib(t) = delta_b_max * (1 - exp(-k * t)) + slope_lambda * t
#
# Equação decrescente irmã (Perda Clínica Ponderada):
#   Loss_hib(t)   = L_ref - (L_ref * delta_b_max) * (1 - exp(-k * t)) - (L_ref * slope_lambda) * t
#   onde k = ln(20) / t_sat_min  e  L_ref = 1 - b_ref.
#
# Eficiência ortogonal com sinal e assimetria:
#   eta_orth = exp(-alpha_orth * d_perp), se d_perp >= 0 (abaixo da curva / déficit)
#   eta_orth = exp(-1.0 * d_perp),        se d_perp <  0 (acima da curva / bônus natural)
#
# Ordem de busca automática na configuração:
#   (dataset, regime) -> (dataset, "default") -> ("default", "default")
HYBRID_CLINICAL_CONFIG: Dict[Tuple[str, str], Dict[str, Optional[float]]] = {
    ("incor", "100pct"): {
        "delta_b_max": 0.81,
        "t_sat_min": 4.0,
        "slope_lambda": 0.0005,
        "t_budget_min": None,      # PRIORITÁRIO (None -> usa fallback: 0.81 / 0.025 = 32.4 min)
        "delta_b_per_min": 0.025,  # FALLBACK usado apenas quando t_budget_min is None
        "alpha_orth": 4.0,
        "b_ref": 0.55,
    },
    ("incor", "50pct"): {
        "delta_b_max": 0.74,
        "t_sat_min": 3.5,
        "slope_lambda": 0.0007,
        "t_budget_min": None,
        "delta_b_per_min": 0.028,
        "alpha_orth": 3.5,
        "b_ref": 0.55,
    },
    ("incor", "30pct"): {
        "delta_b_max": 0.65,
        "t_sat_min": 3.0,
        "slope_lambda": 0.0010,
        "t_budget_min": None,
        "delta_b_per_min": 0.030,
        "alpha_orth": 3.0,
        "b_ref": 0.55,
    },
    ("incor", "20pct"): {
        "delta_b_max": 0.58,
        "t_sat_min": 2.5,
        "slope_lambda": 0.0012,
        "t_budget_min": None,
        "delta_b_per_min": 0.032,
        "alpha_orth": 3.0,
        "b_ref": 0.55,
    },
    ("incor", "10pct"): {
        "delta_b_max": 0.48,
        "t_sat_min": 2.0,
        "slope_lambda": 0.0015,
        "t_budget_min": None,
        "delta_b_per_min": 0.035,
        "alpha_orth": 3.0,
        "b_ref": 0.55,
    },
    ("incor", "default"): {
        "delta_b_max": 0.65,
        "t_sat_min": 3.0,
        "slope_lambda": 0.0010,
        "t_budget_min": None,
        "delta_b_per_min": 0.030,
        "alpha_orth": 3.0,
        "b_ref": 0.55,
    },
    ("mms", "100pct"): {
        "delta_b_max": 0.62,
        "t_sat_min": 6.0,
        "slope_lambda": 0.0004,
        "t_budget_min": None,
        "delta_b_per_min": 0.020,
        "alpha_orth": 3.0,
        "b_ref": None,
    },
    ("mms", "30pct"): {
        "delta_b_max": 0.55,
        "t_sat_min": 4.0,
        "slope_lambda": 0.0008,
        "t_budget_min": None,
        "delta_b_per_min": 0.025,
        "alpha_orth": 3.0,
        "b_ref": None,
    },
    ("default", "default"): {
        "delta_b_max": 0.75,
        "t_sat_min": 5.0,
        "slope_lambda": 0.0005,
        "t_budget_min": None,
        "delta_b_per_min": 0.025,
        "alpha_orth": 3.0,
        "b_ref": None,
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
    """
    Extrai (technique, regime, preprocessing) automaticamente para qualquer partição.
    Exemplos:
      - 'incor_dual_full_CLAHE_Norm_min_max' -> ('incor_dual_full', '100pct', 'CLAHE_Norm_min_max')
      - 'incor_dual_full_CLAHE_TrainData_20pct' -> ('incor_dual_full_TrainData_20pct', '20pct', 'CLAHE')
    """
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
) -> pd.DataFrame:
    print(f"[1/4] Buscando arquivos JSON em: {logs_dir}", flush=True)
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

        per_run_clinical = [
            m.compute_clinical_metrics(w_fn=w_fn, w_cross=w_cross, w_fp=w_fp, b_ref_override=b_ref_override)
            for m in ms
        ]
        b_refs = [x[0] for x in per_run_clinical]
        b_cands = [x[1] for x in per_run_clinical]
        delta_bs = [x[2] for x in per_run_clinical]
        loss_refs = [x[3] for x in per_run_clinical]
        loss_cands = [x[4] for x in per_run_clinical]

        rows.append(
            {
                "Dataset": dataset,
                "Train_Regime": regime,
                "Technique": technique,
                "Group": group_name,
                "Preprocessing": preprocessing,
                "Runs": len(ms),
                "accuracy": float(np.mean([m.accuracy for m in ms])),
                "accuracy_std": float(np.std([m.accuracy for m in ms], ddof=1)) if len(ms) > 1 else 0.0,
                "b_ref": float(np.mean(b_refs)),
                "b_candidate": float(np.mean(b_cands)),
                "delta_b_rel": float(np.mean(delta_bs)),
                "delta_b_std": float(np.std(delta_bs, ddof=1)) if len(ms) > 1 else 0.0,
                "loss_ref": float(np.mean(loss_refs)),
                "loss_cand": float(np.mean(loss_cands)),
                "loss_std": float(np.std(loss_cands, ddof=1)) if len(ms) > 1 else 0.0,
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
    """
    Marca os pontos não dominados em ambos os espaços:
      - is_pareto: maximiza delta_b_rel e minimiza train_minutes
      - is_pareto_loss: minimiza loss_cand e minimiza train_minutes
    """
    res = df.copy().reset_index(drop=True)
    times = res["train_minutes"].to_numpy(dtype=float)
    gains = res["delta_b_rel"].to_numpy(dtype=float)
    losses = res["loss_cand"].to_numpy(dtype=float)
    n = len(res)

    is_pareto = np.ones(n, dtype=bool)
    is_pareto_loss = np.ones(n, dtype=bool)

    for i in range(n):
        # Espaço DeltaB_rel (maior é melhor)
        strict_dom = (times <= times[i]) & (gains >= gains[i]) & ((times < times[i]) | (gains > gains[i]))
        eps_dom = (times <= times[i] + time_tol) & (gains > gains[i] + 1e-6)
        dom = strict_dom | eps_dom
        dom[i] = False
        if np.any(dom):
            is_pareto[i] = False

        # Espaço Loss (menor é melhor)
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
    """Resolve t_budget_min priorizando o valor explícito e usando delta_b_per_min como fallback."""
    if cfg.get("t_budget_min") is not None:
        return max(1e-3, float(cfg["t_budget_min"])), "t_budget_min (prioritário)"

    delta_b_per_min = max(1e-6, float(cfg.get("delta_b_per_min", 0.025)))
    return delta_b_max / delta_b_per_min, "delta_b_per_min (fallback)"


def evaluate_clinical_orthogonal_hybrid(
    df: pd.DataFrame,
    cfg: Dict[str, Optional[float]],
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Avalia simultaneamente com distância ortogonal COM SINAL e expoente assimétrico:
      - d_perp >= 0 (região de déficit): eta_orth = exp(-alpha_orth * d_perp)
      - d_perp <  0 (região de superação): eta_orth = exp(-1.0 * d_perp) = exp(|d_perp|)
    """
    res = df.copy()

    delta_b_max = max(1e-4, float(cfg["delta_b_max"]))
    t_sat = max(1e-3, float(cfg["t_sat_min"]))
    slope_lambda = float(cfg["slope_lambda"])
    alpha = float(cfg.get("alpha_orth", 3.0))

    k = math.log(20.0) / t_sat
    t_budget, budget_source = _resolve_t_budget(cfg, delta_b_max)

    # Parâmetros equivalentes da curva decrescente irmã (Loss)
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

        # --- 1. Avaliação no espaço DeltaB_rel (curva crescente) ---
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

        # --- 2. Avaliação no espaço irmão Loss (curva decrescente) ---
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
    """Imprime no console a tabela detalhada de projeção numérica dos pontos não dominados."""
    pareto_df = df_val[df_val["is_pareto"]].copy().reset_index(drop=True)
    pareto_df.insert(0, "Rank", [f"#{i + 1}" for i in range(len(pareto_df))])

    print("\n" + "=" * 116, flush=True)
    print(
        f"PROJEÇÃO NUMÉRICA DOS NÃO DOMINADOS — {stratum_title}\n"
        f"Parâmetros: ΔB_max={params['delta_b_max']:.2f} | T_sat={params['t_sat_min']:.1f}m | "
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
    """Dashboard principal: Ganho Clínico Relativo (ΔB_rel) x Tempo (curva crescente)."""
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.4))

    dom_df = df[~df["is_pareto"]]
    pareto_ranked = df[df["is_pareto"]].sort_values("i_hybrid_orthogonal", ascending=False).reset_index(drop=True)
    pareto_by_time = pareto_ranked.sort_values("train_minutes")

    vmax_color = max(0.15, float(df["i_hybrid_orthogonal"].max()))

    # --- PAINEL 1: Ganho Clínico Relativo (ΔB_rel) x Tempo + Curva Híbrida Crescente ---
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
        label="Fronteira Empírica (ΔB_rel × T)",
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
            f"Curva Híbrida (ΔB_max={params['delta_b_max']:.2f}, "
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
    ax1.set_title("1. Ganho Clínico Relativo (ΔB_rel) × Tempo e Projeção Ortogonal", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Tempo médio de treinamento (min)")
    ax1.set_ylabel("Ganho Clínico Relativo médio (ΔB_rel)")
    ax1.legend(loc="upper left", fontsize=7.6)
    ax1.grid(alpha=0.25, linestyle="--")

    # --- PAINEL 2: Nota Final vs. Tempo ---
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
        f"2. Índice Clínico Ortogonal vs. Tempo (α_pen = {params['alpha']:.1f}, α_bonus = 1.0)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Tempo médio de treinamento (min)")
    ax2.set_ylabel("I_hybrid_orthogonal [0, 1]")
    ax2.set_ylim(-0.04, 1.05)
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.25, linestyle="--")

    fig.suptitle(
        f"Avaliação Unificada no Espaço Clínico (ΔB_rel × Tempo) — {stratum_title}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"      Gráfico (ΔB_rel) salvo em: {output_path}", flush=True)


def plot_clinical_loss_dashboard(
    df: pd.DataFrame,
    params: Dict[str, float],
    stratum_title: str,
    output_path: str,
) -> None:
    """
    Gráfico irmão: Perda Clínica Ponderada (loss_cand) x Tempo com Curva Híbrida DECRESCENTE.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.4))

    dom_df = df[~df["is_pareto_loss"]]
    pareto_ranked = df[df["is_pareto_loss"]].sort_values("i_hybrid_orthogonal", ascending=False).reset_index(drop=True)
    pareto_by_time = pareto_ranked.sort_values("train_minutes")

    vmax_color = max(0.15, float(df["i_hybrid_orthogonal"].max()))

    # --- PAINEL 1: Perda Clínica (loss_cand) x Tempo + Curva Híbrida Decrescente ---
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
        label="Fronteira Empírica (Loss × T)",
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

    legend_lines = ["Não Dominados (Menor Loss × T):"]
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
    ax1.set_title("1. Perda Clínica (Loss) × Tempo e Curva Híbrida Decrescente", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Tempo médio de treinamento (min)")
    ax1.set_ylabel("Perda Clínica Ponderada média (Loss)")
    ax1.legend(loc="lower left", fontsize=7.6)
    ax1.grid(alpha=0.25, linestyle="--")

    # --- PAINEL 2: Nota Final vs. Tempo (Fronteira Loss) ---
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
        label="Pontos Não Dominados (Loss × T)",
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
        f"2. Índice Clínico Ortogonal vs. Tempo (α_pen = {params['alpha']:.1f}, α_bonus = 1.0)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Tempo médio de treinamento (min)")
    ax2.set_ylabel("I_hybrid_orthogonal [0, 1]")
    ax2.set_ylim(-0.04, 1.05)
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.25, linestyle="--")

    fig.suptitle(
        f"Avaliação Irmã no Espaço de Perda Clínica (Loss × Tempo) — {stratum_title}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"      Gráfico irmão (Loss) salvo em: {output_path}", flush=True)


def run_clinical_hybrid_validation() -> pd.DataFrame:
    df_groups = load_aggregated_groups(**BASE_WEIGHTS, active_datasets=ACTIVE_DATASETS)
    if df_groups.empty:
        print("Nenhum dado válido encontrado nos logs para os datasets ativos.", flush=True)
        return pd.DataFrame()

    print("[3/4] Avaliando Curvas Híbridas (ΔB_rel crescente e Loss decrescente) por estrato...", flush=True)
    all_results: List[pd.DataFrame] = []
    all_pareto_tables: List[pd.DataFrame] = []

    strata = sorted(
        df_groups.groupby(["Dataset", "Train_Regime"], sort=False),
        key=lambda item: (item[0][0], _regime_sort_key(item[0][1])),
    )

    for (dataset, regime), sub_df in strata:
        stratum_id = f"{dataset}_{regime}"
        stratum_title = f"Dataset: {dataset.upper()} | Treinamento: {regime}"

        cfg = _get_stratum_config(dataset, regime)

        df_marked = mark_nondominated(sub_df)
        df_val, params = evaluate_clinical_orthogonal_hybrid(df_marked, cfg)
        df_val = df_val.sort_values("i_hybrid_orthogonal", ascending=False).reset_index(drop=True)
        all_results.append(df_val)

        pareto_table = print_nondominated_projections(df_val, params, stratum_title)
        all_pareto_tables.append(pareto_table)

        # 1. Gráfico principal (DeltaB_rel crescente)
        plot_db_path = os.path.join(LOGS_DIR, f"clinical_hybrid_orthogonal_{stratum_id}.png")
        plot_clinical_hybrid_dashboard(df_val, params, stratum_title, plot_db_path)

        # 2. Gráfico irmão (Loss decrescente)
        plot_loss_path = os.path.join(LOGS_DIR, f"clinical_loss_hybrid_orthogonal_{stratum_id}.png")
        plot_clinical_loss_dashboard(df_val, params, stratum_title, plot_loss_path)

    os.makedirs(LOGS_DIR, exist_ok=True)

    final_df = pd.concat(all_results, ignore_index=True)
    csv_all_path = os.path.join(LOGS_DIR, "clinical_hybrid_orthogonal_efficiency.csv")
    final_df.to_csv(csv_all_path, index=False)

    pareto_all_df = pd.concat(all_pareto_tables, ignore_index=True)
    csv_pareto_path = os.path.join(LOGS_DIR, "clinical_hybrid_nondominated_projections.csv")
    pareto_all_df.to_csv(csv_pareto_path, index=False)

    print(f"\n[4/4] Tabelas salvas em:\n      - Geral: {csv_all_path}\n      - Não Dominados: {csv_pareto_path}", flush=True)
    return final_df


if __name__ == "__main__":
    run_clinical_hybrid_validation()