#
# Authors: SCB
# Maintainers: SCB
# Copyright: 2026, VIRTUALSOFT
# ===============================
# /bets_pru/process/src

# --- Config ---

import argparse
import polars as pl
import pyarrow.parquet as pq
from visidata import vd as _vd
import pandera.polars as pa
import logging
from pathlib import Path
import yfinance as yf
from xlsxwriter import Workbook

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import numpy as np

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import Ridge

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

pl.Config.set_tbl_rows(20)

logging.info("create functions")
def row_hash_native(cols: pl.Expr = pl.all(), separator: str = "|") -> pl.Expr:
    return (
        pl.concat_str(
            cols.cast(pl.String).fill_null(""),
            separator=separator,
        )
        .hash()
    )

def vd(df):
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    _vd.view(df.to_dicts())

logging.info("define arguments")
def getargs():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_bonos",
                        default="~/bets_pru/data_orgn/Prueba_Modelamiento/datos/abuso_bonos.csv")
    parser.add_argument("--input_usuarios",
                        default="~/bets_pru/data_orgn/Prueba_Modelamiento/datos/usuarios.csv")
    parser.add_argument("--input_embeddings",
                        default="~/bets_pru/data_orgn/Prueba_Modelamiento/datos/embeddings.csv")
    parser.add_argument("--output_result_1",
                        default="~/bets_pru/process/output/results_1.xlsx")
    parser.add_argument("--output_result_2",
                        default="~/bets_pru/process/output/results_2.xlsx")
    args, _ = parser.parse_known_args()
    return args
args = getargs()


logging.info("load data")
bonos = pl.read_csv(args.input_bonos)

usrs = pl.read_csv(args.input_usuarios)

hnl_2_usd = yf.download("HNL=X", start="2026-01-20", end="2026-10-01", progress=False)

embddngs = pl.read_csv(args.input_embeddings)

logging.info("clean data")
hnl_2_usd = (
    pl.from_pandas(
        hnl_2_usd["Close"]
        .reset_index()
        .rename(columns={"Date": "fecha", "HNL=X": "hnl_por_usd"})
    )
    .with_columns(pl.col("fecha").cast(pl.Date))
    .drop_nulls("hnl_por_usd")
    .sort("fecha")
)

cols_monetarias = [
    "depositos_30d",
    "monto_bonos_30d",
    "apuestas_30d",
    "retiros_30d",
]

bonos = (
    bonos
    .with_columns(pl.col("fecha_corte").str.to_date("%Y-%m-%d"))
    .sort("fecha_corte")
    .join_asof(
        hnl_2_usd,
        left_on="fecha_corte",
        right_on="fecha",
        strategy="backward",
    )
    .with_columns(
        pl.col("fecha_corte").dt.year().cast(pl.Int32).alias("anio_corte"),
        pl.col("fecha_corte").dt.month().cast(pl.Int32).alias("mes_corte"),
        pl.when(pl.col("moneda") == "HNL")
        .then(pl.col(cols_monetarias) / pl.col("hnl_por_usd"))
        .otherwise(pl.col(cols_monetarias))
        .name.suffix("_usd"),
    )
)

logging.info("test hypotheses")
dupl_filas = bonos.is_duplicated().sum()

assert dupl_filas == 0, f"there are {dupl_filas} records duplicated"

bonos = (
    bonos
    .pipe(
        pa.DataFrameSchema(
            columns={
                "usuario_id": pa.Column(nullable=False),
                "fecha_corte": pa.Column(nullable=False),
                "hnl_por_usd": pa.Column(nullable=False, checks=pa.Check.greater_than(0)),
                "monto_bonos_30d_usd": pa.Column(nullable=False),
                "anio_corte": pa.Column(nullable=False, checks=pa.Check.equal_to(2026)),
                "mes_corte": pa.Column(nullable=False, checks=pa.Check.in_range(1, 9)),
            },
            unique=["usuario_id", "fecha_corte"],
        ).validate
    )
)

logging.info("summary")
stats_all = (
    bonos
    .with_columns(
        (pl.col("bonos_reclamados_30d") >= 3).alias("cumple_regla_actual"),
        pl.col("fecha_revision").is_not_null().alias("fue_revisado"),
    )
    .group_by("mes_corte")
    .agg(
        pl.len().alias("total_usuarios"),
        pl.col("cumple_regla_actual").sum().alias("candidatos_regla"),
        pl.col("fue_revisado").sum().alias("revisados_total"),
        (pl.col("cumple_regla_actual") & pl.col("fue_revisado")).sum().alias("revisados_regla"),
        pl.col("marcado_abuso").sum().alias("abusadores_detectados"),
        pl.when(pl.col("cumple_regla_actual") & (pl.col("marcado_abuso") == 1))
        .then(pl.col("monto_bonos_30d_usd"))
        .otherwise(0.0)
        .sum()
        .alias("ahorro_bruto_regla_usd"),
    )
    .sort("mes_corte")
    .with_columns(
        (pl.col("revisados_regla") * 4.0).alias("costo_regla_usd"),
    )
    .with_columns(
        (pl.col("ahorro_bruto_regla_usd") - pl.col("costo_regla_usd")).alias("ahorro_neto_regla_usd"),
        (pl.col("abusadores_detectados") / pl.col("revisados_total")).round(3).alias("precision_global"),
    )
)

stats_mature = (
    bonos
    .filter(pl.col("mes_corte") <= 7)
    .with_columns(
        (pl.col("bonos_reclamados_30d") >= 3).alias("cumple_regla"),
        pl.col("fecha_revision").is_not_null().alias("fue_revisado"),
    )
    .group_by("mes_corte")
    .agg(
        pl.col("fue_revisado").sum().alias("rev_total"),
        pl.col("marcado_abuso").sum().alias("abuso_total"),
        pl.when(pl.col("marcado_abuso") == 1)
        .then(pl.col("monto_bonos_30d_usd"))
        .otherwise(0.0)
        .sum()
        .alias("ahorro_bruto_total_usd"),
        (pl.col("cumple_regla") & pl.col("fue_revisado")).sum().alias("rev_regla"),
        (pl.col("cumple_regla") & (pl.col("marcado_abuso") == 1)).sum().alias("abuso_regla"),
        pl.when(pl.col("cumple_regla") & (pl.col("marcado_abuso") == 1))
        .then(pl.col("monto_bonos_30d_usd"))
        .otherwise(0.0)
        .sum()
        .alias("ahorro_bruto_regla_usd"),
    )
    .sort("mes_corte")
    .with_columns(
        (pl.col("ahorro_bruto_total_usd") - pl.col("rev_total") * 4.0).alias("ahorro_neto_total_usd"),
        (pl.col("ahorro_bruto_regla_usd") - pl.col("rev_regla") * 4.0).alias("ahorro_neto_regla_usd"),
        (pl.col("abuso_regla") / pl.col("rev_regla")).round(3).alias("precision_regla"),
    )
)


bonos_rev = (
    bonos
    .filter(pl.col("fecha_revision").is_not_null())
)

logging.info("build model")
bonos_feat = (
    bonos
    .with_columns(
        (pl.col("fecha_corte") - pl.col("fecha_registro").str.to_date("%Y-%m-%d"))
        .dt.total_days()
        .clip(lower_bound=0)
        .alias("antiguedad_dias"),
        (pl.col("marca") == "B").cast(pl.Int8).alias("es_marca_b"),
    )
)

features = [
    "es_marca_b", "antiguedad_dias", "depositos_30d_usd", "n_depositos_30d",
    "bonos_reclamados_30d", "monto_bonos_30d_usd", "tasa_redencion",
    "apuestas_30d_usd", "retiros_30d_usd", "pct_apuestas_cuota_baja",
    "dispositivos_distintos", "cuentas_mismo_dispositivo", "dias_activos_30d"
]

rev_maduro = bonos_feat.filter(pl.col("fecha_revision").is_not_null() & (pl.col("mes_corte") <= 7))
train_df = rev_maduro.filter(pl.col("mes_corte") <= 5)
val_df = rev_maduro.filter(pl.col("mes_corte").is_in([6, 7]))

X_train = train_df.select(features).fill_null(0.0).to_numpy()
y_train = train_df["marcado_abuso"].to_numpy()

X_val = val_df.select(features).fill_null(0.0).to_numpy()
y_val = val_df["marcado_abuso"].to_numpy()

param_grid = ParameterGrid({
    "C": [0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
    "tol": [1e-4, 1e-5],
})

resultados_grid = []

logging.info("train")
for params in param_grid:
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=params["C"], tol=params["tol"], max_iter=1000, random_state=5),
    )
    clf.fit(X_train, y_train)
    p_val = clf.predict_proba(X_val)[:, 1]

    resultados_grid.append({
        "C": params["C"],
        "tol": params["tol"],
        "roc_auc": roc_auc_score(y_val, p_val),
        "modelo": clf,
        "p_val": p_val,
    })

logging.info("select best model")
resultados_grid.sort(key=lambda x: x["roc_auc"], reverse=True)
mejor = resultados_grid[0]
mejor_modelo = mejor["modelo"]

tabla_mejor_modelo = pl.DataFrame({
    "modelo": ["LogisticRegression"],
    "C": [mejor["C"]],
    "tol": [mejor["tol"]],
    "auc": [round(mejor["roc_auc"], 4)],
})

print("best model:")
print(tabla_mejor_modelo)

logging.info("variable importance")
X_full = rev_maduro.select(features).fill_null(0.0).to_numpy()
y_full = rev_maduro["marcado_abuso"].to_numpy()

modelo_final = make_pipeline(
    StandardScaler(),
    LogisticRegression(C=mejor["C"], tol=mejor["tol"], max_iter=1000, random_state=5),
)
modelo_final.fit(X_full, y_full)

pesos = modelo_final.named_steps["logisticregression"].coef_[0]

tabla_variables = (
    pl.DataFrame({
        "variable": features,
        "peso": pesos,
    })
    .with_columns(
        pl.col("peso").abs().round(3).alias("importancia"),
        pl.when(pl.col("peso") > 0)
        .then(pl.lit("aumenta riesgo"))
        .otherwise(pl.lit("reduce riesgo"))
        .alias("efecto"),
    )
    .select(["variable", "importancia", "efecto"])
    .sort("importancia", descending=True)
)
print("feature importance")
print(tabla_variables)

logging.info("compare savings")
val_eval = val_df.with_columns(
    pl.Series("prob_abuso", mejor["p_val"]),
    (pl.col("bonos_reclamados_30d") >= 3).alias("regla_3"),
).with_columns(
    (pl.col("prob_abuso") * pl.col("monto_bonos_30d_usd") - 4.0).alias("ganancia_esperada")
)

res_actual = val_eval.select(
    pl.lit("metodologia actual").alias("estrategia"),
    (pl.len() / 2).alias("revisados_mes"),
    (pl.col("marcado_abuso").sum() / 2).alias("abusadores_mes"),
    (
        pl.when(pl.col("marcado_abuso") == 1)
        .then(pl.col("monto_bonos_30d_usd"))
        .otherwise(0.0)
        .sum() / 2
    ).alias("ahorro_bruto_usd"),
)

res_regla = val_eval.filter(pl.col("regla_3")).select(
    pl.lit("solo regla >= 3 bonos").alias("estrategia"),
    (pl.len() / 2).alias("revisados_mes"),
    (pl.col("marcado_abuso").sum() / 2).alias("abusadores_mes"),
    (
        pl.when(pl.col("marcado_abuso") == 1)
        .then(pl.col("monto_bonos_30d_usd"))
        .otherwise(0.0)
        .sum() / 2
    ).alias("ahorro_bruto_usd"),
)

res_modelo = (
    val_eval
    .filter(pl.col("ganancia_esperada") > 0)
    .sort(["mes_corte", "ganancia_esperada"], descending=[False, True])
    .with_columns(pl.cum_count("usuario_id").over("mes_corte").alias("orden"))
    .filter(pl.col("orden") <= 600)
    .select(
        pl.lit("modelo nuevo").alias("estrategia"),
        (pl.len() / 2).alias("revisados_mes"),
        (pl.col("marcado_abuso").sum() / 2).alias("abusadores_mes"),
        (
            pl.when(pl.col("marcado_abuso") == 1)
            .then(pl.col("monto_bonos_30d_usd"))
            .otherwise(0.0)
            .sum() / 2
        ).alias("ahorro_bruto_usd"),
    )
)

tabla_comparacion_dinero = (
    pl.concat([res_actual, res_regla, res_modelo])
    .with_columns(
        (pl.col("revisados_mes") * 4.0).alias("costo_usd"),
    )
    .with_columns(
        (pl.col("ahorro_bruto_usd") - pl.col("costo_usd")).alias("ahorro_neto_usd"),
    )
    .with_columns(
        pl.col([
            "revisados_mes",
            "abusadores_mes",
            "ahorro_bruto_usd",
            "costo_usd",
            "ahorro_neto_usd",
        ]).round(1),
    )
)
print("saved money comparison")
print(tabla_comparacion_dinero)

logging.info("verify order")
assert usrs["usuario_id"].equals(embddngs["usuario_id"]), "users records and embeddings are different"

emb_cols = [f"e{i:02d}" for i in range(64)]

e_npy = embddngs.select(emb_cols).to_numpy()

normas = np.linalg.norm(e_npy, axis=1)

pca = PCA(n_components=10, random_state=5)

e_pca = pca.fit_transform(e_npy)

print("explained variance PC1 to PC5:", np.round(pca.explained_variance_ratio_[:5], 4))

tabla_clusters = []
for k in [2, 3, 4, 6]:
    grupos = KMeans(n_clusters=k, n_init=10, random_state=5).fit_predict(e_npy)
    tabla_clusters.append({
        "num_grupos_k": k,
        "silhouette": round(float(silhouette_score(e_npy, grupos)), 4),
    })

tabla_clusters = pl.DataFrame(tabla_clusters)
print("k-means clusters")
print(tabla_clusters)

resultados_info = []

for col in ["marca", "pais", "dispositivo"]:
    y_cat = usrs[col].to_numpy()
    clf_probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    auc = cross_val_score(clf_probe, e_npy, y_cat, cv=5, scoring="roc_auc_ovr").mean()
    resultados_info.append({
        "variable": col,
        "metrica": "AUC",
        "valor": round(float(auc), 4),
    })


numeric_cols = [
    "antiguedad_dias",
    "sesiones_semana",
    "eventos_por_sesion",
    "ticket_promedio_usd",
    "pct_casino",
    "pct_deportes_prepartido",
    "pct_deportes_en_vivo",
    "hora_pico",
]

for col in numeric_cols:
    y_num = usrs[col].to_numpy()
    reg_probe = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    r2 = cross_val_score(reg_probe, e_npy, y_num, cv=5, scoring="r2").mean()
    resultados_info.append({
        "variable": col,
        "metrica": "R2",
        "valor": round(float(r2), 4),
    })

tabla_info_embeddings = pl.DataFrame(resultados_info).sort("valor", descending=True)
print("information captured by embeddings per user variable")
print(tabla_info_embeddings)

logging.info("export results")
output_path = Path(args.output_result_1).expanduser()
output_path.parent.mkdir(parents=True, exist_ok=True)

with Workbook(output_path) as wb:
    tabla_comparacion_dinero.write_excel(workbook=wb, worksheet="mejor_metodologia",)
    tabla_variables.write_excel(workbook=wb, worksheet="variables_clave",)
    tabla_mejor_modelo.write_excel(workbook=wb, worksheet="mejor_modelo",)

output_path_2 = Path(args.output_result_2).expanduser()

output_path_2 = Path(args.output_result_2).expanduser()
with Workbook(output_path_2) as wb:
    tabla_info_embeddings.write_excel(workbook=wb, worksheet="info_embeddings", autofit=True)
    tabla_clusters.write_excel(workbook=wb, worksheet="grupos_kmeans", autofit=True)

logging.info("done bets_test.py")
# done.

