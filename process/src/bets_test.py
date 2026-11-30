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
import yfinance as yf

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
    args, _ = parser.parse_known_args()
    return args
args = getargs()


logging.info("load data")
bonos = pl.read_csv(args.input_bonos)

usrs = pl.read_csv(args.input_usuarios)

hnl_2_usd = yf.download("HNL=X", start="2026-01-31", end="2026-09-30", progress=False)

logging.info("clean data")
hnl_2_usd = pl.from_pandas(
    hnl_2_usd["Close"]
    .reset_index()
    .rename(columns={"Date": "fecha", "HNL=X": "hnl_por_usd"})
)

hnl_2_usd = (
    hnl_2_usd
    .with_columns(pl.col("fecha").cast(pl.Date).dt.to_string("%Y-%m-%d"))
)

mean_hnl = sum(hnl_2_usd["hnl_por_usd"])/hnl_2_usd.shape[0]

bonos = (
    bonos
    .join(hnl_2_usd, left_on="fecha_corte", right_on="fecha", how="left")
    .with_columns(
        pl.col("fecha_corte").str.to_date("%Y-%m-%d").dt.year().cast(pl.Int32).alias("anio_corte"),
        pl.col("fecha_corte").str.to_date("%Y-%m-%d").dt.month().cast(pl.Int32).alias("mes_corte"),
        pl.when((pl.col("moneda") == "HNL") & pl.col("hnl_por_usd").is_not_null())
        .then(pl.col("apuestas_30d") / pl.col("hnl_por_usd"))
        .when(pl.col("moneda") == "HNL")
        .then(pl.col("apuestas_30d") / mean_hnl)
        .otherwise(pl.col("apuestas_30d"))
        .alias("apuestas_30d_clean"),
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
                "anio_corte": pa.Column(nullable=False, checks=pa.Check.equal_to(2026)),
                "mes_corte": pa.Column(nullable=False, checks=pa.Check.in_range(1, 9)),
            },
            unique=["usuario_id", "fecha_corte"],
        ).validate
    )
)

bonos_rev = (
    bonos
    .filter(pl.col("fecha_revision").is_not_null())
)




