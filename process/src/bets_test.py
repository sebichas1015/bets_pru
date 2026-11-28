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

logging.info("test hypotheses")
dupl_filas = bonos.is_duplicated().sum()

assert dupl_filas == 0, f"there are {dupl_filas} records duplicated"

bonos = (
    bonos
    .with_columns(
        pl.col("fecha_corte").str.to_date("%Y-%m-%d").dt.year().cast(pl.Int32).alias("anio_corte"),
        pl.col("fecha_corte").str.to_date("%Y-%m-%d").dt.month().cast(pl.Int32).alias("mes_corte"),
    )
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




