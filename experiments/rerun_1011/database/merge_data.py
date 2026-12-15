#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


AGE_ORDER = ["0세", "1-6세", "7-12세", "13-18세", "19-49세", "50-64세", "65세이상"]


def merge_and_sort_ds_0101(input_dir: Path, ds_id: str = "0101", output_path: Path | None = None) -> Path:
    prefix = f"gfid_etl_ds_{ds_id}"
    files = sorted(input_dir.glob(f"{prefix}*.csv"))
    if not files:
        raise FileNotFoundError(f"No files found: {input_dir}/{prefix}*.csv")

    dfs = []
    for fp in files:
        df = pd.read_csv(fp)

        # 컬럼명 통일(혹시 공백/대소문자 이슈가 있으면 대비)
        df.columns = [c.strip() for c in df.columns]

        required = ["연도", "주차", "연령대", "의사환자 분율"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{fp.name} missing columns: {missing}")

        # 타입 정리
        df["연도"] = pd.to_numeric(df["연도"], errors="coerce").astype("Int64")
        df["주차"] = pd.to_numeric(df["주차"], errors="coerce").astype("Int64")
        df["의사환자 분율"] = pd.to_numeric(df["의사환자 분율"], errors="coerce")

        # 연령대 정렬을 위한 categorical 지정
        df["연령대"] = pd.Categorical(df["연령대"], categories=AGE_ORDER, ordered=True)

        dfs.append(df[required])

    merged = pd.concat(dfs, ignore_index=True)

    # 결측/이상 행 제거(원하면 주석 처리 가능)
    merged = merged.dropna(subset=["연도", "주차", "연령대", "의사환자 분율"])

    # 시간 흐름 + 연령대 순서대로 정렬
    merged = merged.sort_values(["연도", "주차", "연령대"], kind="mergesort").reset_index(drop=True)

    # 중복 제거(같은 연도/주차/연령대가 여러 파일에 있을 경우 마지막 값 유지)
    merged = merged.drop_duplicates(subset=["연도", "주차", "연령대"], keep="last").reset_index(drop=True)

    if output_path is None:
        project_root = Path.cwd()          # 실행 위치 기준
        data_dir = project_root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        output_path = data_dir / f"ds_{ds_id}.csv"
    merged.to_csv(output_path, index=False, encoding="utf-8")

    print(f"✅ merged {len(files)} files -> {output_path}")
    print(f"   rows: {len(merged):,}, cols: {merged.shape[1]:,}")
    return output_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", required=True, help="Directory containing gfid_etl_ds_0101*.csv files")
    p.add_argument("--ds_id", default="0101")
    p.add_argument("--output", default=None, help="Output CSV path (default: <input_dir>/ds_<id>.csv)")
    args = p.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve() if args.output else None

    merge_and_sort_ds_0101(input_dir=input_dir, ds_id=args.ds_id, output_path=output_path)


if __name__ == "__main__":
    main()