"""Assemble the 9 Nov 2026 frozen-evaluation panel from archived public sources.

This changes no fitted model, scaler, threshold, or scoring rule. The original
source files and their hashes are in the top-level data_sealed_kdca_1109/;
the panel is written only under results/prospective_final/_ext/.
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import pandas as pd


BASE = Path(__file__).resolve().parent.parent
ROOT = BASE.parent
RAW = ROOT / "data_sealed_kdca_1109"
OUT = BASE / "results" / "prospective_final" / "_ext"
PRIOR = BASE / "results" / "prospective" / "_ext" / "data" / "weekly"
AGES = ["<1", "1-6", "7-12", "13-18", "19-49", "50-64", "65+"]

sys.path.insert(0, str(BASE / "src"))
from kdca_ili_convert import convert  # noqa: E402
import data_prep  # noqa: E402


def daily_weather() -> pd.DataFrame:
    rows = []
    for month in (10, 11):
        src = RAW / f"asos108_2026_{month:02d}.html"
        page = src.read_text(encoding="utf-8")
        table = page.split('<table class="table-col table-cal">', 1)[1].split("</table>", 1)[0]
        body = table.split("<tbody>", 1)[1].split("</tbody>", 1)[0]
        trs = re.findall(r"<tr[^>]*>(.*?)</tr>", body, re.S)
        assert len(trs) % 2 == 0
        for dates, values in zip(trs[::2], trs[1::2]):
            ds = re.findall(r"<td[^>]*>(.*?)</td>", dates, re.S)
            vs = re.findall(r"<td[^>]*>(.*?)</td>", values, re.S)
            assert len(ds) == len(vs) == 7
            for d, v in zip(ds, vs):
                label = html.unescape(re.sub(r"<[^>]+>", "", d))
                day = re.search(r"(\d+)일", label)
                if not day:
                    continue
                value = html.unescape(re.sub(r"<[^>]+>", "", v))
                hi = re.search(r"최고기온:([-\d.]+)", value)
                lo = re.search(r"최저기온:([-\d.]+)", value)
                rows.append({"date": pd.Timestamp(2026, month, int(day.group(1))),
                             "min_temp": float(lo.group(1)) if lo else float("nan"),
                             "max_temp": float(hi.group(1)) if hi else float("nan")})
    d = pd.DataFrame(rows).sort_values("date")
    assert d.date.is_unique
    old = pd.read_csv(BASE / "data" / "weather" / "asos108_daily_20251201_20261010.csv",
                      parse_dates=["date"])
    overlap = d.merge(old, on="date", suffixes=("_new", "_old"))
    assert len(overlap) == 10
    for col in ("min_temp", "max_temp"):
        assert (overlap[f"{col}_new"] == overlap[f"{col}_old"]).all()
    return d


def main() -> None:
    from build_weekly_kdca import weather

    kdca = convert(RAW / "raw_json")
    kdca = kdca[kdca.date >= pd.Timestamp("2026-08-31")]
    assert set(kdca.age_group) == set(AGES)
    flu = pd.read_csv(RAW / "flunet_full.csv", low_memory=False)
    flu = flu[flu.COUNTRY_CODE == "KOR"].copy()
    flu.to_csv(RAW / "flunet_kor_derived.csv", index=False)
    flu["ISO_WEEKSTARTDATE"] = pd.to_datetime(flu.ISO_WEEKSTARTDATE)
    total = flu.groupby("ISO_WEEKSTARTDATE")[["INF_ALL", "SPEC_PROCESSED_NB"]].sum(min_count=1)
    dr = (100 * total.INF_ALL / total.SPEC_PROCESSED_NB.where(total.SPEC_PROCESSED_NB > 0)).rename("detection_rate")
    weather_daily = daily_weather()
    weather_path = RAW / "asos108_daily_derived.csv"
    weather_daily.to_csv(weather_path, index=False)
    wx = weather(weather_path)

    weekly_dir = OUT / "data" / "weekly"
    weekly_dir.mkdir(parents=True, exist_ok=True)
    for age in AGES:
        development = pd.read_csv(BASE / "data" / "weekly" / f"kr_weekly_{age}.csv",
                                  parse_dates=["date"])
        opened = pd.read_csv(PRIOR / f"kr_weekly_{age}.csv", parse_dates=["date"])
        old = pd.concat([development, opened[opened.date > pd.Timestamp("2026-01-12")]],
                        ignore_index=True)
        new = kdca[kdca.age_group == age][["date", "ili"]].copy()
        d = old.merge(new, on="date", how="outer", suffixes=("", "_new"))
        use = d.date >= pd.Timestamp("2026-08-31")
        d.loc[use, "ili"] = d.loc[use, "ili_new"]
        d = d.drop(columns="ili_new").set_index("date").sort_index()
        for col in ("min_temp", "max_temp"):
            fresh = wx[col].reindex(d.index)
            d.loc[fresh.notna(), col] = fresh[fresh.notna()]
        fresh_dr = dr.reindex(d.index)
        recent = d.index >= pd.Timestamp("2026-08-31")
        d.loc[recent, "detection_rate"] = fresh_dr[recent]
        d = d.reset_index()[["date", "ili", "detection_rate", "min_temp", "max_temp"]]
        assert d.date.is_unique
        d.to_csv(weekly_dir / f"kr_weekly_{age}.csv", index=False)

    data_prep.BASE = OUT
    panel = data_prep.build_panel()
    assert set(panel.age_group) == set(AGES)
    ref = pd.read_csv(BASE / "data" / "panel" / "kr_weekly_panel.csv", parse_dates=["date"])
    keys = ["date", "age_group"]
    a = panel[panel.date <= pd.Timestamp("2026-01-12")].set_index(keys)
    b = ref[ref.date <= pd.Timestamp("2026-01-12")].set_index(keys)
    pd.testing.assert_frame_equal(a[b.columns], b, check_dtype=False, check_like=True)
    target = panel[(panel.date >= pd.Timestamp("2026-10-12")) & panel.valid]
    assert target.date.nunique() >= 1
    assert target.groupby("date").age_group.nunique().eq(7).all()
    out = OUT / "data" / "panel" / "kr_weekly_panel.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out, index=False)
    print("panel:", out)
    print("new complete target weeks:", ", ".join(target.date.dt.strftime("%Y-%m-%d").unique()))
    print("WHO FluNet latest KOR week:", flu.ISO_WEEKSTARTDATE.max().date())


if __name__ == "__main__":
    main()
