"""
数字化发展对城市碳排放的双重效应：来自中国城市的证据
——实证分析主脚本

研究设计
--------
1. 读取多个城市级 Excel 宽表 → 清洗 → 构建 city-year 面板 (2011-2019)
2. 构造因变量：人均碳排放、碳排放强度
3. 构造核心自变量：数字化综合指数（PCA）
4. 双向固定效应回归（城市聚类稳健标准误）
5. 非线性检验（数字化平方项）
6. 机制检验（产业结构、发明专利、单位GDP用电）
7. 多模型比较（LR / Ridge / Lasso / SVR / RF / XGBoost）
8. 最优模型 SHAP 可解释分析
"""

import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression, Ridge, Lasso, RidgeCV, LassoCV
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

import statsmodels.api as sm
from linearmodels.panel import PanelOLS

# ---------- 全局设置 ----------
warnings.filterwarnings("ignore")
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# =========================================================
# 0. 路径设置
# =========================================================
BASE = Path(r"D:\文档\学习资料\2026能源经济\实证部分\data")
OUT = BASE / "city_panel_results"
OUT.mkdir(exist_ok=True, parents=True)

RAW_FILES = {
    "macro1": BASE / "data1.xlsx",
    "macro2": BASE / "data2.xlsx",
    "macro3": BASE / "data3.xlsx",
    "macro4": BASE / "data4.xlsx",
    "macro5": BASE / "data5.xlsx",
    "macro6": BASE / "data6.xlsx",
    "co2":    BASE / "1997-2019年290个中国城市碳排放清单.xlsx",
    "dfi":    BASE / "北京大学数字普惠金融指数（PKU-DFIIC）2011_2023.xlsx",
}

# =========================================================
# 1. 工具函数
# =========================================================

# --- 城市名称清洗 ---
# 策略：只去行政区划后缀，保留核心地名。
# "广州市" → "广州", "锡林郭勒盟" → "锡林郭勒", "甘孜藏族自治州" → "甘孜"
# 注意：必须先去长后缀再去短后缀，避免 "自治州" 先被 "州" 部分匹配。
_ADMIN_SUFFIXES = [
    "特别行政区",
    "哈萨克自治州",
    "蒙古自治州",
    "布依族苗族自治州",
    "苗族侗族自治州",
    "藏族羌族自治州",
    "壮族苗族自治州",
    "藏族自治州",
    "彝族自治州",
    "朝鲜族自治州",
    "傣族自治州",
    "傈僳族自治州",
    "白族自治州",
    "回族自治州",
    "土家族苗族自治州",
    "自治州",
    "地区",
    "盟",
    "市",
]
_SUFFIX_PATTERN = re.compile("(" + "|".join(_ADMIN_SUFFIXES) + ")$")


def normalize_city_name(x) -> str:
    """清洗城市名称：去空格、去行政区划后缀，返回统一短名。"""
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    # 去除末尾行政区划后缀（用正则一次匹配最长后缀）
    x = _SUFFIX_PATTERN.sub("", x)
    return x.strip()


def year_clean(col):
    """从列名中提取四位数年份。"""
    s = str(col)
    m = re.search(r"(19|20)\d{2}", s)
    return int(m.group()) if m else None


def safe_numeric(s):
    return pd.to_numeric(s, errors="coerce")


def winsorize_series(s, p=0.01):
    """对序列进行双侧缩尾处理。"""
    if s.notna().sum() < 10:
        return s
    low = s.quantile(p)
    high = s.quantile(1 - p)
    return s.clip(low, high)


# =========================================================
# 2. 读取宽表并转成长表
# =========================================================
def read_indicator_wide(fp: Path) -> pd.DataFrame:
    """
    读取 data1-data6 宽表文件。
    假定第一列为指标名称，第二列为城市名称，其余列为年份。
    """
    df = pd.read_excel(fp)
    cols = df.columns.tolist()

    # 识别指标列和城市列
    indicator_col = cols[0]
    city_col = cols[1]

    # 识别年份列
    value_cols = [c for c in cols if year_clean(c) is not None]
    if len(value_cols) == 0:
        raise ValueError(f"{fp.name} 未识别到年份列")

    df_long = df.melt(
        id_vars=[indicator_col, city_col],
        value_vars=value_cols,
        var_name="year_raw",
        value_name="value",
    )
    df_long = df_long.rename(columns={indicator_col: "indicator", city_col: "city_raw"})
    df_long["year"] = df_long["year_raw"].map(year_clean)
    df_long["city"] = df_long["city_raw"].map(normalize_city_name)
    df_long["value"] = safe_numeric(df_long["value"])

    return df_long[["indicator", "city", "year", "value"]]


def build_raw_panel() -> pd.DataFrame:
    """合并 data1-data6 并 pivot 为 city-year 面板。"""
    longs = []
    for k in ["macro1", "macro2", "macro3", "macro4", "macro5", "macro6"]:
        longs.append(read_indicator_wide(RAW_FILES[k]))
    raw = pd.concat(longs, ignore_index=True)

    # 检查重复：同一 indicator-city-year 多条记录时取均值
    panel = raw.pivot_table(
        index=["city", "year"],
        columns="indicator",
        values="value",
        aggfunc="mean",
    ).reset_index()

    panel.columns.name = None
    return panel


# =========================================================
# 3. 读取碳排放和数字普惠金融
# =========================================================
def _strip_province_prefix(name: str) -> str:
    """
    去除 CO2 数据中城市名的省份前缀。
    例: "云南昆明" → "昆明", "内蒙古包头" → "包头", "北京" → "北京"
    """
    _PROVINCE_PREFIXES = [
        "黑龙江", "内蒙古",  # 三字省份（必须放在前面）
        "北京", "天津", "上海", "重庆",  # 直辖市（无前缀，直接返回）
        "河北", "山西", "辽宁", "吉林", "江苏", "浙江", "安徽", "福建",
        "江西", "山东", "河南", "湖北", "湖南", "广东", "广西", "海南",
        "四川", "贵州", "云南", "西藏", "陕西", "甘肃", "青海", "宁夏",
        "新疆",
    ]
    _MUNICIPALITIES = {"北京", "天津", "上海", "重庆"}

    name = str(name).strip()
    # 直辖市不需要去前缀
    if name in _MUNICIPALITIES:
        return name
    for prov in _PROVINCE_PREFIXES:
        if name.startswith(prov) and len(name) > len(prov):
            return name[len(prov):]
    return name


def build_co2() -> pd.DataFrame:
    co2 = pd.read_excel(RAW_FILES["co2"], sheet_name="emission vector")

    # 自适应列名识别
    col_map = {}
    for c in co2.columns:
        cl = str(c).strip().lower()
        if cl in ("city", "城市"):
            col_map[c] = "city_raw"
        elif cl in ("year", "年份"):
            col_map[c] = "year"
        elif cl in ("emission", "碳排放", "co2"):
            col_map[c] = "co2_total"
    co2 = co2.rename(columns=col_map)

    # 先去省份前缀，再去行政区划后缀
    co2["city"] = (
        co2["city_raw"]
        .map(_strip_province_prefix)
        .map(normalize_city_name)
    )
    co2["year"] = safe_numeric(co2["year"]).astype("Int64")
    co2["co2_total"] = safe_numeric(co2["co2_total"])
    return co2[["city", "year", "co2_total"]]


def build_dfi() -> pd.DataFrame:
    dfi = pd.read_excel(RAW_FILES["dfi"], sheet_name="Prefecture_Level_Cities")
    dfi["city"] = dfi["pref_name_year18"].map(normalize_city_name)
    dfi = dfi[["year", "city", "index_aggregate"]].copy()
    dfi = dfi.rename(columns={"index_aggregate": "pku_dfi"})
    dfi["year"] = safe_numeric(dfi["year"]).astype("Int64")
    return dfi


# =========================================================
# 4. 构造主面板
# =========================================================
def construct_panel() -> pd.DataFrame:
    panel = build_raw_panel()
    co2 = build_co2()
    dfi = build_dfi()

    panel = panel.merge(co2, on=["city", "year"], how="left")
    panel = panel.merge(dfi, on=["city", "year"], how="left")

    # 限制到 2011-2019（碳排放与 PKU-DFI 共同覆盖期间）
    panel = panel[(panel["year"] >= 2011) & (panel["year"] <= 2019)].copy()

    # ---------- 变量重命名 ----------
    rename_map = {
        "GDP(亿元)":                        "gdp",
        "人均GDP(元)":                       "gdp_pc_raw",
        "第二产业占GDP的比重(%)":             "share_secondary",
        "第三产业占GDP的比重(%)":             "share_tertiary",
        "固定资产投资(不含农户)(万元)":        "fixed_asset_investment",
        "外商直接投资额(万美元)":              "fdi_usd_10k",
        "地方一般公共预算收入(亿元)":          "fiscal_revenue",
        "发明专利授权量(项)":                  "patent",
        "全社会用电量(万千瓦时)":              "electricity_10k_kwh",
        "电信业务总量(万元)":                  "telecom_volume",
        "电信业务收入(万元)":                  "telecom_revenue",
        "移动电话用户数(万户)":                "mobile_users_10k",
        "互联网宽带接入用户数(万户)":          "broadband_users_10k",
        "国际互联网用户数(户)":                "intl_internet_users",
    }
    for raw_name, std_name in rename_map.items():
        if raw_name in panel.columns:
            panel[std_name] = safe_numeric(panel[raw_name])

    # ---------- 人口变量 ----------
    # 优先级：市区人口数 → 城区人口数 → 常住人口数
    pop_candidates = ["市区人口数(万人)", "城区人口数(万人)", "常住人口数(万人)"]
    panel["population_10k"] = np.nan
    for c in pop_candidates:
        if c in panel.columns:
            panel["population_10k"] = panel["population_10k"].fillna(
                safe_numeric(panel[c])
            )

    # 组内插值填补人口缺失
    panel = panel.sort_values(["city", "year"])
    panel["population_10k"] = (
        panel.groupby("city")["population_10k"]
        .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
    )
    panel["population"] = panel["population_10k"] * 10000

    # ---------- 因变量 ----------
    panel["co2_pc"] = np.where(
        panel["population"] > 0,
        panel["co2_total"] * 1e6 / panel["population"],   # 吨/人
        np.nan,
    )
    panel["co2_intensity"] = np.where(
        panel["gdp"] > 0,
        panel["co2_total"] / panel["gdp"],                  # 万吨/亿元
        np.nan,
    )

    panel["ln_co2_total"]     = np.log(panel["co2_total"].clip(lower=1e-9))
    panel["ln_co2_pc"]        = np.log(pd.to_numeric(panel["co2_pc"], errors="coerce").clip(lower=1e-9))
    panel["ln_co2_intensity"] = np.log(pd.to_numeric(panel["co2_intensity"], errors="coerce").clip(lower=1e-9))

    # ---------- 控制变量 ----------
    panel["ln_gdp_pc"] = np.log(
        (panel["gdp"] * 1e8 / panel["population"]).clip(lower=1e-9)
    )
    panel["ln_population"] = np.log(panel["population"].clip(lower=1e-9))
    panel["ln_fixed_asset_investment"] = np.log(
        panel["fixed_asset_investment"].clip(lower=1e-9)
    )
    panel["ln_fdi"] = np.log(
        (panel["fdi_usd_10k"] * 1e4).clip(lower=1e-9)
    )
    panel["ln_patent"] = np.log(panel["patent"].clip(lower=1e-9))

    # ---------- 机制变量 ----------
    panel["tertiary_share"] = panel["share_tertiary"]
    panel["electricity_per_gdp"] = np.where(
        panel["gdp"] > 0,
        panel["electricity_10k_kwh"] / panel["gdp"],
        np.nan,
    )

    # ---------- 控制变量缺失值插补 ----------
    # 策略：先按城市线性插值/外推，再用年度中位数填充（避免因个别缺失丢失大量样本）
    impute_cols = [
        "ln_gdp_pc", "ln_population", "share_secondary", "share_tertiary",
        "ln_fixed_asset_investment", "ln_fdi", "fiscal_revenue", "ln_patent",
        "tertiary_share", "electricity_per_gdp",
    ]
    for col in impute_cols:
        if col not in panel.columns:
            continue
        # 城市组内线性插值
        panel[col] = (
            panel.groupby("city")[col]
            .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
        )
        # 年度中位数填充（组内插值仍无法覆盖的城市）
        panel[col] = panel[col].fillna(
            panel.groupby("year")[col].transform("median")
        )

    # ---------- Winsorize ----------
    winsorize_cols = [
        "co2_total", "co2_pc", "co2_intensity",
        "ln_co2_total", "ln_co2_pc", "ln_co2_intensity",
        "ln_gdp_pc", "ln_population", "share_secondary", "share_tertiary",
        "ln_fixed_asset_investment", "ln_fdi", "fiscal_revenue",
        "ln_patent", "electricity_per_gdp",
    ]
    for col in winsorize_cols:
        if col in panel.columns:
            panel[col] = winsorize_series(panel[col])

    return panel


# =========================================================
# 5. 数字化指数：标准化 + PCA（第一主成分）
# =========================================================
def add_digital_index(panel: pd.DataFrame) -> pd.DataFrame:
    digital_vars = [
        "telecom_volume",
        "telecom_revenue",
        "broadband_users_10k",
        "mobile_users_10k",
        "intl_internet_users",
        "pku_dfi",
    ]
    use_vars = [c for c in digital_vars if c in panel.columns]
    if len(use_vars) == 0:
        raise ValueError("没有可用的数字化子指标，无法构造 digital_index")

    # 剔除缺失率过高的指标（>50%），无法有效参与 PCA
    drop_threshold = 0.5
    keep_vars = []
    for c in use_vars:
        miss_rate = panel[c].isna().mean()
        if miss_rate > drop_threshold:
            print(f"[PCA] 剔除 {c}（缺失率 {miss_rate:.1%} > {drop_threshold:.0%}）")
        else:
            keep_vars.append(c)
    use_vars = keep_vars

    if len(use_vars) < 2:
        raise ValueError(f"有效数字化子指标不足 2 个，无法进行 PCA: {use_vars}")

    X = panel[use_vars].copy()

    # 缺失填补：按城市线性插值 → 年度中位数 → 全样本中位数 → 0
    for c in use_vars:
        X[c] = (
            X.groupby(panel["city"])[c]
            .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
        )
        year_median = X.groupby(panel["year"])[c].transform("median")
        X[c] = X[c].fillna(year_median)
        X[c] = X[c].fillna(X[c].median())
    # 最终兜底：如果经过三层填补仍有 NaN（极端情况），用 0 填充
    remaining_na = X.isna().sum().sum()
    if remaining_na > 0:
        print(f"[PCA] 三层插补后仍有 {remaining_na} 个 NaN，用 0 兜底填充")
        X = X.fillna(0)

    # 标准化
    scaler = StandardScaler()
    X_std = pd.DataFrame(
        scaler.fit_transform(X), columns=use_vars, index=panel.index
    )

    # PCA：提取第一主成分
    pca = PCA(n_components=1, random_state=RANDOM_STATE)
    panel["digital_index"] = pca.fit_transform(X_std).ravel()

    # 统一方向：保证数字化越高→指数越高
    if panel["digital_index"].corr(X_std.mean(axis=1)) < 0:
        panel["digital_index"] = -panel["digital_index"]

    # 输出 PCA 载荷
    loadings = pd.DataFrame({
        "variable": use_vars,
        "loading": pca.components_[0],
        "explained_var_ratio": pca.explained_variance_ratio_[0],
    })
    loadings.to_csv(OUT / "digital_index_pca_loadings.csv", index=False)
    print(f"[PCA] 第一主成分解释方差比: {pca.explained_variance_ratio_[0]:.4f}")
    print(f"[PCA] 载荷:\n{loadings.to_string(index=False)}")

    return panel


# =========================================================
# 6. 导出基础表
# =========================================================
def export_basic_tables(panel: pd.DataFrame):
    # 缺失率
    missing = panel.isna().mean().sort_values(ascending=False).rename("missing_rate")
    missing.to_csv(OUT / "missing_rate.csv")

    # 描述性统计
    desc_vars = [
        "co2_total", "co2_pc", "co2_intensity",
        "ln_co2_total", "ln_co2_pc", "ln_co2_intensity",
        "digital_index", "ln_gdp_pc", "ln_population",
        "share_secondary", "share_tertiary", "ln_fixed_asset_investment",
        "ln_fdi", "fiscal_revenue", "ln_patent", "electricity_per_gdp",
    ]
    desc_vars = [c for c in desc_vars if c in panel.columns]
    panel[desc_vars].describe().T.to_csv(OUT / "descriptive_statistics.csv")
    panel[desc_vars].corr().to_csv(OUT / "correlation_matrix.csv")

    # 面板结构信息
    n_cities = panel["city"].nunique()
    n_years = panel["year"].nunique()
    print(f"[面板] 城市数: {n_cities}, 年份数: {n_years}, 总观测: {len(panel)}")


def export_variable_description():
    rows = [
        ["co2_total",     "城市碳排放总量（万吨）",       "CEADs 城市碳排放清单"],
        ["co2_pc",        "人均碳排放（吨/人）",          "co2_total × 1e6 / population"],
        ["co2_intensity", "碳排放强度（万吨/亿元）",      "co2_total / GDP"],
        ["digital_index", "数字化综合指数",               "电信业务总量/收入、宽带用户、移动电话用户、国际互联网用户、PKU-DFI 标准化后 PCA 第一主成分"],
        ["ln_gdp_pc",     "人均GDP对数",                  "GDP×1e8 / population"],
        ["ln_population", "人口对数",                     "优先: 市区人口→城区人口→常住人口"],
        ["share_secondary", "第二产业占比(%)",             "第二产业占GDP的比重"],
        ["share_tertiary",  "第三产业占比(%)",             "第三产业占GDP的比重"],
        ["ln_fixed_asset_investment", "固定资产投资对数",  "固定资产投资(不含农户)"],
        ["ln_fdi",        "FDI对数",                      "外商直接投资额×1e4"],
        ["fiscal_revenue","一般公共预算收入（亿元）",      "地方一般公共预算收入"],
        ["tertiary_share","产业结构（机制变量）",          "= share_tertiary"],
        ["ln_patent",     "发明专利授权量对数（机制变量）","发明专利授权量"],
        ["electricity_per_gdp", "单位GDP用电量（机制变量）","全社会用电量 / GDP"],
    ]
    pd.DataFrame(rows, columns=["variable", "description", "construction"]).to_csv(
        OUT / "variable_description.csv", index=False, encoding="utf-8-sig"
    )


# =========================================================
# 7. 面板回归
# =========================================================
def prepare_panel_data(df, cols):
    """准备面板数据：选取列、去缺失、设多重索引。"""
    use = df[cols + ["city", "year"]].dropna().copy()
    use["city"] = use["city"].astype("category")
    use = use.set_index(["city", "year"]).sort_index()
    return use


def run_fe(df, y, xvars):
    """
    双向固定效应回归，标准误按城市聚类。
    entity_effects = 城市固定效应
    time_effects   = 年份固定效应
    cov_type='clustered', cluster_entity=True = 城市层面聚类稳健标准误
    """
    cols = [y] + xvars
    dat = prepare_panel_data(df, cols)

    if len(dat) < 30:
        print(f"[回归] {y} ~ {xvars[:2]}... 样本量不足 ({len(dat)})，跳过")
        return None

    exog = sm.add_constant(dat[xvars])
    mod = PanelOLS(
        dat[y], exog,
        entity_effects=True,
        time_effects=True,
        drop_absorbed=True,
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    return res


def fe_to_table(res, model_name):
    """将回归结果转为 DataFrame 便于输出。"""
    if res is None:
        return pd.DataFrame({"model": [model_name], "note": ["insufficient observations"]})

    tab = pd.DataFrame({
        "variable":  res.params.index,
        "coef":      res.params.values,
        "std_err":   res.std_errors.values,
        "t_stat":    res.tstats.values,
        "p_value":   res.pvalues.values,
    })
    tab["stars"] = tab["p_value"].apply(
        lambda p: "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else ""))
    )
    tab["model"] = model_name
    tab["nobs"] = res.nobs
    tab["r2_within"] = res.rsquared_within
    tab["r2_between"] = res.rsquared_between
    tab["r2_overall"] = res.rsquared_overall
    return tab


# =========================================================
# 8. 回归分析
# =========================================================
def run_regressions(panel: pd.DataFrame):
    controls = [
        "ln_gdp_pc", "ln_population", "share_secondary", "share_tertiary",
        "ln_fixed_asset_investment", "ln_fdi", "fiscal_revenue",
    ]
    controls = [c for c in controls if c in panel.columns]

    all_tables = []

    # --- 8.1 基准 FE ---
    print("\n" + "=" * 60)
    print("[1] 基准双向固定效应回归: ln_co2_pc ~ digital_index + controls")
    res_baseline = run_fe(panel, "ln_co2_pc", ["digital_index"] + controls)
    tab_bl = fe_to_table(res_baseline, "baseline_fe")
    tab_bl.to_csv(OUT / "baseline_fe_regression.csv", index=False)
    all_tables.append(tab_bl)
    if res_baseline is not None:
        print(res_baseline.summary)

    # --- 8.2 非线性检验 ---
    print("\n" + "=" * 60)
    print("[2] 非线性检验: ln_co2_pc ~ digital_index + digital_index² + controls")
    panel_nl = panel.copy()
    panel_nl["digital_index_sq"] = panel_nl["digital_index"] ** 2
    res_quad = run_fe(
        panel_nl, "ln_co2_pc",
        ["digital_index", "digital_index_sq"] + controls,
    )
    tab_nl = fe_to_table(res_quad, "nonlinear_fe")
    tab_nl.to_csv(OUT / "nonlinear_fe_regression.csv", index=False)
    all_tables.append(tab_nl)
    if res_quad is not None:
        print(res_quad.summary)

    # --- 8.3 机制检验 ---
    print("\n" + "=" * 60)
    print("[3] 机制检验")
    mechanism_tables = []
    mechanism_vars = {
        "tertiary_share":      "产业结构",
        "ln_patent":           "技术创新",
        "electricity_per_gdp": "能源效率",
    }
    for mech_var, mech_label in mechanism_vars.items():
        if mech_var not in panel.columns:
            continue
        print(f"    {mech_label}: {mech_var} ~ digital_index + controls")
        res_m = run_fe(panel, mech_var, ["digital_index"] + controls)
        tab_m = fe_to_table(res_m, f"mechanism_{mech_var}")
        mechanism_tables.append(tab_m)
        if res_m is not None:
            print(res_m.summary)

    if mechanism_tables:
        pd.concat(mechanism_tables, ignore_index=True).to_csv(
            OUT / "mechanism_regressions.csv", index=False
        )
        all_tables.extend(mechanism_tables)

    # --- 汇总表 ---
    if all_tables:
        pd.concat(all_tables, ignore_index=True).to_csv(
            OUT / "all_regressions_combined.csv", index=False
        )


# =========================================================
# 9. 机器学习多模型比较 + SHAP
# =========================================================
def ml_compare(panel: pd.DataFrame):
    y_col = "ln_co2_pc"
    features = [
        "digital_index", "ln_gdp_pc", "ln_population", "share_secondary",
        "share_tertiary", "ln_fixed_asset_investment", "ln_fdi",
        "fiscal_revenue", "ln_patent",
    ]
    features = [c for c in features if c in panel.columns]

    dat = panel[[y_col] + features].dropna().copy()
    if len(dat) < 50:
        print("[ML] 有效样本不足 50，跳过机器学习部分")
        return

    X = dat[features].values
    y = dat[y_col].values
    feature_names = features

    print(f"\n[ML] 有效样本: {len(dat)}, 特征数: {len(features)}")

    # ---------- 定义模型 ----------
    # SVR 需要标准化，用 Pipeline 包裹
    models = {
        "LinearRegression": LinearRegression(),
        "Ridge":  Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 20)))]),
        "Lasso":  Pipeline([("scaler", StandardScaler()), ("lasso", LassoCV(cv=5, random_state=RANDOM_STATE, max_iter=10000))]),
        "SVR":    Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf", C=1.0, epsilon=0.1))]),
        "RandomForest": RandomForestRegressor(
            n_estimators=400, max_depth=None, min_samples_leaf=3,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }

    # XGBoost（若已安装）
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(
            n_estimators=500, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, objective="reg:squarederror",
            verbosity=0,
        )
    except ImportError:
        print("[ML] xgboost 未安装，跳过 XGBoost")

    # ---------- 5 折交叉验证 ----------
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    fitted_models = {}

    for name, model in models.items():
        # R² (cross_val_score 默认 scoring='r2' for regressors)
        cv_r2 = cross_val_score(model, X, y, cv=kf, scoring="r2")
        cv_neg_mse = cross_val_score(model, X, y, cv=kf, scoring="neg_mean_squared_error")
        cv_neg_mae = cross_val_score(model, X, y, cv=kf, scoring="neg_mean_absolute_error")

        r2_mean = cv_r2.mean()
        rmse_mean = np.sqrt(-cv_neg_mse.mean())
        mae_mean = -cv_neg_mae.mean()

        rows.append({
            "model": name,
            "R2_mean": round(r2_mean, 4),
            "R2_std":  round(cv_r2.std(), 4),
            "RMSE":    round(rmse_mean, 4),
            "MAE":     round(mae_mean, 4),
        })

        # 在全量数据上 fit，用于后续 SHAP
        model.fit(X, y)
        fitted_models[name] = model

        print(f"  {name:20s}  R²={r2_mean:.4f}±{cv_r2.std():.4f}  RMSE={rmse_mean:.4f}  MAE={mae_mean:.4f}")

    result = (
        pd.DataFrame(rows)
        .sort_values(["R2_mean", "RMSE", "MAE"], ascending=[False, True, True])
        .reset_index(drop=True)
    )
    result.to_csv(OUT / "ml_model_comparison.csv", index=False)

    # ---------- 最优模型 ----------
    best_name = result.loc[0, "model"]
    best_model = fitted_models[best_name]
    print(f"\n[ML] 最优模型: {best_name}  (5-fold CV R²={result.loc[0, 'R2_mean']:.4f})")

    with open(OUT / "best_model_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"Best model: {best_name}\n\n")
        f.write(result.to_string(index=False))

    # ---------- 特征重要性 ----------
    _export_feature_importance(best_model, best_name, feature_names, X)

    # ---------- SHAP ----------
    _export_shap(best_model, best_name, X, feature_names)


def _export_feature_importance(model, model_name, feature_names, X):
    """导出特征重要性（tree-based 用 feature_importances_，线性用 |coef|）。"""
    # 获取底层估计器（Pipeline 情况）
    estimator = model[-1] if hasattr(model, "__getitem__") else model

    if hasattr(estimator, "feature_importances_"):
        imp = pd.Series(estimator.feature_importances_, index=feature_names)
    elif hasattr(estimator, "coef_"):
        imp = pd.Series(np.abs(np.ravel(estimator.coef_)), index=feature_names)
    else:
        print("[特征重要性] 最优模型不支持特征重要性输出")
        return

    imp = imp.sort_values(ascending=False)
    imp.rename("importance").to_csv(OUT / "feature_importance.csv")

    plt.figure(figsize=(8, 5))
    imp.sort_values().plot(kind="barh", color="#2196F3")
    plt.title(f"Feature Importance: {model_name}")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=300)
    plt.close()
    print(f"[特征重要性] 已保存 feature_importance.png")


def _export_shap(model, model_name, X, feature_names):
    """对最优模型进行 SHAP 可解释分析。"""
    try:
        import shap
    except ImportError:
        print("[SHAP] shap 未安装，跳过。请运行: pip install shap")
        return

    print("[SHAP] 正在计算 SHAP 值...")

    X_df = pd.DataFrame(X, columns=feature_names)

    # 获取底层估计器
    estimator = model[-1] if hasattr(model, "__getitem__") else model

    # 如果是 Pipeline 且有 scaler，需要先 transform
    if hasattr(model, "named_steps") and "scaler" in model.named_steps:
        X_transformed = pd.DataFrame(
            model.named_steps["scaler"].transform(X_df),
            columns=feature_names,
        )
    else:
        X_transformed = X_df

    # 选择合适的 Explainer
    try:
        if hasattr(estimator, "feature_importances_"):
            # tree-based
            explainer = shap.TreeExplainer(estimator)
            shap_values = explainer(X_transformed)
        else:
            # 线性 / SVR → KernelExplainer (用子样本加速)
            bg = shap.sample(X_transformed, min(100, len(X_transformed)))
            explainer = shap.KernelExplainer(estimator.predict, bg)
            shap_values = explainer(X_transformed.iloc[:200])
            X_df = X_df.iloc[:200]

        # SHAP Summary Plot
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_df, show=False)
        plt.tight_layout()
        plt.savefig(OUT / "shap_summary.png", dpi=300, bbox_inches="tight")
        plt.close()
        print("[SHAP] 已保存 shap_summary.png")

        # SHAP Bar Plot
        plt.figure(figsize=(10, 6))
        shap.plots.bar(shap_values, show=False)
        plt.tight_layout()
        plt.savefig(OUT / "shap_bar.png", dpi=300, bbox_inches="tight")
        plt.close()
        print("[SHAP] 已保存 shap_bar.png")

        # digital_index dependence plot
        if "digital_index" in feature_names:
            idx = feature_names.index("digital_index")
            plt.figure(figsize=(8, 5))
            shap.plots.scatter(shap_values[:, idx], show=False)
            plt.tight_layout()
            plt.savefig(
                OUT / "shap_dependence_digital_index.png",
                dpi=300, bbox_inches="tight",
            )
            plt.close()
            print("[SHAP] 已保存 shap_dependence_digital_index.png")

    except Exception as e:
        print(f"[SHAP] 计算出错: {e}")


# =========================================================
# 10. 主程序
# =========================================================
def main():
    print("=" * 60)
    print("数字化发展对城市碳排放的双重效应 — 实证分析")
    print("=" * 60)

    # Step 1: 构建面板
    print("\n[Step 1] 构建 city-year 面板...")
    panel = construct_panel()
    panel = add_digital_index(panel)

    # Step 2: 导出基础表
    print("\n[Step 2] 导出描述性统计与变量说明...")
    export_variable_description()
    export_basic_tables(panel)
    panel.to_csv(OUT / "cleaned_city_panel_2011_2019.csv", index=False, encoding="utf-8-sig")

    # Step 3: 面板回归
    print("\n[Step 3] 面板回归分析...")
    run_regressions(panel)

    # Step 4: 机器学习比较 + SHAP
    print("\n[Step 4] 机器学习多模型比较...")
    ml_compare(panel)

    print("\n" + "=" * 60)
    print(f"全部完成。结果保存至: {OUT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
