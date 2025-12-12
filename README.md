# 评分卡开发 Pipeline

这是一个从**宽表建模数据**出发，自动完成工业级评分卡（scorecard）开发并输出 Excel 报表的 pipeline。
输出报表的 sheet 结构/字段顺序会对齐你提供的模板 Excel（由 `template_path` 指定）。

## 功能概览

1. **数据读取与标签清洗**
   - 读取宽表 Excel（`config.json -> data_path`）
   - 过滤灰账户等不参与建模的样本（`exclude_target_values`）
   - 将坏样本映射为 1、好样本映射为 0（`bad_target_values`）

2. **EDA（可选）**
   - 生成基础探索性分析 Excel（默认 `output/eda_report.xlsx`）
   - 生成 EDA 图表（默认 `output/eda_figures/`），包含标签分布、类别坏样本率、Top 相关性、坏样本率时间趋势等

3. **时间切分 train / valid / oot**
   - 以 `date_col` 最大日期往前 `oot_days` 作为 OOT 截止
   - 建模样本再按时间分位 `train_time_quantile` 切 train/valid

4. **粗 IV 筛选**
   - 对数值变量做分位粗分箱计算 IV
   - 保留 IV > `iv_threshold` 的变量

5. **分箱 + WOE/IV**
   - 支持多种分箱方法（全局统一）：
     - `chi2`：卡方分箱（默认）
     - `equal_width`：等宽分箱
     - `equal_freq` / `quantile`：等频/等高分箱
     - `tree`：决策树监督分箱
   - 计算每箱 WOE 与分段 IV

6. **变量筛选**
   - 先按相关性阈值 `corr_threshold` 去共线
   - 再做基于 p 值的 stepwise（`stepwise_include_p/exclude_p/max_feats`）

7. **逻辑回归建模**
   - 使用 `statsmodels.Logit` 拟合入模 WOE 特征
   - 同一个模型同时用于输出统计量（AIC/BIC/p 值）和预测坏样本概率

8. **PDO 打分与验证**
   - 按 `pdo/base_score/base_odds_good_bad` 将 logit 映射到分数
   - 输出 KS 曲线、分群表、PSI、分数分布等
   - 额外生成评估表：`performance`（AUC/KS/坏样本率）、`cuts_*`（分数阈值表）、`psi_train_to_*`

9. **报表导出**
   - 输出 `output_path` 指定的 Excel
   - 数值统一保留 2 位小数并强制显示 `0.00`
   - 如果 `save_plots=true`，会在 `plot_dir`（默认 `output/figures`）下保存 ROC/AUC、KS、分数分布、Lift 图

## 项目结构

```
.
├─ run_pipeline.py              # 命令行入口
├─ config.example.json          # 示例配置
└─ scorecard_pipeline/
   ├─ data.py                   # 数据读取/标签清洗
   ├─ eda.py                    # EDA 报表与图表
   ├─ split.py                  # 时间切分
   ├─ binning.py                # IV 计算与分箱方法
   ├─ woe.py                    # WOE/IV 表与 WOE 转换
   ├─ selection.py              # 去共线 + stepwise + VIF
   ├─ model.py                  # statsmodels Logit
   ├─ scoring.py                # PDO 打分
   ├─ metrics.py                # KS/AUC/PSI/阈值/分群等指标
   ├─ plots.py                  # ROC/KS/分数分布/Lift 图
   ├─ report.py                 # 各 sheet 构建与导出
   └─ pipeline.py               # 串起全流程
```


## 环境与依赖

建议 Python 3.10+，主要依赖：
`pandas`, `numpy`, `openpyxl`, `statsmodels`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`  
其中 `scikit-learn` 仅用于决策树分箱与指标计算；逻辑回归建模与预测由 `statsmodels` 完成。  
`matplotlib/seaborn` 用于保存评估图（可通过 `save_plots=false` 关闭）。

安装示例：
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## 使用方法

1. 复制示例配置并填写真实路径：
```bash
cp config.example.json config.json
```
2. 修改 `config.json` 中的 `data_path/template_path/output_path` 等参数。
3. 运行 pipeline：
```bash
python run_pipeline.py --config config.json
```
也可以：
```bash
python -m scorecard_pipeline --config config.json
# 或（安装后）：
scorecard-pipeline --config config.json
```

## 配置说明（节选）

- `data_path`：宽表 Excel 路径
- `template_path`：报表模板 Excel 路径
- `target_col`：原始标签列名
- `exclude_target_values`：需要剔除的标签值（如灰账户）
- `bad_target_values`：映射为坏样本(1)的标签值
- `date_col` / `oot_days` / `train_time_quantile`：时间切分策略

**分箱相关**
- `binning_method`：`chi2` / `equal_width` / `equal_freq` / `tree`
- `chi_init_bins`：卡方分箱初始分位箱数
- `chi_max_bins`：最终最大箱数（也用于等宽/等频/树）
- `chi_min_bin_pct`：最小箱占比
- `tree_min_samples_leaf_pct`：树分箱最小叶子占比

**模型策略**
- `regularization`：`none` / `l1` / `l2`（对 Logit 做正则化拟合）
- `reg_alpha`：正则强度（>0 时生效）
- `coef_sign_constraints`：系数符号约束字典 `{特征_woe: 1/-1}`，不满足符号的特征会被自动剔除后重拟合  
  说明：  
  - 只对字典中列出的 WOE 特征生效；`1` 表示该特征系数必须为正，`-1` 表示必须为负（`const` 截距不受约束）。  
  - 示例：`"coef_sign_constraints": {"feature_a_woe": 1, "feature_b_woe": -1}`；如果只想约束为正，就只写需要为正的特征（值填 `1`）。
- `max_sign_iter`：符号约束最多迭代次数

**评估与图表**
- `save_plots`：是否保存评估图（默认 true）
- `plot_dir`：图表输出目录（默认 `output/figures`）
- KS/Lift 等图表使用预测概率的 decile 分箱，decile 从 0 开始（0=最高风险）
- `suppress_warnings`：是否屏蔽运行过程中的 warning（默认 true）
- `use_color`：终端输出是否使用彩色进度条与图标（默认 true；可设置环境变量 `NO_COLOR=1` 全局关闭）

**EDA**
- `run_eda`：是否在建模前运行 EDA（默认 true）
- `eda_output_path`：EDA Excel 输出路径（默认 `output/eda_report.xlsx`）
- `eda_plot_dir`：EDA 图表输出目录（默认 `output/eda_figures`）
- `eda_top_n_corr`：Top-N 数值特征与 target 相关性输出数量
- `eda_max_categories`：类别变量最多展示的类别数（按样本数排序）
- `eda_time_freq`：时间趋势聚合粒度（pandas 频率字符串，如 `M`/`W`/`Q`）

## 输出报表 sheet

- `Basic`：模型基本统计（AIC/BIC/LL/坏样本率/分箱方法等）
- `Summary`：入模变量系数与描述统计
- `model_Score_Card`：每变量分箱 WOE/得分/PSI 明细
- `IV`：入模变量 IV 汇总
- `Corr`：入模 WOE 变量相关矩阵
- `Vif`：入模变量 VIF
- `train` / `test`：KS 曲线原始数据
- `score_grp`：分数分组表现、LIFT、PSI
- `Normal_distribut_train` / `Normal_distribut_test`：分数分布及正态拟合

**额外评估 sheet**
- `performance`：train/valid/oot 的 `auc/ks/bad_rate`
- `cuts_train` / `cuts_valid` / `cuts_oot`：分数阈值表（与 notebook 一致）
- `psi_train_to_valid` / `psi_train_to_oot`：分数 PSI（train vs valid/oot）
