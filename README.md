# 《哈姆奈特》IMDb 英文用户影评主题建模与情感分析

# Topic Modeling and Sentiment Analysis of English IMDb Reviews of *Hamnet*

> 语料：赵婷执导《哈姆奈特》(Hamnet, IMDb `tt14905854`) 英文用户影评；仅用户影评，不含媒体/影评人评论。  
> Corpus: English IMDb user reviews only (no press or critic reviews).

**在线展示 / Live showcase**：[https://suki4700.github.io/BERTopic_IMDb_Hamnet/](https://suki4700.github.io/BERTopic_IMDb_Hamnet/)  
**代码仓库 / Repository**：[https://github.com/suki4700/BERTopic_IMDb_Hamnet](https://github.com/suki4700/BERTopic_IMDb_Hamnet)

## 一、项目简介 / Overview

先用 **VADER** 按作者官方指导切句判定文本情感，再用 **BERTopic** (Grootendorst, 2022) 对全语料提取主题并制作主题-情感交叉表（cross-tabulation），考察观众讨论的核心议题、情感取向与读者反馈的关系。 / Sentiment is assigned before topic modeling with **VADER** (sentence-level, following the author's guidance); topics are then extracted for the whole corpus and cross-tabulated with sentiment strata (not modeled separately per sentiment group).

影片改编自 Maggie O'Farrell 同名小说，以莎士比亚之子 Hamnet 夭折与《哈姆雷特》的创作缘起为叙事核心；由中国导演赵婷（Chloé Zhao，曾凭《无依之地》获第 93 届奥斯卡最佳导演）执导，获第 83 届金球奖最佳剧情片、第 98 届奥斯卡最佳女主角（Jessie Buckley）等荣誉。

**研究问题 / Research questions**：① 影评聚为哪些可解释主题？② 各主题情感分布有何差异？③ `-1` 离群文档是否存在系统性偏差？

---

## 二、数据与方法 / Data and Method

### 2.1 语料与情感标签 / Corpus and sentiment labels

> 本节及第三节中的统计数字为**本次运行快照**，脚本本身不写死这些数值；更换语料或调整参数后应以新运行结果为准。

- 原始抓取 934 条，经 `id` 去重与英文筛选后仍保留 **934 条**（其中 42 条无星级）；去重、非英文与短文本过滤未额外剔除样本。时间 2025-09-07 至 2026-12-23，有星评论 892 条平均星级 **7.47 / 10**，累计赞成票 10,289、反对票 6,500。
- **主情感标签**：`compound` 是 VADER 的归一化综合情感分（−1 至 +1）：情感词典给出词级 valence，经否定、程度副词、大写与标点规则调整后对一句求和，再以 `sum_s / sqrt(sum_s² + 15)` 归一化（vaderSentiment 源码 `normalize(score, alpha=15)`；Hutto & Gilbert, 2014）。按作者 Usage 示例用 NLTK `sent_tokenize()` 切句、逐句计算 `compound` 后取整篇均值 `vader_compound = (1 / m) Σ compound(sᵢ)`（m 为切句数，sᵢ 为第 i 句），再按官方 README 归纳的文献常用阈值 ±0.05 分为三档并完整报告分布：
  - `Positive (≥ +0.05)` **636 条（68.1%）** · `Neutral (−0.05, +0.05)` **145 条（15.5%）** · `Negative (≤ −0.05)` **153 条（16.4%）**
- **星级对照列** `star_sentiment`：`1–3` 115 条、`4–7` 210 条、`8–10` 567 条、`Unrated` 42 条；不参与主题-情感交叉表，仅作对照（见 §2.4）。二者均为弱监督代理，不等同于人工标注（Borgholt et al., 2015）。
- **两阶段文本处理**：VADER 打分基于去重与英文筛选后的原始 `doc`；嵌入输入仅去 HTML/URL/emoji，**不分词、不删停用词**，保留 not / but / however 等线索；聚类完成后才用 [userdict.txt](userdict.txt) 保护专名、按词边界切分、移除 337 个停用词（当前环境下 sklearn 314 + [stopwords.txt](stopwords.txt) 23，运行时以脚本打印为准），提取 1–2 gram 供 c-TF-IDF 排序。两个 txt 独立维护。

### 2.2 关键参数 / Hyperparameters

| 模块              | 取值                                                                               | 作用                                                |
| --------------- | -------------------------------------------------------------------------------- | ------------------------------------------------- |
| Embedding       | `all-MiniLM-L6-v2` (384 维)                                                       | 文档向量，缓存 `data/embeddings.npy` (934 × 384)         |
| Sentiment       | `nltk.sent_tokenize` + VADER 句级 `compound` 均值 ±0.05                              | 文本情感主标签；星级作对照                                     |
| UMAP            | `n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=42` | 降维；固定种子保证可复现                                      |
| HDBSCAN         | `min_cluster_size=10, cluster_selection_method='eom', prediction_data=True`      | 密度聚类；低密度文档标 `-1`                                  |
| Topic reduction | `nr_topics=8`                                                                    | 合并相近小簇，得到 7 个主题                                      |
| CountVectorizer | `stop_words=337（当前快照；运行时动态统计）, ngram_range=(1,2), min_df=2`          | 仅用于 c-TF-IDF 关键词提取                                |
| 噪声策略            | 保留 `-1`，不调用 `reduce_outliers()`                                                  | 用 `Noise_Diagnostic` 检验系统偏差                       |
| Probability     | `calculate_probabilities=False`（BERTopic 默认）                                     | `Probability` 为 HDBSCAN 对已分配主题的近似概率，非全主题二维隶属分布     |

`Probability` 为 HDBSCAN 对已分配主题的近似概率（BERTopic 默认口径，`calculate_probabilities=False`），仅表示每条文档对其所归属主题的近似置信度，不是文档对全部主题的二维隶属分布；不改变聚类结果、主题归属或任何统计表。

### 2.3 辅助指标 / Auxiliary metric

`helpfulness_ratio = (up + 1) / (up + down + 2)` 为 Beta(1,1) 先验下的 add-one 平滑赞成比例（零投票 0.5），仅作描述统计，不参与情感标注或聚类。平滑不消除小票数偏差（Guo et al., 2021 指出投票不足会使单纯赞成比例失真），故代表评论排序采用 **95% Wilson 置信区间下界**（`z=1.96`; Wilson, 1927）并要求总票数 ≥ 5；`Topic_Helpfulness` 另给 `Weighted_Helpfulness_Ratio`、`Wilson_Lower_Bound` 与 `Downvote_Share (%)`。跨平台若缺少成对赞/踩列，自动跳过比率与 Wilson，代表评论改按 `topic_probability` 排序。

- **主题级汇总（见本地生成的 `Topic_Helpfulness` 工作表及 [GitHub Pages 在线展示页](https://suki4700.github.io/BERTopic_IMDb_Hamnet/) 中的表 1 / 图 8）**：先汇总该主题全部评论的赞成与反对票，`Weighted_Helpfulness_Ratio = (Σup + 1) / (Σup + Σdown + 2)`，`Downvote_Share = Σdown / (Σup + Σdown) × 100%`；与单条 `helpfulness_ratio` 同式但汇总层级不同，零票主题比率为 0.5、反对票占比记为空。
- **95% Wilson 置信区间下界**（代表评论排序及 Excel `Wilson_Lower_Bound` 列）：令 `p̂ = up / (up + down)`、`n = up + down`、`z = 1.96`，则

  `Wilson_Lower_Bound = (p̂ + z²/(2n) − z·√[(p̂(1−p̂) + z²/(4n))/n]) / (1 + z²/n)`

  `n = 0` 时返回 0（零票无证据支持有用性，不代表评论质量低）。

### 2.4 星级-VADER 分布 / Star Rating-VADER

以 1–10 星分值（不三分）为序数参照；无星评论在数值列保留缺失（`NaN`），不填 0 或 −1，单列 `Unrated` 行只报告 VADER 分布。有星 892 条上，星级与句级 `compound` 的 Spearman ρ = **0.391**（p = 5.83e−34）、Pearson r = 0.423；VADER 判 Negative / Neutral / Positive 三组的平均星级依次为 **5.39 / 7.09 / 8.05**（中位数 5 / 8 / 9）。1 星评论判负面 68.4%，10 星判正面 77.1%、负面仅 7.8%；中段 2–5 星分歧最大。需说明的是，VADER 判定的是评论文本表达的情绪基调，而非作者对影片的喜恶：悲情题材引发的悲伤措辞与高星好评并不矛盾，因此两套口径的分歧不视为误判，也不称作「准确率」（Borgholt et al., 2015）。逐分统计表与图表见网页及 Excel 的 `Star_Distribution` 工作表。

## 三、主要结果 / Key Findings

934 条影评经聚类得到 **7 个主题**与 **328 条 `-1` 噪声（35.1%）**；情感列为 VADER 三分类行百分比。全部主题与噪声均完整报告；主题标签由人工查看各主题 TOP10 c-TF-IDF 关键词与代表评论后命名（后处理映射，只在展示层使用），不参与聚类或情感统计。如需重新命名，可在项目根目录的 [topic_names.csv](topic_names.csv) 写入 `topic,name` 两列后重跑；当前 7 个名称即存于该文件，代码中不预设主题名称。

| Topic | 主题名称                                                  |  条数 |   负面 / 中性 / 正面 (%) | 加权有用性比率 |
| ----- | ----------------------------------------------------- | --: | -----------------: | ------: |
| 0     | Overall Evaluation & Emotional Response               | 147 | 11.6 / 13.6 / 74.8 |   0.603 |
| 1     | Agnes, Hamlet & Family Grief                          | 143 | 16.8 / 18.9 / 64.3 |   0.574 |
| 2     | Pacing, Reception & Emotional Impact                  | 109 | 20.2 / 16.5 / 63.3 |   0.540 |
| 3     | Shakespearean Text & Theatrical Adaptation            |  99 | 14.1 / 21.2 / 64.6 |   0.633 |
| 4     | Acting & Jessie Buckley's Performance                 |  54 |   1.9 / 9.3 / 88.9 |   0.661 |
| 5     | Agnes & William: Family, Grief & Relationship         |  38 | 28.9 / 13.2 / 57.9 |   0.739 |
| 6     | Grief, Death & Artistic Sublimation                           |  16 | 31.2 / 37.5 / 31.2 |   0.513 |

**噪声诊断**：`-1` 组负面/中性/正面 18.0 / 13.1 / 68.9%，平均星级 7.39、平均词数 198.4；已归类组 15.5 / 16.8 / 67.7%，7.51 / 193.5；全体 16.4 / 15.5 / 68.1%，7.47 / 195.2。差异有限，未见系统性偏差。

**关键观察**：Topic 4（表演）正面比例最高（88.9%），Topic 6（丧子与艺术升华）负面最高（31.2%）、中性最高（37.5%），Topic 5（Agnes 与 William 关系）在条数较多的主题中负面最高（28.9%）且加权有用性最高（0.739）；Topic 6 反对票占比最高（48.7%）、加权有用性最低（0.513），在条数较多的主题中则是 Topic 2（节奏与观影感受）反对票占比最高（46.0%）、加权有用性最低（0.540）。

---

## 四、文件结构 / Repository Layout

```text
├── hamnet_bertopic_pipeline.py      # 完整单脚本（逐段中英双语注释）
├── userdict.txt / stopwords.txt     # 人工维护：专名保护词典（当前 8 条）/ 领域停用词（当前 23 条，以文件实际内容为准）
├── topic_names.csv                  # 人工主题命名表（topic,name）：跑出主题后按关键词与代表评论填写
├── requirements.txt                 # Python 3.8 已验证依赖组合
├── README.md                        # 本说明
├── docs/index.html                  # GitHub Pages 静态展示页
├── samples/hamnet_reviews_sample_50.csv  # 脱敏样例 50 条（字段核对用）
├── hamnet_reviews.csv               # 原始抓取数据（本地，不上传 GitHub）
├── data/                            # 过程文件（本地，不上传 GitHub）
└── results/imdb/                    # 最终成果（本地，不上传 GitHub）
    ├── hamnet_results.xlsx          # 8 张工作表（见下方清单）
    ├── clustering_results.csv
    ├── images/                      # 静态 PNG
    └── html/                        # Plotly 交互图
```

**仓库内快捷入口**：[hamnet_bertopic_pipeline.py](hamnet_bertopic_pipeline.py) · [topic_names.csv](topic_names.csv) · [requirements.txt](requirements.txt) · [docs/index.html](docs/index.html) · [samples/hamnet_reviews_sample_50.csv](samples/hamnet_reviews_sample_50.csv)

Excel 工作表：`Review_Details`、`Topic_x_Sentiment`、`Topics_Keywords_Examples`、`Noise_Diagnostic`、`Disagreement_Examples`、`Topic_Helpfulness`、`Star_Distribution`、`Hyperparameters`（无成对赞/踩数据时不含 `Topic_Helpfulness`，共 7 张）。

---

## 五、运行说明 / How to Run

已在 **Python 3.8.20 / bertopic 0.16.4 / sentence-transformers 3.2.1 / scipy 1.9.3** 下验证（兼容组合见 [requirements.txt](requirements.txt)）。

```bash
conda create -n bertopic_env python=3.8 -y
conda activate bertopic_env
pip install -r requirements.txt
python -m nltk.downloader punkt_tab   # 首次运行需 NLTK 分句模型
python hamnet_bertopic_pipeline.py
```

将 `hamnet_reviews.csv`、`userdict.txt`、`stopwords.txt` 放在脚本同目录；脚本默认设 `HF_ENDPOINT=https://hf-mirror.com`，若 `data/embeddings.npy` 与 `data/metadata.csv` 与当前语料 id 对齐则复用缓存。需重抓数据时设 `APIFY_API_TOKEN` 并删去本地 CSV。

**配置与人工标注的边界**：脚本内只放算法配置、公式与通用逻辑，不写死任何运行结果或人工判断。主题名称由人工在模型跑出主题编号、TOP10 关键词与代表评论后填入 [topic_names.csv](topic_names.csv)（两列 `topic,name`，未填写时显示 `Topic N`，只影响展示列）；专名保护词典 [userdict.txt](userdict.txt) 与领域停用词 [stopwords.txt](stopwords.txt) 亦由人工维护；主题编号、关键词、情感分布、噪声比例、相关性与代表评论全部由当次运行的数据计算。

**关键函数索引 / Key functions**（按执行顺序，完整实现见 [hamnet_bertopic_pipeline.py](hamnet_bertopic_pipeline.py)）：

| 函数 | 作用 |
| --- | --- |
| `check_environment()` | 依赖与 NLTK `punkt_tab` 分句模型检查 |
| `scrape_if_needed()` / `normalize_columns()` | Apify 抓取与列名统一 |
| `build_documents_and_labels()` | 去重、英文筛选、星级对照列、VADER 切句级情感标注、嵌入输入轻度清洗 |
| `load_or_generate_embeddings()` | `all-MiniLM-L6-v2` 嵌入生成与 id 对齐缓存复用 |
| `tokenize_corpus()` | 主题词表示分词与 337 停用词移除 |
| `fit_topic_model()` | UMAP + HDBSCAN + c-TF-IDF 主题建模；打印自动主题编号与 TOP5 关键词 |
| `load_manual_topic_names()` / `apply_topic_names()` | 读取并套用人工主题命名表 [topic_names.csv](topic_names.csv)（后处理，不参与建模） |
| `noise_diagnostic()` | −1 噪声组与已归类组偏差检验 |
| `star_distribution_tables()` | 星级-VADER 分布表 A / 表 B |
| `topic_helpfulness_table()` | 主题级加权有用性与 Wilson 下限 |
| `make_heatmap()` / `save_static_charts()` / `save_visualizations()` | 静态图与 Plotly 交互图导出 |

---

## 六、扩展、局限与样例 / Extensions, Limitations & Sample

- **跨平台**：改 `SOURCE_NAME` / `CSV_PATH`、按需补 `COLUMN_ALIASES` 与星级分箱；输出写入 `results/<SOURCE_NAME>/`，互动指标按成对赞/踩列自动启用或跳过。不同平台评分与投票机制不同，星级与 `helpfulness_ratio` 不作跨平台直接换算；中文语料需另建分词、停用词与多语言嵌入流程。
- **局限**：VADER 与星级均非人工金标准，切句级打分仍有题材词与反讽误判；`-1` 保留不归簇，代价是 35.1% 文档未进入主题表；`nr_topics=8` 与 `random_state=42` 属可调节项，调整后需同时报告新参数与结果；语料仅限 IMDb 英文用户影评。
- **样例**：[samples/hamnet_reviews_sample_50.csv](samples/hamnet_reviews_sample_50.csv) 为从 934 条中分层抽取的 50 条脱敏样例，已移除用户标识与爬虫元数据，仅用于字段核对，**不是复现实验结果的语料**。完整语料因平台条款未随仓库公开。

---


## 七、参考文献 / References

Borgholt, L., Simonsen, P., & Hovy, D. (2015). The rating game: Sentiment rating reproducibility from text. In *Proceedings of the 2015 Conference on Empirical Methods in Natural Language Processing* (pp. 2527–2532). Association for Computational Linguistics. <https://doi.org/10.18653/v1/D15-1301>

Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. arXiv. <https://doi.org/10.48550/arXiv.2203.05794>

Guo, X., Chen, G., Wang, C., Wei, Q., & Zhang, Z. (2021). Calibration of voting-based helpfulness measurement for online reviews: An iterative Bayesian probability approach. *INFORMS Journal on Computing, 33*(1), 246–261. <https://doi.org/10.1287/ijoc.2019.0951>

Hutto, C. J., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. *Proceedings of the International AAAI Conference on Web and Social Media, 8*(1), 216–225. <https://doi.org/10.1609/icwsm.v8i1.14550>

Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association, 22*(158), 209–212. <https://doi.org/10.1080/01621459.1927.10502953>
