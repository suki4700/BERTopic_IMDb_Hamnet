# 《哈姆奈特》IMDb 英文用户影评主题建模与情感分析
# Topic Modeling and Sentiment Analysis of English IMDb Reviews of *Hamnet*

> 语言学视角下的计算文本分析项目 / A computational text-analysis project from a linguistic perspective  
> 语料：赵婷执导《哈姆奈特》(Hamnet, IMDb `tt14905854`) 英文用户影评 / Corpus: English IMDb user reviews of *Hamnet* (2025)

---

## 一、项目简介 / Overview

本项目以《哈姆奈特》在 IMDb 上的英文用户影评为语料，使用 **BERTopic** 完成主题建模，并结合用户星级构造弱监督三分类情感标签，考察观众围绕影片的核心议题、情感取向及其相互关系。项目只使用**用户影评**，不纳入媒体/影评人评论，也不预设跨文化对比框架，以保证语料来源单一、口径一致、结论可追溯。

This project models the topics of English IMDb user reviews of *Hamnet* with **BERTopic** and derives weakly supervised three-class sentiment labels from user star ratings. The corpus consists exclusively of **user reviews** (no press or critic reviews) and makes no predefined cross-cultural comparison, so that the sample, labeling scheme, and interpretations remain internally consistent.

**研究问题 / Research questions**

1. 观众影评在语义上聚为哪些可解释的主题？/ What interpretable thematic clusters emerge from the reviews?
2. 各主题的情感分布有何差异？哪些议题伴随正面评价，哪些伴随批评？/ How does sentiment vary across topics?
3. 未归入任何主题的高密度离群文档（`-1`）是否存在系统性情感偏差？/ Do outlier documents (`topic = -1`) show systematic sentiment bias?

**在线展示 / Live showcase**：`https://suki4700.github.io/BERTopic_IMDb_Hamnet/`

**代码仓库 / Repository**：`https://github.com/suki4700/BERTopic_IMDb_Hamnet`

---

## 二、数据与方法 / Data and Method

### 2.1 语料与清洗 / Corpus and preprocessing

- 来源：Apify Actor `omkar-cloud/imdb-reviews-scraper` 抓取的 IMDb 用户影评，原始 CSV 934 条。
- 有效样本：去重、去除无星级记录、仅保留英文影评后为 **892 条**，时间跨度 2025-09-07 至 2026-12-23，平均星级 **7.47 / 10**，累计赞成票 10,029、反对票 6,193。
- 情感标签（弱监督代理标签，非人工金标准）：
  - `1–3` → **Negative**（115 条，12.9%）
  - `4–7` → **Neutral**（210 条，23.5%）
  - `8–10` → **Positive**（567 条，63.6%）
- 两阶段文本处理：
  1. **嵌入输入**：仅去除 HTML 标签、URL 与 emoji，**不分词、不删停用词**，保留完整自然句与 not / but / however 等情感与转折线索；
  2. **主题词表示**：在聚类完成后，才用 `userdict.txt` 保护专名与固定表达、按词边界切分、移除 337 个停用词（sklearn 内置英文 314 个 + 独立文件 `stopwords.txt` 中的影评领域词 23 个），并提取 1–2 gram，供 c-TF-IDF 排序。两个 txt 文件独立维护，增删词条无需改代码。

### 2.2 模型与关键参数 / Model and hyperparameters

| 模块 | 取值 | 作用 |
|---|---|---|
| Embedding | `all-MiniLM-L6-v2` (384 维) | 将整条影评编码为语义向量，缓存于 `data/embeddings.npy` |
| UMAP | `n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=42` | 降维；`min_dist=0.0` 抑制离群值，固定种子保证可复现 |
| HDBSCAN | `min_cluster_size=10, cluster_selection_method='eom', prediction_data=True` | 密度聚类；低密度文档自动标为 `-1` |
| Topic reduction | `nr_topics=8` | 层次合并相近小簇，最终得到 7 个可用主题 |
| CountVectorizer | `stop_words=337, ngram_range=(1,2), min_df=2` | 仅用于 c-TF-IDF 关键词提取；停用词由 sklearn 314 词 + `stopwords.txt` 23 词组成 |
| 噪声策略 | 保留 `-1`，不调用 `reduce_outliers()` | 用 `Noise_Diagnostic` 工作表检验其系统性偏差 |

### 2.3 辅助指标 / Auxiliary metric

`helpfulness_ratio = (up + 1) / (up + down + 2)` 为 Beta(1,1) 先验下的 add-one 平滑赞成比例（即 Laplace 继承法则，Wilson, 1927, p. 210），零投票时为 0.5。该指标仅用于描述统计，**不参与主题聚类与情感标注**。平滑只缓解零票与极端值，不能消除小样本偏差（1 赞 0 踩与 500 赞 250 踩同为 0.667），因此代表评论排序另采用 **Wilson 置信区间下界（95%，z = 1.96；Wilson, 1927, pp. 209–210）** 并要求总票数 ≥ 5：票数越少下界压得越低，从而抑制低票评论靠「零踩」挤进前列。关于低票评论有用性校准，Guo et al. (2021, pp. 247–248, 250, 256, 260) 指出投票不足（undervoting）会使单纯赞成比例在小票数下产生偏差（其 Amazon 数据中 91.7% 的评论票数不超过 10，72.8% 的投票集中在 8.3% 的高票评论），并提出 Beta 先验下的迭代贝叶斯概率（IBP）校准与预测方法；本项目仅作主题级描述统计，不训练有用性预测模型，故采用 Wilson 下限作轻量纠偏。

`Topic_Helpfulness` 工作表按主题给出 `Weighted_Helpfulness_Ratio`、`Wilson_Lower_Bound` 与 `Downvote_Share (%)`，用于识别评论量大但反对票也多的主题。若换用只提供单侧点赞/浏览/评论数的平台，脚本自动跳过比率与 Wilson 下界，代表评论改按 `topic_probability` 排序，避免生成伪比率。

### 2.4 星级—文本情感一致性诊断 / Robustness check

星级是整体评价的弱监督代理标签，与文本局部情感并不完全等同（Borgholt et al., 2015）。本版另以规则型情感工具 **VADER**（Hutto & Gilbert, 2014, pp. 216, 224；`compound` 按 ±0.05 分档）对影评文本独立打分，输出 `Sentiment_Consistency`（各星级组的 VADER 情感分布、一致率与冲突比例）和 `Conflict_Examples`（高星但文本负面、低星但文本正面各 5 条）。该诊断**不改动 `sentiment` 列，不参与主题建模与主题×情感交叉表**。

结果显示 VADER 在本语料上**效果不理想且解释成本较高**：两极子集（682 条）一致率 77.3%，但 Negative (1–3 星) 仅 51.3%（冲突 48.7%）、Neutral (4–7 星) 0%、全体 59.1%。主要原因有三：① 词典把 `grief / devastating / heartbreaking / tragic / death` 等悲剧题材词判负，而观众给 8–10 星恰因「被打动」，冲突样例 `compound` 多在 −0.996～−0.999；② 1–3 星差评常含局部表扬或反讽（如 `Good grief`、`Ridiculously overrated but watchable`），被判为正（`compound` 达 +0.973～+0.996）；③ VADER 面向社交媒体短文本，在约 200 词的长影评上极少给出 Neutral 档（全体仅 0.3%），实际退化为正负二分类，4–7 星组必然难以对齐。冲突样例的 `compound` 多为极端值，调整 ±0.05 阈值无法改善。因此本版**仅将其作为代理标签边界的初步说明，不据此修改星级分箱或主模型参数**；后续计划改用分层人工标注作为正式效度检验（见第七节）。

---

## 三、主要结果 / Key Findings

892 条有效英文影评经聚类后得到 **7 个可用主题**（每个 ≥ 20 条）与 **228 条 `-1` 噪声文档（25.6%）**。

| Topic | 主题名称 | 条数 | 负面 / 中性 / 正面 (%) | 加权有用性比率 |
|---|---|---:|---|---:|
| 0 | Overall Evaluation & Core Narrative | 341 | 7.0 / 27.0 / 66.0 | 0.606 |
| 1 | Shakespearean Text & Hamlet Intertextuality | 103 | 19.4 / 34.0 / 46.6 | 0.632 |
| 2 | Aesthetic Experience & Emotional Resonance | 69 | 1.4 / 4.3 / 94.2 | 0.343 |
| 3 | Acting & Jessie Buckley's Performance | 62 | 9.7 / 12.9 / 77.4 | 0.652 |
| 4 | Pacing & Narrative Criticism | 37 | 64.9 / 29.7 / 5.4 | 0.602 |
| 5 | Agnes & William: Character Relationship | 29 | 13.8 / 20.7 / 65.5 | 0.766 |
| 6 | Grief, Death & Artistic Sublimation | 23 | 0.0 / 8.7 / 91.3 | 0.489 |

**噪声诊断 / Noise diagnostic**：`-1` 组正面 61.0%、平均星级 7.17、平均词数 197.4；已归类组正面 64.5%、平均星级 7.57、平均词数 199.0；全体正面 63.6%、平均星级 7.47。差异幅度有限，未见系统性情感或篇幅偏差，`-1` 属 HDBSCAN 低密度离群文档而非程序错误。

**值得注意的现象**：Topic 2（审美体验与情感共鸣）情感几乎全为正面（94.2%），但反对票占比达 65.8%、加权有用性比率仅 0.343；Topic 4（节奏与叙事批评）则 64.9% 为负面。这说明"主题热度/评论量"与"读者认可度"并非同一维度。

---

## 四、文件结构 / Repository Layout

```text
BERTopic_Hamnet/
├── hamnet_bertopic_pipeline.py      # 完整单脚本：抓取/读取 → 清洗 → 向量 → 聚类 → 表示 → 汇总 → 可视化（逐段中英双语注释）
├── userdict.txt                     # 英文专名与固定表达保护词典（8 条）
├── stopwords.txt                    # 影评领域停用词表（23 条；与 sklearn 314 词合并为 337 个）
├── requirements.txt                 # Python 3.8 兼容的已验证依赖组合
├── README.md                        # 本说明
├── docs/index.html                  # GitHub Pages 静态展示页
├── samples/hamnet_reviews_sample_50.csv   # 脱敏样例 50 条（字段核对用，非复现语料）
├── hamnet_reviews.csv               # 原始抓取数据（本地，不上传 GitHub）
├── data/                            # 过程文件（本地，不上传 GitHub）
│   ├── raw_docs.txt
│   ├── embedding_input.txt
│   ├── embeddings.npy               # 892 × 384 文档向量
│   ├── tokenized_docs.txt
│   └── metadata.csv
└── results/imdb/                    # 最终成果（本地，不上传 GitHub）
    ├── hamnet_results.xlsx          # 8 张工作表
    ├── clustering_results.csv       # 文档级聚类结果
    ├── images/                      # 静态 PNG（热力图、关键词条形图、主题规模图）
    └── html/                        # Plotly 交互图（主题条形图、主题地图、层次图、时间趋势）
```

`hamnet_results.xlsx` 工作表（无成对赞/踩数据时为 7 张，不含 `Topic_Helpfulness`）：
1. `Review_Details` — 逐条影评、星级、情感、VADER 打分、主题、投票与正文；
2. `Topic_x_Sentiment` — 主题 × 情感行百分比交叉表；
3. `Topics_Keywords_Examples` — TOP10 关键词与代表评论（按 Wilson 下限挑出）；
4. `Noise_Diagnostic` — `-1` 噪声组的系统性偏差检验；
5. `Sentiment_Consistency` — 星级标签与 VADER 文本情感的一致性诊断；
6. `Conflict_Examples` — 星级与文本情感冲突的典型样例；
7. `Topic_Helpfulness` — 主题级赞成/反对票、加权有用性与 Wilson 下限；
8. `Hyperparameters` — 全量超参数、取值、作用与调节方向。

---

## 五、运行说明 / How to Run

### 5.1 环境配置 / Environment

已在 **Python 3.8.20 / bertopic 0.16.4 / sentence-transformers 3.2.1 / scipy 1.9.3** 下验证。`scipy==1.9.3`、`numba==0.56.4`、`llvmlite==0.39.1`、`umap-learn==0.5.3`、`pynndescent==0.5.8` 为实测兼容组合，避免底层冲突。

```bash
conda create -n bertopic_env python=3.8 -y
conda activate bertopic_env
pip install -r requirements.txt
```

国内网络直连 Hugging Face 常超时，脚本默认设置 `HF_ENDPOINT=https://hf-mirror.com`；如需自定义模型缓存目录，可提前设置 `HF_HOME`。

### 5.2 运行 / Execution

将 `hamnet_reviews.csv`、`userdict.txt`、`stopwords.txt` 放在脚本同目录，然后：

```bash
python hamnet_bertopic_pipeline.py
```

在 PyCharm 中打开本项目，将解释器设为 `bertopic_env`，直接运行 `hamnet_bertopic_pipeline.py` 即可。若 `data/embeddings.npy` 与 `data/metadata.csv` 已存在且与当前语料 id 严格对齐，脚本会复用词向量，无需重复编码；改动语料后会自动重新生成。

若需重新抓取数据，设置环境变量 `APIFY_API_TOKEN` 后删去本地 `hamnet_reviews.csv`，脚本将调用 `omkar-cloud/imdb-reviews-scraper` 抓取并保存。首次运行建议控制 Apify 预算上限。

### 5.3 输出 / Outputs

运行结束后生成 `data/` 过程文件与 `results/imdb/` 最终成果（详见第四节）；控制台会打印主题表、噪声诊断表、主题级有用性汇总表、星级—文本一致性诊断表及完成提示。

---

## 六、扩展到其他平台 / Extending to Other Platforms

脚本按 `SOURCE_NAME` 与 `CSV_PATH` 组织输出，不同平台结果写入 `results/<SOURCE_NAME>/`，互不覆盖。接入新平台只需：

1. 将新平台 CSV 放入项目目录；
2. 修改 `SOURCE_NAME`、`CSV_PATH`、`SENTIMENT_BINS`、`SENTIMENT_VALID_RANGE`（按该平台评分范围）；
3. 在 `COLUMN_ALIASES` 中补充对应列名；
4. 按新语料体量重新调节 `min_cluster_size`、`nr_topics`、`USABLE_MIN_DOCS`。

不同平台评分体系与可见性机制不同，星级与 `helpfulness_ratio` 均不作跨平台直接换算。若纳入豆瓣中文语料，需另建中文分词、停用词与多语言嵌入流程；短评与长评语域差异大，建议保留体裁字段并分层报告。

---

## 七、方法局限 / Limitations

- 星级是文本情感的**弱监督代理标签**，并不等同于人工标注的情感（Borgholt et al., 2015）；三分类阈值是在 Maas et al. (2011) 二分类阈值基础上的扩展，中间分保留为 Neutral。本版 VADER 诊断（`Sentiment_Consistency`、`Conflict_Examples`）因题材词汇、反讽与长短评语域差异而效果不理想（详见 §2.4），不据此调参，留待人工标注检验。
- `topic = -1` 保留而不强制归簇，代价是 25.6% 文档未进入主题表；已通过 `Noise_Diagnostic` 检验其无系统性偏差。
- 主题数的收敛（`nr_topics=8`）与随机种子（`random_state=42`）属于可调节项，调整后需同时报告新参数与新结果。
- 语料仅覆盖 IMDb 英文用户影评，不推断其他平台或其他语言观众的态度。
- **后续工作（人工标注效度检验）**：已按星级三档均衡分层（Negative 33 / Neutral 33 / Positive 34）抽取 100 条盲判样本，保存于 `manual_annotation_100.xlsx` 的 `Blind_100`（不含星级/主题/VADER，供独立判读）与 `Key_100`（揭晓答案）两张工作表。待人工标注完成后，计算按总体权重加权的一致率与 Cohen's κ，并据此决定是否移除 VADER 相关函数与工作表；若后续加入其他平台语料，将同步重评情感标签口径与主题结构。

---

## 八、参考文献 / References

Borgholt, L., Simonsen, P., & Hovy, D. (2015). The rating game: Sentiment rating reproducibility from text. In *Proceedings of the 2015 Conference on Empirical Methods in Natural Language Processing* (pp. 2527–2532). Association for Computational Linguistics. https://doi.org/10.18653/v1/D15-1301

Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. arXiv. https://doi.org/10.48550/arXiv.2203.05794

Guo, X., Chen, G., Wang, C., Wei, Q., & Zhang, Z. (2021). Calibration of voting-based helpfulness measurement for online reviews: An iterative Bayesian probability approach. *INFORMS Journal on Computing, 33*(1), 246–261. https://doi.org/10.1287/ijoc.2019.0951

Hutto, C. J., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. In *Proceedings of the 8th International Conference on Web and Social Media (ICWSM)* (Vol. 8, No. 1, pp. 216–225). AAAI. https://doi.org/10.1609/icwsm.v8i1.14550

Joyce, B., & Deng, J. (2019). Sentiment analysis using Naive Bayes approach with weighted reviews — A case study. In *2019 IEEE Global Communications Conference (GLOBECOM)* (pp. 1–6). IEEE. https://doi.org/10.1109/GLOCOM38437.2019.9013588

Kim, M.-S., Lim, B.-Y., Shin, H.-S., & Kwon, H.-Y. (2020). Historical credibility for movie reviews and its application to weakly supervised classification. arXiv. https://doi.org/10.48550/arXiv.2010.05025

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). Learning word vectors for sentiment analysis. In *Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies* (pp. 142–150). Association for Computational Linguistics.

Pang, B., & Lee, L. (2005). Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales. In *Proceedings of the 43rd Annual Meeting of the Association for Computational Linguistics (ACL'05)* (pp. 115–124). Association for Computational Linguistics. https://doi.org/10.3115/1219840.1219855

Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association, 22*(158), 209–212. https://doi.org/10.1080/01621459.1927.10502953

Zhang, K., Cheng, Y., Liao, W.-K., & Choudhary, A. (2011). Mining millions of reviews: A technique to rank products based on importance of reviews. In *Proceedings of the 13th International Conference on Electronic Commerce* (ICEC '11, Article 12, pp. 1–8). Association for Computing Machinery. https://doi.org/10.1145/2378104.2378116

### 仓库内样例说明 / Sample data in the repository

`samples/hamnet_reviews_sample_50.csv` 为从 892 条有效英文影评中按情感比例分层抽取的 50 条脱敏样例，已移除 `author_id`、`author_nickname` 等用户标识字段与爬虫元数据，保留 `id, date, rating, title, text, helpful_votes_up, helpful_votes_down, is_spoiler`，列名与主脚本 `COLUMN_ALIASES` 兼容。**该样例仅用于查看字段结构与文本形态，不是复现实验结果的语料**；完整 892 条语料因平台条款未随仓库公开，本报告中的主题数、情感分布与噪声比例均基于本地完整语料计算。
