# -*- coding: utf-8 -*-
"""
===============================================================================
《哈姆奈特》(Hamnet, tt14905854) IMDb 英文用户影评主题建模与情感分析
Topic Modeling and Sentiment Analysis of English IMDb Reviews of Hamnet
===============================================================================

一、研究语料与方法概述 / Corpus and method
-------------------------------------------------------------------------------
本脚本以赵婷执导的《哈姆奈特》(2025) 在 IMDb 上的英文用户影评为语料，依次完成：
轻度清洗 → 文档向量生成 → UMAP 降维与 HDBSCAN 聚类 → 英文分词与停用词移除
→ c-TF-IDF 主题表示 → 星级三分类情感标注 → 主题×情感交叉分析
→ 噪声诊断与星级—文本一致性诊断 → 主题级有用性汇总（仅在平台提供成对赞/踩数据时）
→ 结果导出与可视化。

情感标签采用 IMDb 用户星级的弱监督三分类：1-3 分为 Negative，4-7 分为 Neutral，
8-10 分为 Positive。该口径在 Maas et al. (2011, p. 149) 的二分类阈值基础上保留
中间分，并参照 Borgholt, Simonsen & Hovy (2015) 关于「星级与文本情感并不完全
等同」的结论，将其界定为代理标签而非人工金标准。

辅助指标 helpfulness_ratio 的口径与边界（重要）：
    helpfulness_ratio = (helpfulUpVotes + 1) / (helpfulUpVotes + helpfulDownVotes + 2)，
    即 Beta(1,1) 均匀先验下的后验均值（add-one 平滑），零投票时为 0.5，
    避免 0/0 与「1 赞 0 踩 = 1.000」这类极端值。该式参考评论有用性研究对
    赞成/反对票的操作化思路（Zhang et al., 2011; Joyce & Deng, 2019;
    Kim et al., 2020），但并非沿用某一文献的现成公式。
    使用范围：仅用于文档级描述列与主题级有用性汇总；
    不参与情感标签、不参与 UMAP/HDBSCAN 聚类、不参与 c-TF-IDF 加权。
    平滑只缓解零投票与极端比率，不能消除小样本偏差：1 赞 0 踩与 500 赞 250 踩
    同为 0.667。为此另引入 Wilson 置信区间下界（95%，z=1.96；Wilson, 1927）
    作为代表评论排序依据，并设置总票数 >= 5 的门槛；票数越少，Wilson 下界
    压得越低，从而抑制低票评论靠「零踩」挤进前列。主题级汇总同时给出
    Weighted_Ratio、Wilson_Lower_Bound 与 Downvote_Share，用以识别
    「评论量大但反对票也多」的主题；比率只反映读者投票倾向，不等同于评论质量。
    该指标只在「赞/踩成对」的语义下成立，跨平台不可直接比较；若新平台只提供
    赞数、浏览量或评论数，脚本自动跳过比率与 Wilson 下界，代表评论改按
    BERTopic 的 topic_probability 排序，避免把「没有踩数据」误算成「零踩」。

    星级—文本情感一致性诊断（稳健性检验，不改动主结果）：
    星级是整体评价的弱监督代理标签，与文本局部情感并不完全等同（Borgholt et al.,
    2015）。脚本另用 VADER（Hutto & Gilbert, 2014, compound ±0.05 阈值）给文本
    独立打分，输出 Sentiment_Consistency 与 Conflict_Examples 两张工作表，
    报告一致率、冲突比例及典型冲突样例。该诊断不参与主题建模与情感标注；
    VADER 面向社交媒体短文本，对长影评的一致率应视为保守下界。

二、执行顺序 / Processing order
-------------------------------------------------------------------------------
文本（仅去除 HTML 标签、URL 与 emoji，不分词、不删停用词）
    │  Sentence-BERT: all-MiniLM-L6-v2
    ▼
文档向量 data/embeddings.npy（892 × 384）
    │  UMAP 降维 → HDBSCAN 聚类
    ▼
主题簇（含 -1 噪声文档）
    │  英文分词（userdict 专名保护 + 词边界切分）→ 移除停用词（stopwords.txt）→ CountVectorizer
    ▼
c-TF-IDF 主题表示 → 主题关键词与主题命名

说明：分词与停用词移除只发生在聚类之后的「主题词表示」阶段，绝不作用于嵌入输入。
原因是 Sentence-BERT 在完整自然句上训练，提前删除 not / but / however 等词会破坏
否定与转折语义（Maas et al., 2011, p. 146）。

三、超参数设置与调节依据 / Hyperparameters
-------------------------------------------------------------------------------
完整参数、取值、作用与调节方向见 HYPERPARAMETER_NOTES，并同步写入
hamnet_results.xlsx 的 Hyperparameters 工作表。要点如下：

  1. UMAP(random_state=42)：固定随机种子以保证可复现；该种子对 -1 噪声比例有
     一定影响，属于可调节项，调整以主题可解释性为准。
  2. UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine")：
     与 BERTopic 官方默认配置保持一致。min_dist=0.0 可显著减少离群值，若改用
     UMAP 默认的 0.1 会使噪声明显增多；高维向量相似度采用 cosine 度量。
  3. HDBSCAN(min_cluster_size=10, cluster_selection_method="eom",
     prediction_data=True)：基于密度聚类，低密度文档自动标为 -1。增大
     min_cluster_size 会减少主题数、增大单主题文档量；减小则可能增加主题数并
     降低离群值。在自定义 hdbscan_model 的情况下，min_cluster_size 即实际生效的
     最小簇大小，BERTopic 的 min_topic_size 参数不参与计算，故此处不重复设置。
     「保守」设置（min_cluster_size=10 + min_dist=0.0 + eom）的好处：只保留有足够
     文档支撑的高密度主题，避免为 892 条影评强行切出十几个关键词雷同的碎片主题；
     主题间边界更清晰、TOP10 关键词更集中、结果更稳定且可复现；代价是保留较多
     -1 未归类文档，因此另用 Noise_Diagnostic 表检验其是否存在系统性偏差。
  4. nr_topics=8：不设该参数时，HDBSCAN 会在本语料上直接产生 12 个非噪声簇，其中
     6 个仅 11-20 条且关键词高度重复（grief、jessie_buckley、agnes 等反复出现），
     难以独立命名，主题×情感交叉表的单元格也会过碎。设 nr_topics=8 后，相近小簇
     被层次合并为 7 个语义完整、可解释的主题，已归类评论一条不少地保留；
     实测噪声为 228 条（25.6%），低于不收敛时的 324 条（36.3%）。
     主题数量的调节亦可通过 min_cluster_size 完成。
  5. CountVectorizer(stop_words=337 个, ngram_range=(1,2), min_df=2,
     token_pattern=...)：仅用于 c-TF-IDF 关键词提取；停用词表由 sklearn 英文
     停用词 (314 个) 与外部文件 stopwords.txt 中的影评领域高频词 (23 个) 组成，
     并配合 userdict.txt 保护专名与固定表达。主题词按 c-TF-IDF 贡献度排序，
     而非按词频排序。两个 txt 文件独立维护，增删词条无需修改代码。
  6. 离群值 -1：保留 -1，不调用 reduce_outliers()，并通过 Noise_Diagnostic
     工作表检验噪声组与全体样本在情感分布、平均星级和平均词数上是否一致。
     若需降低噪声，可依次调节 min_samples、min_dist、min_cluster_size、
     random_state，或显式指定策略调用 reduce_outliers(strategy="c-tf-idf")。

四、运行方式与输出目录 / Execution and output layout
-------------------------------------------------------------------------------
    python hamnet_bertopic_pipeline.py

输入文件：hamnet_reviews.csv（原始影评）、userdict.txt（专名保护词典）、
          stopwords.txt（领域停用词表），三者均与脚本同目录。

输出目录按用途分开，方便直接查看：
    data/                 过程文件：raw_docs.txt、embedding_input.txt、embeddings.npy、
                          tokenized_docs.txt、metadata.csv
    results/              最终成果：
        hamnet_results.xlsx                汇总表（7 张工作表；有赞/踩数据时为 8 张）
        clustering_results.csv             文档级聚类结果
        images/                            静态 PNG：热力图、主题关键词条形图、主题规模图
        html/                              Plotly 交互图（浏览器打开）
扩展到其他影评平台（Rotten Tomatoes / Letterboxd）时：
    1) 将新平台导出的 CSV 放入本目录；
    2) 在配置区修改 CSV_PATH、SOURCE_NAME 与 SENTIMENT_BINS（按该平台评分范围）；
    3) 若列名不同，在 COLUMN_ALIASES 中补充对应列名；
    4) 输出自动写入 results/<SOURCE_NAME>/，与当前 IMDb 结果互不覆盖；
    5) 互动数据按列自适应：赞/踩成对则计算 helpfulness_ratio 并输出
       Topic_Helpfulness 工作表；仅有赞数、浏览量或评论数时自动跳过该比率，
       保留原始互动计数，代表评论改按 topic_probability 排序。

五、方法文献 / Methodological references (APA 7th)
-------------------------------------------------------------------------------
Borgholt, L., Simonsen, P., & Hovy, D. (2015). The rating game: Sentiment rating
    reproducibility from text. EMNLP, 2527-2532.
Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF
    procedure. arXiv:2203.05794.
Guo, X., Chen, G., Wang, C., Wei, Q., & Zhang, Z. (2021). Calibration of voting-based
    helpfulness measurement for online reviews: An iterative Bayesian probability
    approach. INFORMS Journal on Computing, 33(1), 246-261.
Hutto, C. J., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for
    sentiment analysis of social media text. In Proceedings of the 8th International
    Conference on Web and Social Media (ICWSM) (pp. 216-225). AAAI.
Joyce, B., & Deng, J. (2019). Sentiment analysis using Naive Bayes approach with
    weighted reviews. IEEE GLOBECOM, 1-6.
Kim, M.-S., Lim, B.-Y., Shin, H.-S., & Kwon, H.-Y. (2020). Historical credibility
    for movie reviews and its application to weakly supervised classification.
    arXiv:2010.05025.
Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011).
    Learning word vectors for sentiment analysis. ACL, 142-150.
Pang, B., & Lee, L. (2005). Seeing stars: Exploiting class relationships for
    sentiment categorization with respect to rating scales. ACL, 115-124.
Wilson, E. B. (1927). Probable inference, the law of succession, and statistical
    inference. Journal of the American Statistical Association, 22(158), 209-212.
Zhang, K., Cheng, Y., Liao, W.-K., & Choudhary, A. (2011). Mining millions of
    reviews: A technique to rank products based on importance of reviews. ICEC '11.
"""

# -------------------------------------------------------------------------------
# 标准库导入 / Standard library imports
# -------------------------------------------------------------------------------
# 采用「顶部仅导入轻量标准库 + 重量级第三方库在函数内按需导入」的分层策略：
#   1) 启动快：环境自检 check_environment() 能在缺少重依赖时立刻给出安装提示，
#      不必先等 sentence_transformers / torch 加载几十秒才报错；
#   2) 职责清晰：每个函数所需的库与该函数紧邻，便于老师逐段核对依赖来源；
#   3) 可扩展：换平台时某些库（如 apify_client、kaleido）可完全不安装。
import math       # 仅用于 wilson_lower_bound() 中的 math.sqrt() 开平方
import os         # 路径拼接 os.path.join()、目录创建 os.makedirs()、环境变量 os.environ
import re         # 正则表达式：去 HTML 标签、URL、emoji、词边界保护与分词
import sys        # 打印当前 Python 解释器路径 sys.executable，便于 PyCharm 环境排错
import time       # 用 time.time() 记录词向量生成耗时，便于评估复现成本
import warnings   # 控制第三方库（UMAP/HDBSCAN/sklearn）的弃用与收敛提醒
warnings.filterwarnings("ignore")  # 屏蔽与结果无关的告警，保持控制台输出只显示流程与结果

# 国内网络直连 huggingface.co 下载 all-MiniLM-L6-v2 常超时。
# setdefault 只在环境变量未设置时写入镜像地址；若运行时已显式指定 HF_ENDPOINT 则不覆盖。
# 必须在导入 sentence_transformers / huggingface_hub 之前设置，否则缓存策略已初始化。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# -------------------------------------------------------------------------------
# 第三方基础库 / Core third-party libraries
# -------------------------------------------------------------------------------
import numpy as np    # np.load / np.save 读写 embeddings.npy；np.where 做 VADER 分档；np.ceil 用于子图布局
import pandas as pd   # DataFrame 承载影评表，pd.cut 分箱、pd.crosstab 交叉表、pd.ExcelWriter 导出 Excel

# 其余按阶段延迟导入的库（均在对应函数内部 import，紧邻首次使用处）：
#   langdetect                  -> is_english()                   语言识别
#   sklearn.feature_extraction  -> get_english_stopwords()         内置 314 英文停用词
#                               -> fit_topic_model()               CountVectorizer 词项计数
#   sentence_transformers       -> load_or_generate_embeddings()   Sentence-BERT 句向量
#   umap                        -> fit_topic_model()               UMAP 非线性降维
#   hdbscan                     -> fit_topic_model()               HDBSCAN 密度聚类
#   bertopic                    -> fit_topic_model()               BERTopic 主模型与 c-TF-IDF
#   vaderSentiment              -> sentiment_consistency_diagnostic() 规则型情感打分
#   matplotlib                  -> make_heatmap() / save_static_charts() 静态 PNG
#   kaleido（可选）              -> save_visualizations()          Plotly 图导出 PNG
#   apify_client（可选）         -> scrape_if_needed()             本地无 CSV 时在线抓取


# ===============================================================================
# 配置区 / Configuration
# 所有路径使用相对路径（相对 PyCharm 的工作目录 = 项目根目录），
# 保证整个文件夹拷到另一台电脑后无需改绝对路径即可复现。
# 换平台时只需改 SOURCE_NAME、CSV_PATH、SENTIMENT_* 与 COLUMN_ALIASES，
# 不需要改动任何建模函数。
# ===============================================================================
# 数据来源配置：三个输入文件与脚本同目录
SOURCE_NAME = "imdb"                               # 输出子目录名，如 "rottentomatoes" / "letterboxd"；用于隔离平台结果
CSV_PATH = "hamnet_reviews.csv"                    # 输入 CSV：Apify 导出的用户影评（934 行，含 42 条无星级）
USERDICT_PATH = "userdict.txt"                     # 输入词典：专名与固定表达保护（仅用于 c-TF-IDF 表示）
STOPWORDS_PATH = "stopwords.txt"                   # 输入词表：影评领域停用词（与 sklearn 英文停用词合并）

# 情感标签：pd.cut() 按右闭区间 (lo, hi] 分箱；0 作为下界保证最低分 1 落入第一箱。
# 各平台星级范围不同，三分类阈值按来源配置；IMDb 为 1-3 / 4-7 / 8-10
# 依据：Maas et al. (2011, p. 149) 的 ≤4 / ≥7 二分类阈值扩展为三分类；
#       Borgholt et al. (2015) 提醒星级与文本情感不等同，故界定为弱监督代理标签。
SENTIMENT_BINS = [0, 3, 7, 10]
SENTIMENT_LABELS = ["Negative", "Neutral", "Positive"]
SENTIMENT_VALID_RANGE = (1, 10)    # 有效星级范围；超出或缺失的行不进入主分析

# 输出目录：过程文件放 data/，最终成果统一放 results/<SOURCE_NAME>/。
# os.path.join() 自动适配 Windows "\" 与 Linux "/" 分隔符，避免硬编码反斜杠。
DATA_DIR = "data"
RESULTS_ROOT = "results"
RESULTS_DIR = os.path.join(RESULTS_ROOT, SOURCE_NAME)
IMAGES_DIR = os.path.join(RESULTS_DIR, "images")    # 静态 PNG，可直接插入 Word
HTML_DIR = os.path.join(RESULTS_DIR, "html")        # Plotly 交互图，浏览器打开

# 具体输出文件路径集中定义，便于在 main() 与绘图函数间共享，防止路径拼写不一致
EXCEL_PATH = os.path.join(RESULTS_DIR, "hamnet_results.xlsx")
HEATMAP_PATH = os.path.join(IMAGES_DIR, "topic_sentiment_heatmap.png")
KEYWORDS_CHART_PATH = os.path.join(IMAGES_DIR, "topic_keywords_barchart.png")
TOPIC_SIZES_PATH = os.path.join(IMAGES_DIR, "topic_sizes.png")
CLUSTERING_PATH = os.path.join(RESULTS_DIR, "clustering_results.csv")

# 过程文件：与 embeddings.npy 严格一一对应，用于检查缓存是否可复用、核对各阶段文本
RAW_DOCS_PATH = os.path.join(DATA_DIR, "raw_docs.txt")               # 原始标题+正文
EMBED_INPUT_PATH = os.path.join(DATA_DIR, "embedding_input.txt")     # 送入 BERT 的轻度清洗文本
EMBEDDINGS_PATH = os.path.join(DATA_DIR, "embeddings.npy")           # 892 × 384 文档向量
TOKENIZED_DOCS_PATH = os.path.join(DATA_DIR, "tokenized_docs.txt")   # 分词并去停用词后的文本
META_PATH = os.path.join(DATA_DIR, "metadata.csv")                   # 与向量一一对应的元数据（含 id 用于校验）

# 嵌入模型与抓取设置
MODEL_NAME = "all-MiniLM-L6-v2"      # 英文句向量模型，384 维，BERTopic 英文默认模型；输入上限 256 token
IMDB_REVIEWS_URL = "https://www.imdb.com/title/tt14905854/reviews/"  # 《哈姆奈特》IMDb 影评页（记录用）
ACTOR_ID = "omkar-cloud/imdb-reviews-scraper"  # 已实测跑通的 Apify Actor；scrapestorm 版本已失效
MAX_ITEMS = 2000                     # 实际约 934 条，设大以确保全量抓取而不被截断
RANDOM_STATE = 42                    # 固定随机种子，保证 UMAP 与抽样结果可复现（对噪声比例有影响）
USABLE_MIN_DOCS = 20                 # 可用主题门槛：文档量 >= 20 且关键词可解释；用于统计可用主题数

# 辅助指标与稳健性诊断参数（均不参与主题聚类与情感标注）
WILSON_Z = 1.96                      # Wilson 置信区间下限的 z 值，对应 95% 置信水平（Wilson, 1927, p. 209）
MIN_VOTES_FOR_REPRESENTATIVE = 5     # 代表评论的最低总票数门槛，避免零票/低票评论靠平滑值占优
VADER_POS_THRESHOLD = 0.05           # VADER compound >= 0.05 判为 Positive（Hutto & Gilbert, 2014, p. 224）
VADER_NEG_THRESHOLD = -0.05          # VADER compound <= -0.05 判为 Negative；中间为 Neutral

# BERTopic 各阶段超参数（单一来源，同时用于建模与 Excel 参数表）
PARAMETERS = {
    "embedding_model": MODEL_NAME,
    "umap_n_neighbors": 15,
    "umap_n_components": 5,
    "umap_min_dist": 0.0,
    "umap_metric": "cosine",
    "umap_random_state": RANDOM_STATE,
    "hdbscan_min_cluster_size": 10,
    "hdbscan_min_samples": "default (= min_cluster_size)",
    "hdbscan_metric": "euclidean",
    "hdbscan_cluster_selection_method": "eom",
    "hdbscan_prediction_data": True,
    "nr_topics": 8,
    "min_topic_size": "unset (custom hdbscan_model controls min_cluster_size)",
    "vectorizer_stop_words": "sklearn English 314 + stopwords.txt (domain) = 337",
    "vectorizer_ngram_range": "(1, 2)",
    "vectorizer_min_df": 2,
    "userdict_entries": "loaded from userdict.txt",
    "outlier_strategy": "retain -1; no reduce_outliers()",
}

# 超参数说明表：写入 Excel 的 Hyperparameters 工作表
HYPERPARAMETER_NOTES = [
    ("Embedding", "embedding_model", MODEL_NAME,
     "将整条影评编码为 384 维语义向量；编码输入为轻度清洗文本，不分词、不删停用词。",
     "英文语料采用 BERTopic 英文默认模型；更换模型会改变向量空间与聚类结果。"),
    ("Embedding", "max_seq_length", "256 (model default)",
     "单条输入的 token 上限；超出部分被截断。",
     "长影评可能丢失尾部信息；如需完整编码可分段后取均值，或改用长上下文模型。"),
    ("UMAP", "n_neighbors", 15,
     "降维时邻域大小，控制局部与全局结构的权衡。",
     "值越小越强调局部结构；值越大越保留全局结构。"),
    ("UMAP", "n_components", 5,
     "降维后的维度，作为 HDBSCAN 的输入。",
     "与 BERTopic 官方默认值一致，兼顾噪声抑制与聚类质量。"),
    ("UMAP", "min_dist", 0.0,
     "低维空间中点之间的最小距离。",
     "与 BERTopic 官方默认一致：同类文档被压得更紧，可减少离群值并使主题关键词更集中；"
     "设为 UMAP 默认 0.1 反而会增加噪声。"),
    ("UMAP", "metric", "cosine",
     "高维向量间的相似度度量。",
     "高维语义向量以余弦相似度衡量更为合理。"),
    ("UMAP", "random_state", RANDOM_STATE,
     "固定随机数种子以保证结果可复现。",
     "该种子对 -1 噪声比例存在影响，属于可调节项；调整后需同时报告新种子与结果。"),
    ("HDBSCAN", "min_cluster_size", 10,
     "构成一个簇所需的最少文档数，等价于 BERTopic 的 min_topic_size。",
     "取 10 可保证每个主题至少有 10 条评论支撑，避免为小样本强行切出碎片主题；"
     "调大则主题数减少、主题规模增大，调小则主题数增加并可能降低噪声。"
     "由于本脚本传入自定义 hdbscan_model，min_topic_size 不生效，实际由此参数控制。"),
    ("HDBSCAN", "min_samples", "default (= min_cluster_size)",
     "核心点邻域密度阈值，默认与 min_cluster_size 相同。",
     "调小可生成更多簇并减少离群值，但可能降低聚类稳定性。"),
    ("HDBSCAN", "cluster_selection_method", "eom",
     "簇选择方式，eom 为 excess of mass。",
     "与 BERTopic 官方默认一致；leaf 策略倾向于产生更细的簇。"),
    ("HDBSCAN", "prediction_data", True,
     "为文档-主题概率估计保留预测数据。",
     "计算 topic_probability 时必须为 True。"),
    ("Topic reduction", "nr_topics", 8,
     "通过层次合并将相近小簇收敛为指定数量的主题。",
     "实测不设该参数时 HDBSCAN 直接给出 12 个非噪声簇、噪声 324 条(36.3%)，"
     "其中 6 个仅 11-20 条且关键词重复（grief / jessie_buckley / agnes 反复出现）；"
     "设为 8 后得到 7 个可解释主题、噪声 228 条(25.6%)，已归类评论一条不少地保留。"
     "也可改为 None 仅用 min_cluster_size 控制，或设为 'auto' 自动合并。"),
    ("Tokenization", "userdict", "userdict.txt",
     "保护影片专名与固定表达，使其在分词后作为单一词项参与 c-TF-IDF。",
     "英文采用词边界切分，userdict 以空格转下划线的方式保留专有词组。"),
    ("CountVectorizer", "stop_words", "314 + stopwords.txt = 337",
     "移除 sklearn 内置英文停用词与 stopwords.txt 中的影评领域高频词，仅作用于主题词表示。",
     "关键词被通用高频词挤占时，可直接在 stopwords.txt 中增删领域词（无需改代码）；"
     "否定词与转折词已包含在 sklearn 英文停用词表中，仅从关键词表移除，不影响嵌入输入。"),
    ("CountVectorizer", "ngram_range", "(1, 2)",
     "同时抽取单词与二元词组作为候选主题词。",
     "二元词组有助于保留如 jessie buckley 的专名搭配。"),
    ("CountVectorizer", "min_df", 2,
     "词项至少出现在 2 篇合并文档中才纳入 c-TF-IDF。",
     "过滤偶发拼写与极低频词；语料更小时可设为 1。"),
    ("Representation", "c-TF-IDF ranking", "contribution score",
     "主题词按 c-TF-IDF 贡献度排序，而非词频排序。",
     "需要降低关键词冗余时可接入 MMR 等 representation model。"),
    ("Outliers", "topic = -1", "retained",
     "HDBSCAN 判定的低密度离群文档，不属于任何主题。",
     "保留 -1 并通过 Noise_Diagnostic 检验其系统性偏差；如需减少离群值，"
     "可调 min_samples、min_dist、min_cluster_size、random_state，或显式调用 "
     "reduce_outliers(strategy='c-tf-idf') / strategy='distribution'。"),
    ("Auxiliary metric", "helpfulness_ratio", "(up+1)/(up+down+2)",
     "带 add-one 平滑的赞成比例（Laplace 继承法则），仅用于描述统计，不参与主题建模与情感标注。",
     "零投票为 0.5；该平滑只缓解极端值，不消除小样本偏差，故代表评论排序改用 "
     "Wilson_Lower_Bound（95%，z=1.96）并要求总票数 >= 5，票数越少下界压得越低。"
     "主题级另给 Weighted_Ratio、Wilson_Lower_Bound 与 Downvote_Share，"
     "以识别「量大但踩多」的主题。仅当赞/踩字段成对存在时计算，否则自动跳过并改用 "
     "topic_probability 排序，避免把缺失的踩票误当作零踩。跨平台不可直接比较。"),
    ("Robustness check", "VADER sentiment threshold", "±0.05 (compound)",
     "以规则型情感工具 VADER 对影评文本独立打分并按 ±0.05 分为三档，"
     "与星级弱监督标签做交叉表，报告一致率与典型冲突样例（Sentiment_Consistency、"
     "Conflict_Examples）；不改动 sentiment 列，不参与主题建模。",
     "阈值 ±0.05 为 VADER 常用分档（Hutto & Gilbert, 2014）；调高可减少 Neutral 档。"
     "VADER 面向社交媒体短文本，长影评正负词抵消会使一致率偏保守，"
     "故仅作为代理标签的稳健性诊断，不替代人工标注金标准。"),
    ("Visualization", "topics_over_time nr_bins", 8,
     "按年月分箱绘制动态主题趋势。",
     "分箱数可与时间跨度配合调整。"),
]

# 主题标签：依据各主题 TOP10 c-TF-IDF 关键词与代表评论概括拟定的解释性名称，
# 仅用于结果展示，不参与聚类、情感标注或任何数值统计。
FINAL_TOPIC_NAMES = {
    0: "Overall Evaluation & Core Narrative",
    1: "Shakespearean Text & Hamlet Intertextuality",
    2: "Aesthetic Experience & Emotional Resonance",
    3: "Acting & Jessie Buckley's Performance",
    4: "Pacing & Narrative Criticism",
    5: "Agnes & William: Character Relationship",
    6: "Grief, Death & Artistic Sublimation",
}

# 无 langdetect 时的启发式英文判定所需功能词
EN_FUNCTION_WORDS = {
    "the", "and", "to", "of", "a", "in", "is", "that", "it", "for", "with", "was",
    "this", "but", "not", "as", "be", "are", "on", "at", "by", "from", "have", "has",
    "had", "he", "she", "they", "his", "her", "its", "film", "movie", "very", "all",
}

# 不同 Apify IMDb 爬虫导出列名不一致，统一映射为脚本内部标准列名。
COLUMN_ALIASES = {
    "id": ["id", "reviewId", "review_id", "url"],
    "authorRating": ["rating", "authorRating", "review_rating", "score"],
    "summary": ["title", "summary", "reviewTitle", "review_title"],
    "text": ["text", "reviewText", "review_text", "body"],
    "submissionDate": ["date", "submissionDate", "submittedAt", "review_date"],
    "helpfulUpVotes": ["helpful_votes_up", "helpfulnessUpVotes", "helpfulVotes", "upVotes"],
    "helpfulDownVotes": ["helpful_votes_down", "helpfulnessDownVotes", "downVotes"],
}

# 其他平台可能出现的单侧互动字段：仅在原 CSV 中出现时原样透传，不映射、不补 0、
# 不参与任何建模计算，也不用于生成 helpfulness_ratio。
OPTIONAL_ENGAGEMENT_COLS = [
    "likes", "likeCount", "like_count", "numLikes",
    "views", "viewCount", "view_count", "numViews",
    "comments", "commentCount", "comment_count", "numComments",
]

# emoji 与符号表情的 Unicode 区段
EMOJI_PATTERN = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF\uFE0F\u200D]"
)


# ===============================================================================
# Step 1 / 第 1 步：环境自检
# ===============================================================================
def check_environment():
    """Step 1：先检查必需依赖是否齐全，再进入耗时的数据与模型阶段。

    参数与实现说明：
      required：9 个必需包，与 requirements.txt 一一对应；
        - pandas / sklearn / matplotlib / openpyxl：表格处理、词频与绘图、Excel 写出
        - sentence_transformers / umap / hdbscan / bertopic：嵌入与主题建模主链路
        - vaderSentiment：星级—文本一致性稳健性诊断
      _module_exists()：用内置 __import__ 逐个试探，比 importlib 更轻量；
        只捕获 ImportError，若包已装但底层 DLL 冲突（如 scipy/numba）仍会照常抛错，
        便于暴露真实环境问题而不是被误报为「未安装」。
      sys.executable：打印当前解释器路径，PyCharm 里能一眼看出是否选错 Conda 环境
        （常见错误是跑进了缺依赖的 base 或 test 环境）。
      raise SystemExit(1)：缺包时直接以退出码 1 结束，并打印一键安装命令。
    """
    required = ["pandas", "sklearn", "sentence_transformers", "umap",
                "hdbscan", "bertopic", "matplotlib", "openpyxl", "vaderSentiment"]
    missing = [m for m in required if not _module_exists(m)]
    if missing:
        print("=" * 60)
        print("Python interpreter:", sys.executable)
        print("Missing packages:", ", ".join(missing))
        print("Install command: pip install " + " ".join(missing))
        print("=" * 60)
        raise SystemExit(1)
    print(f"[1/8] 环境自检通过 / Environment OK | {sys.executable}")


def _module_exists(name):
    """工具函数：试探某个包能否被导入；返回 True/False，不实际绑定变量名。"""
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def wilson_lower_bound(up, down, z=WILSON_Z):
    """计算赞成比例的 Wilson 置信区间下界，用于控制小票数评论的不确定性。

    参数：
      up     : 赞成票数（helpfulUpVotes）
      down   : 反对票数（helpfulDownVotes）
      z=1.96 : 95% 置信水平对应的标准正态分位数，来自配置区 WILSON_Z

    为什么需要它：
      add-one 平滑 (up+1)/(up+down+2) 是 Laplace 继承法则下的后验均值
      （Wilson, 1927, p. 210 原文：'(S+1)/(n+2)'），能避免 0/0 与
      1 赞 0 踩 = 1.000 这类极端值，但不反映票数置信度：1 赞 0 踩与
      500 赞 250 踩几乎同分。Wilson 下限把二项比例的不确定性显式纳入排序，
      票数越少下界压得越低，从而抑制「低票评论靠零踩挤进前列」的小样本偏差
      （Wilson, 1927, pp. 209–210 给出的区间下限公式）。
      低票数下的系统性偏差亦见 Guo et al. (2021, pp. 247–248, 250, 256, 260)：
      其以 Amazon 数据说明投票不足（undervoting）会使单纯赞成比例失真（91.7% 的
      评论票数不超过 10，72.8% 的投票集中在 8.3% 的高票评论），并提出 Beta 先验
      下的迭代贝叶斯概率（IBP）校准方法；本项目仅作主题级描述统计，故采用更轻量
      的 Wilson 下限，而不训练有用性预测模型。

    公式（将原文 t = z²/n 代入并化简）：
      p̂ = up / (up + down), n = up + down，
      (p̂ + z²/(2n) - z·√[(p̂(1-p̂) + z²/(4n))/n]) / (1 + z²/n)
    实现说明：
      n = float(up + down)：先转 float，避免 Python 3 整数除法截断；
      n <= 0 时返回 0.0：零票没有任何证据支持其有用性，不代表评论质量低；
      math.sqrt() 来自顶部标准库导入，只依赖 math 不做额外安装。
    """
    n = float(up + down)
    if n <= 0:
        return 0.0
    p = float(up) / n
    z2 = z * z
    return (p + z2 / (2 * n) - z * math.sqrt((p * (1 - p) + z2 / (4 * n)) / n)) / (1 + z2 / n)


# ===============================================================================
# 文本处理辅助函数 / Text processing helpers
# ===============================================================================
def is_english(text):
    """判定影评是否为英文；仅保留英文语料。

    参数：text — 标题 + 正文拼接后的原始字符串；返回 True / False。
    实现策略（两级降级）：
      1) 首选 langdetect.detect(text)：基于字符 n-gram 的语言识别，短文本也较稳；
         DetectorFactory.seed = 0 固定内部随机种子，保证同一条影评每次判定一致
         （langdetect 默认带随机性，不设种子会导致样本量波动）。
         对空串、纯符号等触发的异常直接忽略，转入启发式分支。
      2) 回退启发式：ASCII 字符占比 > 0.95 且英文功能词密度 >= 0.08。
         功能词集合见 EN_FUNCTION_WORDS（the / and / but / not 等），
         用于区分「全 ASCII 但其实是乱码或代码」与真实英文；
         max(len(text), 1) 防止空文本除零。
    """
    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 0
        try:
            return detect(text) == "en"
        except Exception:
            pass
    except ImportError:
        pass

    ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
    words = [w.strip(".,!?;:\"'()").lower() for w in text.split()]
    if not words:
        return False
    func_ratio = sum(1 for w in words if w in EN_FUNCTION_WORDS) / len(words)
    return ascii_ratio > 0.95 and func_ratio >= 0.08


def clean_for_embedding(text):
    r"""嵌入阶段轻度清洗：仅去除 HTML 标签、URL 与 emoji。

    参数：text — 任意原始文本（先 str() 统一转字符串，避免 NaN 引发类型错误）。
    为什么只做这四步：
      Sentence-BERT 在完整自然句上预训练；删掉 not / no / but / however
      会破坏否定与转折语义（Maas et al., 2011, p. 146），故本阶段
      「不分词、不删停用词、不改大小写与标点」。
    四步正则的含义：
      r"<[^>]+>"             ：匹配 <...> 形式的 HTML 标签，替换为单个空格；
      r"https?://\S+|www\.\S+"：匹配 http(s):// 与 www. 开头的链接，避免网址噪声；
      EMOJI_PATTERN.sub      ：用预编译的 Unicode 区段正则清除表情符号（见配置区）；
      r"\s+"                 ：把连续空白（含换行/制表符）压成单空格，strip() 去首尾空格。
      全部替换为「空格」而非空串，是为了防止相邻词被误粘连（如 "good<br>bad"）。
    """
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = EMOJI_PATTERN.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_domain_stopwords(path=STOPWORDS_PATH):
    """读取外部领域停用词文件 stopwords.txt，返回小写词项集合。

    参数：path — 默认取配置区 STOPWORDS_PATH = "stopwords.txt"。
    为什么独立成文件：影评领域高频词（film / movie / review / really 等）
      在每个主题都会挤占 TOP10 关键词；抽成 txt 后老师可直接查看和增删，
      不必在长脚本里找停用词列表，增删词条也无需修改代码。
    解析规则：encoding="utf-8" 读取；strip() 去首尾空白；
      跳过空行与以 # 开头的说明行；统一 lower() 以匹配已小写化的分词。
    文件缺失时返回空集（与 load_userdict 一致，优雅降级而不中断运行）。
    """
    if not os.path.exists(path):
        return set()
    words = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = line.strip()
            if item and not item.startswith("#"):
                words.add(item.lower())
    return words


def get_english_stopwords():
    """c-TF-IDF 主题词表示阶段使用的停用词表（sklearn 英文 + stopwords.txt 领域词）。

    从 sklearn.feature_extraction.text 导入 ENGLISH_STOP_WORDS（314 个通用英文停用词），
    与 load_domain_stopwords() 返回的 23 个影评领域词做集合并集（|），共 337 个；
    sorted() 排序仅为打印与调试时结果稳定，不影响集合查找。
    注意：此处只影响 Step 5 的 c-TF-IDF 关键词提取，绝不改变 Step 4 的嵌入输入。
    """
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return sorted(set(ENGLISH_STOP_WORDS) | load_domain_stopwords())


def load_userdict(path=USERDICT_PATH):
    """读取英文自定义词典，返回按长度降序排列的词组列表。

    参数：path — 默认取配置区 USERDICT_PATH = "userdict.txt"。
    为什么按长度降序（sorted(..., key=len, reverse=True)）：
      先看长词组（如 "to be or not to be"），再看短词组（如 "Chloe Zhao"），
      避免短词先被替换导致长词组无法整体命中。
    " ".join(item.split())：把连续多个空格折叠为单空格，容忍手工编辑的格式差异。
    词组中的空格在 tokenize_for_representation() 里转为 "_"，
      作为单一词项参与 c-TF-IDF，避免专名被拆散后失去整体语义。
    """
    if not os.path.exists(path):
        return []
    phrases = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = line.strip()
            if item and not item.startswith("#"):
                phrases.append(" ".join(item.split()))
    return sorted(set(phrases), key=len, reverse=True)


def tokenize_for_representation(text, userdict, stopwords):
    """聚类后的英文分词与停用词移除，仅用于 c-TF-IDF 主题词表示。

    参数：
      text      — 已轻度清洗的 embed_doc 字符串；
      userdict  — load_userdict() 返回的长词组优先列表；
      stopwords — get_english_stopwords() 返回的 337 个停用词集合。
    返回：
      (空格分隔的词项串, 本次命中的专名词项列表)；后者仅用于控制台命中统计。

    处理顺序与每步原因：
      1) clean_for_embedding(text).lower()：复用轻度清洗并统一小写，
         使 "Buckley" 与 "buckley" 合并为同一词项；
      2) re.escape + r"\\b...\\b"：用 \\b 词边界保证只在完整词组连续出现时替换，
         避免 "William" 命中 "Williams"；re.escape 防止专名中的特殊字符被当正则；
         re.sub 将词组替换为下划线连接的单词项（如 "jessie buckley" -> "jessie_buckley"），
         这样其中的词不会被后续停用词规则逐词拆散；
      3) r"[^a-z0-9'_\\-\\s]"：只保留小写字母、数字、撇号、下划线、连字符与空白，
         把标点替换为空格；允许 ' 与 - 是为了保留 "hamnet's"、"well-known"；
      4) t.strip("'-")：去掉词首尾残留的引号与连字符；
      5) len(t) >= 2 and t not in stopwords：滤掉单字符噪声与 337 个停用词。
         注意：这是「从关键词表移除」，不是从嵌入输入移除。
    """
    text = clean_for_embedding(text).lower()
    protected = []
    for phrase in userdict:
        token = phrase.lower().replace(" ", "_")
        pattern = r"\b" + re.escape(phrase.lower()) + r"\b"
        if re.search(pattern, text):
            text = re.sub(pattern, " " + token + " ", text)
            protected.append(token)
    text = re.sub(r"[^a-z0-9'_\-\s]", " ", text)
    tokens = [t.strip("'-") for t in text.split()]
    tokens = [t for t in tokens if len(t) >= 2 and t not in stopwords]
    return " ".join(tokens), protected


# ===============================================================================
# Step 2 / 第 2 步：读取数据与列名统一
# ===============================================================================
def scrape_if_needed():
    """Step 2：优先读取本地 CSV；缺失且设置了 APIFY_API_TOKEN 时调用 Apify 抓取。

    设计原因：
      1) 复现优先：本地已有 hamnet_reviews.csv 时直接 pd.read_csv()，
         不联网、不花钱，结果完全稳定，导师或自己重跑不需要 Apify 账号；
      2) 可选在线抓取：os.environ.get("APIFY_API_TOKEN") 读取环境变量中的密钥，
         不把 token 写进代码（避免提交 GitHub 泄露）；仅当本地无 CSV 时才启用；
      3) 延迟导入 apify_client：这是可选依赖，requirements.txt 不强制安装，
         纯本地复现的机器无需安装它。
    Apify 调用参数：
      client.actor(ACTOR_ID).call(run_input=...)：运行已实测可用的 omkar-cloud Actor；
      startUrls 指向《哈姆奈特》IMDb 主页，maxReviewsPerTitle=MAX_ITEMS(2000)
      保证不被默认条数截断（实际约 934 条）；
      client.dataset(run["default_dataset_id"]).iterate_items() 逐条拉取结果集；
      df.to_csv(..., index=False, encoding="utf-8-sig")：不写行号，带 UTF-8 BOM
      以保证 Excel 直接双击打开 CSV 不出现中文乱码（若有中文列）。
    """
    if os.path.exists(CSV_PATH):
        print(f"[2/8] 读取本地数据 / Reading local CSV: {CSV_PATH}")
        return pd.read_csv(CSV_PATH)

    token = os.environ.get("APIFY_API_TOKEN")
    if not token:
        raise FileNotFoundError(
            "未找到 hamnet_reviews.csv，且未设置 APIFY_API_TOKEN。\n"
            "hamnet_reviews.csv not found; no APIFY_API_TOKEN in environment."
        )
    from apify_client import ApifyClient
    print("[2/8] 调用 Apify 抓取 / Fetching reviews via Apify...")
    client = ApifyClient(token)
    run = client.actor(ACTOR_ID).call(
        run_input={"startUrls": [{"url": "https://www.imdb.com/title/tt14905854/"}],
                   "maxReviewsPerTitle": MAX_ITEMS}
    )
    items = list(client.dataset(run["default_dataset_id"]).iterate_items())
    df = pd.DataFrame(items)
    df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    print(f"      已抓取 / Fetched {len(df)} rows -> {CSV_PATH}")
    return df


def normalize_columns(df):
    """将不同爬虫/平台的列名统一为内部标准列名，并报告互动数据可用性。

    参数：df — pd.read_csv() 或 Apify 返回的原始 DataFrame。
    返回：重命名并补齐基础列后的 DataFrame。

    实现逻辑：
      1) 遍历 COLUMN_ALIASES（标准列名 -> 候选列名列表），
         仅当标准列尚不存在时才按候选顺序找第一个匹配列，生成 rename 字典；
         df.rename(columns=rename) 一次性改名，避免逐列赋值产生 SettingWithCopy 警告；
      2) 若没有 id 列，用 submissionDate + text 拼接作合成主键（agg("|".join, axis=1)），
         供后续 drop_duplicates 去重；两者都缺则用行号 df.index.astype(str)；
      3) 文本类列 summary / text / submissionDate 缺失时补空串，
         保证后续字符串拼接不会因 KeyError 中断。
    关键设计（跨平台自适应）：
      赞/踩列缺失时「不再补 0」。补 0 会把「平台没有踩数据」伪装成「零踩」，
      导致 (up+1)/(up+2) 全部虚高成伪比率；这里只用 issubset 判断成对与否并打印，
      是否计算 helpfulness_ratio 由 build_documents_and_labels() 自动判定。
    """
    rename = {}
    for std, candidates in COLUMN_ALIASES.items():
        if std in df.columns:
            continue
        for c in candidates:
            if c in df.columns:
                rename[c] = std
                break
    df = df.rename(columns=rename)
    if "id" not in df.columns:
        key_cols = [c for c in ["submissionDate", "text"] if c in df.columns]
        df["id"] = df[key_cols].astype(str).agg("|".join, axis=1) if key_cols else df.index.astype(str)
    for c in ["summary", "text", "submissionDate"]:
        if c not in df.columns:
            df[c] = ""
    has_votes = {"helpfulUpVotes", "helpfulDownVotes"}.issubset(df.columns)
    print("      列名映射 / Column mapping:", rename if rename else "无需转换 / none needed")
    print("      互动数据 / Engagement:",
          "赞/踩成对，计算 helpfulness_ratio" if has_votes else
          "无成对赞/踩，跳过 helpfulness_ratio（代表评论按 topic_probability 排序）")
    return df


# ===============================================================================
# Step 3 / 第 3 步：去重、英文筛选、情感标注与嵌入输入轻度清洗
# ===============================================================================
def build_documents_and_labels(df):
    """生成轻度清洗的嵌入输入、英文筛选结果与三分类情感标签。

    弱监督情感标签口径：
        1-3 分 = Negative，4-7 分 = Neutral，8-10 分 = Positive。
    依据 Maas et al. (2011, p. 149) 的星级阈值思想扩展为三分类；
    参照 Borgholt et al. (2015) 说明星级与文本情感并不完全等同。

    helpfulness_ratio = (up + 1) / (up + down + 2)，采用 Beta(1,1) 先验下的
    add-one 平滑（即 Laplace 继承法则，Wilson, 1927, p. 210），零投票时为 0.5，
    避免 0/0 与极端比率。该指标仅用于描述统计，不作为情感标签，也不参与主模型
    加权（Zhang et al., 2011；Joyce & Deng, 2019；Kim et al., 2020）。
    为控制小票数偏差，另计算 wilson_lower（95% Wilson 置信区间下界）用于代表
    评论排序，并要求总票数 >= MIN_VOTES_FOR_REPRESENTATIVE；跨平台若缺少任一侧
    投票列，则完全跳过这些指标，代表评论改按 topic_probability 排序。

    逐步处理说明（对应下方代码）：
      1) drop_duplicates(subset="id")：爬虫可能重复抓到同一条影评，先按主键去重；
         .copy() 显式复制，避免后续链式赋值触发 pandas SettingWithCopy 警告；
      2) fillna("")：把标题/正文中的 NaN 转空串，便于字符串拼接；
         (summary + ". " + text).str.strip() 拼接标题与正文，句点分隔保留标题语义；
      3) doc.str.len() >= 30：剔除过短或空内容（IMDb 中存在只有标题或一两词的记录）；
      4) df["doc"].apply(is_english)：逐条语言识别，保证英文模型只编码英文语料；
      5) pd.to_numeric(..., errors="coerce")：将星级强制转数值，无法解析的变 NaN；
         between(1, 10) 舍弃 NaN 与越界值（原始 934 条中有 42 条无星级被剔除）；
      6) pd.cut(bins=[0,3,7,10], labels=[...])：左开右闭分箱，
         1-3 -> Negative，4-7 -> Neutral，8-10 -> Positive；
         .astype(str) 防止出现 pandas Categorical 类型在 Excel/crosstab 中的兼容问题；
      7) 成对投票检查：pd.to_numeric(...).fillna(0).clip(lower=0) 清洗票数，
         clip(lower=0) 防止异常负值；round(3) 保留三位小数；
         zip(up, down) 逐条送入 wilson_lower_bound() 计算置信下界；
      8) embed_doc = doc.apply(clean_for_embedding)：生成嵌入输入，
         只去 HTML/URL/emoji，不分词、不删停用词。
    """
    print("[3/8] 清洗、英文筛选与情感标注 / Cleaning, English filtering, labeling...")
    df = normalize_columns(df)
    n0 = len(df)
    df = df.drop_duplicates(subset="id").copy()
    df["summary"] = df["summary"].fillna("")
    df["text"] = df["text"].fillna("")
    df["doc"] = (df["summary"] + ". " + df["text"]).str.strip()
    df = df[df["doc"].str.len() >= 30].copy()

    before_lang = len(df)
    df = df[df["doc"].apply(is_english)].copy()
    print(f"      非英文剔除 / Non-English removed: {before_lang - len(df)} | "
          f"保留英文 / English kept: {len(df)}")

    df["authorRating"] = pd.to_numeric(df["authorRating"], errors="coerce")
    lo, hi = SENTIMENT_VALID_RANGE
    df = df[df["authorRating"].between(lo, hi)].copy()
    df["sentiment"] = pd.cut(
        df["authorRating"], bins=SENTIMENT_BINS, labels=SENTIMENT_LABELS
    ).astype(str)

    # 只有赞/踩两个字段同时存在时才计算有用性比率；
    # 单侧投票或完全无互动数据时保持列缺省，避免产生伪比率。
    if {"helpfulUpVotes", "helpfulDownVotes"}.issubset(df.columns):
        for c in ["helpfulUpVotes", "helpfulDownVotes"]:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).clip(lower=0)
        df["helpfulness_ratio"] = (
            (df["helpfulUpVotes"] + 1) / (df["helpfulUpVotes"] + df["helpfulDownVotes"] + 2)
        ).round(3)
        df["vote_count"] = df["helpfulUpVotes"] + df["helpfulDownVotes"]
        df["wilson_lower"] = [
            round(wilson_lower_bound(u, d), 3)
            for u, d in zip(df["helpfulUpVotes"], df["helpfulDownVotes"])
        ]

    # 嵌入输入仅做轻度清洗：保留完整自然句与全部功能词。
    df["embed_doc"] = df["doc"].apply(clean_for_embedding)
    print("      嵌入输入示例 / Embedding input sample:")
    print("        RAW   :", df["doc"].iloc[0][:110].replace("\n", " "))
    print("        LIGHT :", df["embed_doc"].iloc[0][:110])
    print(f"      原始 {n0} 条 -> 有效 {len(df)} 条 | 情感分布 / Sentiment:")
    print(df["sentiment"].value_counts().to_string())
    return df


# ===============================================================================
# Step 4 / 第 4 步：生成并保存文档词向量
# 词向量单独落盘为 data/embeddings.npy，避免重复编码；缓存与当前语料 id 严格对齐。
# ===============================================================================
def load_or_generate_embeddings(df):
    """生成或加载文档向量，并保存嵌入输入与元数据。

    为什么把词向量单独落盘为 data/embeddings.npy：
      1) 可审查：老师可直接看到「原始文本 -> embedding_input.txt -> embeddings.npy」
         这一中间过程，证明不是跳过向量直接跑聚类；
      2) 省时：Sentence-BERT 编码 892 条约需 1 分钟，调 UMAP/HDBSCAN 参数时
         直接复用缓存，不必每次重新编码；
      3) 防错配：缓存校验要求「行数相同 + id 顺序完全一致 + 维度相同」三条同时成立，
         只要换了 CSV 或过滤条件变化就自动重新生成，避免向量与标签错位。

    参数与库说明：
      SentenceTransformer(MODEL_NAME)：加载 all-MiniLM-L6-v2（英文，384 维，
        默认最大序列长度 256 token），首次运行会经 HF_ENDPOINT 镜像下载模型权重；
      embedder.encode(df["embed_doc"].tolist(), show_progress_bar=True)：
        输入是轻度清洗后的自然句列表，返回 (N, 384) 向量；
      np.asarray(..., dtype="float32")：统一为 float32 以节省一半内存且兼容 UMAP/HDBSCAN；
      np.save / np.load：NumPy 二进制格式，读写快、保留浮点精度；
      embedder.get_sentence_embedding_dimension()：从模型自身读取维度用于缓存校验，
        换模型时即使缓存文件还在也会因维度不符而失效；
      time.time()：记录编码耗时；
      encoding="utf-8-sig"：写 CSV 带 BOM，Excel 双击打开不乱码。
    """
    from sentence_transformers import SentenceTransformer

    os.makedirs(DATA_DIR, exist_ok=True)
    embedder = SentenceTransformer(MODEL_NAME)

    cache_ok = False
    if os.path.exists(EMBEDDINGS_PATH) and os.path.exists(META_PATH):
        try:
            cached = np.load(EMBEDDINGS_PATH)
            cached_ids = pd.read_csv(META_PATH)["id"].astype(str).tolist()
            cache_ok = (cached.shape[0] == len(df)
                        and cached_ids == df["id"].astype(str).tolist()
                        and cached.shape[1] == embedder.get_sentence_embedding_dimension())
        except Exception:
            cache_ok = False

    if cache_ok:
        embeddings = np.load(EMBEDDINGS_PATH)
        print(f"[4/8] 复用已生成的词向量 / Loaded precomputed embeddings: "
              f"{EMBEDDINGS_PATH} {embeddings.shape}")
    else:
        print(f"[4/8] 生成词向量 / Generating embeddings with {MODEL_NAME} "
              f"({len(df)} docs)...")
        t0 = time.time()
        # 输入为轻度清洗文本 embed_doc，不分词、不删停用词。
        embeddings = np.asarray(
            embedder.encode(df["embed_doc"].tolist(), show_progress_bar=True),
            dtype="float32",
        )
        np.save(EMBEDDINGS_PATH, embeddings)
        print(f"      已保存 / Saved {EMBEDDINGS_PATH} | shape={embeddings.shape} | "
              f"{time.time() - t0:.1f}s")

    with open(RAW_DOCS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(df["doc"].tolist()))
    with open(EMBED_INPUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(df["embed_doc"].tolist()))
    meta_cols = [c for c in ["id", "submissionDate", "authorRating", "sentiment",
                             "helpfulUpVotes", "helpfulDownVotes", "helpfulness_ratio",
                             "vote_count"] if c in df.columns]
    df[meta_cols].to_csv(META_PATH, index=False, encoding="utf-8-sig")
    print(f"      过程文件 / Intermediate files: {RAW_DOCS_PATH}, "
          f"{EMBED_INPUT_PATH}, {META_PATH}")
    return embedder, embeddings


# ===============================================================================
# Step 5 / 第 5 步：英文分词与停用词移除（聚类之后、c-TF-IDF 之前）
# ===============================================================================
def tokenize_corpus(df, userdict):
    """Step 5：基于 userdict、stopwords.txt 与词边界规则完成分词。

    参数：
      df       — 已含 embed_doc 列的影评表；
      userdict — load_userdict() 返回的专名词组列表（按长度降序）。
    返回：tokenized — 与 df 行一一对应的「空格分隔词项」字符串列表。

    为什么放在聚类之后、c-TF-IDF 之前：
      聚类使用 Step 4 的 embeddings.npy（输入为自然句，未分词、未删停用词）；
      本步产出的 tokenized_docs 只作为 model.fit_transform() 的第一个参数进入
      c-TF-IDF，用于给已形成的簇提取关键词，不参与距离计算与主题归属。

    实现说明：
      stopwords = set(get_english_stopwords())：转 set 以 O(1) 查找，
        来源为 sklearn 314 词 + stopwords.txt 23 词 = 337 词；
      for doc in df["embed_doc"]：逐条调用 tokenize_for_representation()；
      f.write("\\n".join(tokenized))：一行一条文档，与 data/embedding_input.txt、
        data/embeddings.npy 行序严格对应，便于核对；
      pd.Series(all_protected).value_counts()：统计专名命中次数，打印供检查
        userdict.txt 是否真正生效（例如 Chloe Zhao / Jessie Buckley）。
    """
    print("[5/8] 分词与停用词移除 / Tokenization and stop-word removal...")
    stopwords = set(get_english_stopwords())
    tokenized, all_protected = [], []
    for doc in df["embed_doc"]:
        toks, protected = tokenize_for_representation(doc, userdict, stopwords)
        tokenized.append(toks)
        all_protected.extend(protected)

    with open(TOKENIZED_DOCS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(tokenized))
    hits = pd.Series(all_protected).value_counts().to_dict() if all_protected else {}
    print(f"      自定义词典 / Userdict: {len(userdict)} 条，命中 {len(all_protected)} 次")
    if hits:
        print("      专名词项 / Protected terms:", hits)
    print(f"      停用词 / Stop words: {len(stopwords)} "
          f"(sklearn English + {len(load_domain_stopwords())} domain terms from stopwords.txt)")
    print("      分词示例 / Tokenized sample:")
    print("        INPUT :", df["embed_doc"].iloc[0][:100])
    print("        TOKENS:", tokenized[0][:100])
    return tokenized


# ===============================================================================
# Step 6 / 第 6 步：UMAP 降维、HDBSCAN 聚类与 c-TF-IDF 主题表示
# ===============================================================================
def fit_topic_model(df, tokenized_docs, embedder, embeddings):
    """Step 6：数据驱动主题建模（未使用 seed_topic_list，不预设主题）。

    参数：
      df            — 含 id/星级/情感等元数据的影评表，函数会向其写入 topic 等列；
      tokenized_docs— Step 5 的分词结果，仅用于 c-TF-IDF 关键词提取；
      embedder      — Step 4 加载的 SentenceTransformer 对象；
      embeddings    — Step 4 的 (892, 384) 文档向量矩阵，聚类的唯一数据输入。
    返回：(df, model)

    执行顺序（对应 BERTopic 的四阶段架构，Grootendorst, 2022, PDF p. 1）：
      1) UMAP 对预计算文档向量降维（384 维 → 5 维）；
      2) HDBSCAN 基于密度聚类，低密度文档标为 -1（噪声，非错误）；
      3) CountVectorizer 对已分词文本计数，c-TF-IDF 提取各主题 TOP10 关键词；
      4) nr_topics=8 通过层次合并把相近小簇收敛为可解释的主题数（实测 7 个）。

    为什么各组件都显式构造而不是直接用 BERTopic 默认参数：
      参数集中写在 PARAMETERS 字典，既驱动建模又导出到 Excel 的 Hyperparameters
      工作表，保证「代码实际跑的值」与「论文报告的值」完全一致，便于复现与调参。
      注意：传入自定义 hdbscan_model 时，BERTopic 0.16.4 的 min_topic_size
      参数不生效，实际最小簇大小由 HDBSCAN(min_cluster_size=10) 控制。
    """
    print("[6/8] 训练 BERTopic / UMAP + HDBSCAN + c-TF-IDF...")
    from umap import UMAP
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from bertopic import BERTopic

    # --- UMAP：非线性降维，把 384 维语义向量压到 5 维供密度聚类 ---
    # n_neighbors=15：邻域大小，控制局部/全局结构权衡（BERTopic 官方默认）；
    # n_components=5：降维目标维度，与 BERTopic 官方默认一致；
    # min_dist=0.0：同类点压得更紧，显著减少离群值（UMAP 默认 0.1 会使噪声大增）；
    # metric="cosine"：高维语义向量更适合用余弦相似度衡量方向相近性；
    # random_state=42：固定随机种子，保证重跑得到同一批主题与噪声比例。
    umap_model = UMAP(
        n_neighbors=PARAMETERS["umap_n_neighbors"],
        n_components=PARAMETERS["umap_n_components"],
        min_dist=PARAMETERS["umap_min_dist"],
        metric=PARAMETERS["umap_metric"],
        random_state=PARAMETERS["umap_random_state"],
    )
    # --- HDBSCAN：基于密度的层次聚类，无需预先指定簇数 ---
    # min_cluster_size=10：一个簇至少 10 条评论，避免为小样本强行切碎片主题；
    # metric="euclidean"：作用在 UMAP 降维后的 5 维空间（UMAP 输出已保距）；
    # cluster_selection_method="eom"：excess of mass，倾向选出稳定大簇（leaf 更细）；
    # prediction_data=True：保留预测数据，BERTopic 才能计算 topic_probability，
    #   供跨平台的代表评论排序降级使用。
    hdbscan_model = HDBSCAN(
        min_cluster_size=PARAMETERS["hdbscan_min_cluster_size"],
        metric=PARAMETERS["hdbscan_metric"],
        cluster_selection_method=PARAMETERS["hdbscan_cluster_selection_method"],
        prediction_data=PARAMETERS["hdbscan_prediction_data"],
    )
    # --- CountVectorizer：只做词项计数，停用词已在 Step 5 移除 ---
    # ngram_range=(1, 2)：同时抽取单词与二元词组，保留专名搭配；
    # min_df=2：词项至少出现在 2 篇合并文档中，过滤偶发拼写错误；
    # lowercase=False：Step 5 已统一小写，避免重复转换；
    # token_pattern：允许撇号、下划线与连字符，保住 jessie_buckley、hamnet's 等词项。
    vectorizer_model = CountVectorizer(
        ngram_range=(1, 2),
        min_df=PARAMETERS["vectorizer_min_df"],
        lowercase=False,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9'_\-]*\b",
    )
    # --- BERTopic 组装 ---
    # language="english"：与英文停用词及英文词典一致；
    # embedding_model=embedder：传入已加载模型对象，避免 fit_transform 时再次下载；
    # nr_topics=8：不设时本语料直接出 12 个非噪声簇（其中 6 个仅 11-20 条且关键词重复），
    #   设为 8 后相近小簇被合并为 7 个语义完整主题，噪声从 324 条降至 228 条；
    # verbose=True：打印主题合并与收敛日志，便于核对。
    model = BERTopic(
        language="english",
        embedding_model=embedder,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        nr_topics=PARAMETERS["nr_topics"],
        verbose=True,
    )
    # 聚类仅依赖预计算的 embeddings；tokenized_docs 仅进入 c-TF-IDF 表示阶段。
    # 返回值：topics 为每条文档的簇编号（-1 表示噪声）；probs 为文档-主题归属概率。
    topics, probs = model.fit_transform(tokenized_docs, embeddings)
    df["topic"] = topics
    df["topic_probability"] = probs if probs is not None else [None] * len(df)
    df["topic_name"] = df["topic"].map(
        lambda t: FINAL_TOPIC_NAMES.get(t, "Unassigned (Noise)" if t == -1 else f"Topic {t}")
    )
    print("      UMAP(15, 5, min_dist=0.0, cosine, seed=42) | "
          "HDBSCAN(min_cluster_size=10, eom) | nr_topics=8")
    return df, model


# ===============================================================================
# Step 7 / 第 7 步：噪声诊断与结果汇总
# ===============================================================================
def noise_diagnostic(df):
    """检验 -1 噪声文档在情感分布、平均星级与平均词数上是否存在系统性偏差。

    为什么需要这张表：
      HDBSCAN 把低密度离群文档标为 -1（Grootendorst, 2022, PDF p. 3），
      保留 -1 而不强行归类是保守做法，但必须说明这批文档不是「被系统性剔除的
      某一类情感」。本表把 -1 组、已归类组、全体样本三组并列对比。

    实现说明：
      groups：三个 (组名, 布尔行掩码) 元组；pd.Series([True]*len(df), index=df.index)
        构造「全选」掩码，保证三组都基于同一索引；
      sub["sentiment"].value_counts()：统计三分类计数，dist.get(标签, 0) 避免某类缺失报错；
      sub["doc"].str.split().str.len().mean()：按空白切词后求平均词数，
        用于检验噪声是否集中在「太短/没信息量」的评论；
      返回 DataFrame，直接写入 Excel 的 Noise_Diagnostic 工作表。
    """
    groups = [
        ("Topic -1 (noise)", df["topic"] == -1),
        ("Assigned topics", df["topic"] != -1),
        ("All reviews", pd.Series([True] * len(df), index=df.index)),
    ]
    rows = []
    for label, mask in groups:
        sub = df[mask]
        dist = sub["sentiment"].value_counts()
        rows.append({
            "Group": label,
            "Reviews": len(sub),
            "Share (%)": round(len(sub) / len(df) * 100, 1),
            "Negative (%)": round(dist.get("Negative", 0) / len(sub) * 100, 1),
            "Neutral (%)": round(dist.get("Neutral", 0) / len(sub) * 100, 1),
            "Positive (%)": round(dist.get("Positive", 0) / len(sub) * 100, 1),
            "Mean Rating": round(sub["authorRating"].mean(), 2),
            "Mean Word Count": round(sub["doc"].str.split().str.len().mean(), 1),
        })
    return pd.DataFrame(rows)


def sentiment_consistency_diagnostic(df):
    """用 VADER 对影评文本独立打分，检验星级弱监督标签与文本情感的一致性。

    星级衡量的是观众对影片的「整体评价」，而文本情感往往同时包含对表演、节奏、
    摄影等不同维度的局部判断，二者并不必然一致（Borgholt et al., 2015）。
    这里以规则型情感工具 VADER（Hutto & Gilbert, 2014, pp. 216, 224）对全文
    compound 分数按 ±0.05 阈值分为三档，与星级三分类做交叉表，作为稳健性检验
    而非替代标签：
      - 不改动 sentiment 列，不参与 BERTopic 聚类与主题×情感交叉表；
      - 仅输出一致率、冲突比例与冲突样例，供论文方法部分报告代理标签的边界。

    参数：df — 已含 sentiment 与 doc 列的影评表，函数会追加 vader_compound、
      vader_sentiment 两列。返回：(consistency_table, conflict_examples)。

    实现说明：
      SentimentIntensityAnalyzer()：VADER 规则型分析器，无需训练语料，
        内置效价词典与否定/加强/转折等规则；polarity_scores(str(t)) 返回
        pos/neu/neg/compound 四项，其中 compound 是归一化到 [-1, 1] 的综合分；
      np.where(条件, "Positive", np.where(条件, "Negative", "Neutral"))：
        嵌套向量化分档，等价于 >= +0.05 正、<= -0.05 负、其余中性；
        阈值 ±0.05 来自 Hutto & Gilbert (2014, p. 224) 原文；
      groups：额外给出「Positive & Negative stars」两极子集，因为 VADER 几乎不判 Neutral；
      agreement = (sub["sentiment"] == sub["vader_sentiment"]).mean() * 100：
        布尔序列求均值即一致率百分比；
      冲突样例：分别取「高星但文本负面」按 compound 升序最极端的 5 条、
        「低星但文本正面」按 compound 降序最极端的 5 条，pd.concat 合并；
        str[:300] 截断正文便于在 Excel 中浏览。

    局限：VADER 面向社交媒体短文本，本语料约 200 词的影评中评价性词汇密集，
    compound 很少落在 ±0.05 之间（Neutral 不足 1%），因此「4–7 星中性」这一类
    天然无法与 VADER 对齐；两极子集的一致率更适合作为代理标签效度的参考，
    不宜解释为人工标注金标准。
    """
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    df["vader_compound"] = [
        round(analyzer.polarity_scores(str(t))["compound"], 3) for t in df["doc"]
    ]
    df["vader_sentiment"] = np.where(
        df["vader_compound"] >= VADER_POS_THRESHOLD, "Positive",
        np.where(df["vader_compound"] <= VADER_NEG_THRESHOLD, "Negative", "Neutral"),
    )

    groups = [
        ("Negative", df["sentiment"] == "Negative"),
        ("Neutral", df["sentiment"] == "Neutral"),
        ("Positive", df["sentiment"] == "Positive"),
        ("Positive & Negative stars", df["sentiment"].isin(["Positive", "Negative"])),
        ("All reviews", pd.Series([True] * len(df), index=df.index)),
    ]
    rows = []
    for label, mask in groups:
        sub = df[mask]
        dist = sub["vader_sentiment"].value_counts()
        agreement = (sub["sentiment"] == sub["vader_sentiment"]).mean() * 100
        rows.append({
            "Star_Label": label,
            "Reviews": len(sub),
            "VADER_Negative (%)": round(dist.get("Negative", 0) / len(sub) * 100, 1),
            "VADER_Neutral (%)": round(dist.get("Neutral", 0) / len(sub) * 100, 1),
            "VADER_Positive (%)": round(dist.get("Positive", 0) / len(sub) * 100, 1),
            "Agreement (%)": round(agreement, 1),
            "Conflict (%)": round(100 - agreement, 1),
        })
    consistency_table = pd.DataFrame(rows)

    # 抽取两类最典型的冲突样本：高星但文本负面、低星但文本正面，各 5 条
    pos_star_neg_text = df[(df["sentiment"] == "Positive") &
                           (df["vader_sentiment"] == "Negative")].sort_values("vader_compound").head(5)
    neg_star_pos_text = df[(df["sentiment"] == "Negative") &
                           (df["vader_sentiment"] == "Positive")].sort_values(
        "vader_compound", ascending=False).head(5)
    conflicts = pd.concat([pos_star_neg_text, neg_star_pos_text], ignore_index=True)
    example_cols = ["id", "authorRating", "sentiment", "vader_compound", "vader_sentiment", "doc"]
    conflict_examples = conflicts[example_cols].copy()
    conflict_examples["doc"] = conflict_examples["doc"].str[:300]
    return consistency_table, conflict_examples


def topic_helpfulness_table(df, valid_topics):
    """按主题汇总读者投票，识别「评论量大但反对票也多」的主题。

    Weighted_Ratio = (Σup + 1) / (Σup + Σdown + 2) 按主题总票数聚合，
    比逐条 helpfulness_ratio 的算术均值更稳健；Downvote_Share 为反对票占比；
    Wilson_Lower_Bound 为按主题总票数计算的 95% 置信下界，用以控制主题票数差异。
    该表仅作描述性补充，不参与主题划分与情感判定。
    仅在平台提供成对赞/踩数据时调用。

    参数：df — 含 topic、helpfulUpVotes、helpfulDownVotes 的影评表；
      valid_topics — 非 -1 主题编号列表（来自 model.get_topic_info()）。
    返回：主题级汇总 DataFrame。

    列含义与计算方式：
      Total_Up / Total_Down：sub["..."].sum() 汇总该主题全部评论的票数；
      Mean_Helpfulness_Ratio：逐条比率的算术均值，受零票评论平滑值 0.5 影响；
      Weighted_Helpfulness_Ratio = (Σup+1)/(Σup+Σdown+2)：按主题总票数聚合，
        相当于把该主题整体当作一条评论来计算平滑比率，不被单条零票稀释；
      Wilson_Lower_Bound：把主题总票数送入 wilson_lower_bound()，
        票数越少的主题下界越低，便于在主题间作保守比较；
      Downvote_Share (%)：down / total * 100，total=0 时返回 None 而非除零。
    """
    rows = []
    for t in valid_topics:
        sub = df[df["topic"] == t]
        up = int(sub["helpfulUpVotes"].sum())
        down = int(sub["helpfulDownVotes"].sum())
        total = up + down
        rows.append({
            "Topic": t,
            "Assigned Label": FINAL_TOPIC_NAMES.get(t, f"Topic {t}"),
            "Reviews": len(sub),
            "Total_Up": up,
            "Total_Down": down,
            "Mean_Helpfulness_Ratio": round(sub["helpfulness_ratio"].mean(), 3),
            "Weighted_Helpfulness_Ratio": round((up + 1) / (total + 2), 3),
            "Wilson_Lower_Bound": round(wilson_lower_bound(up, down), 3),
            "Downvote_Share (%)": round(down / total * 100, 1) if total > 0 else None,
        })
    return pd.DataFrame(rows)


def pick_representative_reviews(df, topic, n=3):
    """挑选某主题的代表评论，按平台可用证据自动降级且无额外开关。

    有成对赞/踩时：优先在总票数 >= MIN_VOTES_FOR_REPRESENTATIVE 的评论中按
    Wilson 置信下限降序（同分按总票数降序），避免零票/低票评论靠平滑值占优；
    若门槛内不足 n 条，再依次放宽到 >= 1 票、零票评论（按 topic_probability）。
    无成对赞/踩时：按 BERTopic 的 topic_probability（文档归属该主题的概率）降序。

    参数：
      df    — 含 topic 列的影评表；
      topic — 目标主题编号；
      n=3   — 需要的代表评论条数。
    返回：该主题的 n 条代表评论（DataFrame 子集）。

    实现说明（三级降级，无需任何开关）：
      pool = df[df["topic"] == topic]：先限定在目标主题内；
      {"wilson_lower", "vote_count"}.issubset(df.columns)：判断平台是否提供成对投票，
        这是跨平台自适应的分流条件；
      sort_values(["wilson_lower", "vote_count"], ascending=False)：
        多列排序，先按 Wilson 下限降序，同分再按总票数降序；
      pd.concat([voted, low, rest], ignore_index=True).head(n)：
        按「高票门槛 -> 低票 -> 零票」的优先级拼接，不足时逐级补足；
      topic_probability 是 BERTopic 自带的文档-主题归属概率，任何平台都有，
        因此在无投票数据时是最稳的通用排序依据。
    """
    pool = df[df["topic"] == topic]
    if {"wilson_lower", "vote_count"}.issubset(df.columns):
        voted = pool[pool["vote_count"] >= MIN_VOTES_FOR_REPRESENTATIVE].sort_values(
            ["wilson_lower", "vote_count"], ascending=False
        )
        if len(voted) >= n:
            return voted.head(n)
        low = pool[(pool["vote_count"] >= 1) &
                   (pool["vote_count"] < MIN_VOTES_FOR_REPRESENTATIVE)].sort_values(
            ["wilson_lower", "vote_count"], ascending=False
        )
        if len(voted) + len(low) >= n:
            return pd.concat([voted, low], ignore_index=True).head(n)
        rest = pool[pool["vote_count"] < 1].sort_values(
            "topic_probability", ascending=False
        )
        return pd.concat([voted, low, rest], ignore_index=True).head(n)
    return pool.sort_values("topic_probability", ascending=False).head(n)


def make_heatmap(crosstab, path):
    """生成英文主题×情感热力图（行百分比），保存为 150 dpi PNG。

    参数：
      crosstab — pd.crosstab(..., normalize="index").mul(100).round(1) 的结果，
                 每行是某主题下三分类情感的百分比（合计约 100%）；
      path     — 输出路径 HEATMAP_PATH。
    实现说明：
      matplotlib.use("Agg")：必须在 pyplot 导入前设置无头后端，
        使脚本在 PyCharm/无显示器服务器中也能保存图片而不弹窗；
      ax.imshow(crosstab.values, cmap="YlGnBu", aspect="auto")：绘制矩阵，
        蓝绿配色对英文标签友好（此前中文标签在默认字体下出现方框，故全图英文）；
      ax.set_xticks / set_yticks + set_xticklabels / set_yticklabels：
        用行列名替换默认数字刻度；
      ax.text(..., color="black" if v < 60 else "white")：
        按数值深浅切换字色，保证深浅底色上均可读；
      fig.colorbar(..., fraction=0.046, pad=0.04)：右侧色标，比例与间距微调；
      plt.tight_layout() + dpi=150 + plt.close()：防裁切、保证清晰度并释放内存。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(crosstab.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(crosstab.columns)))
    ax.set_xticklabels(crosstab.columns)
    ax.set_yticks(range(len(crosstab.index)))
    ax.set_yticklabels(crosstab.index)
    for i in range(crosstab.shape[0]):
        for j in range(crosstab.shape[1]):
            v = crosstab.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    color="black" if v < 60 else "white")
    ax.set_title("Hamnet IMDb Reviews: Topic x Sentiment (%)")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Topic")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_static_charts(model, topic_table, df):
    """用 matplotlib 生成三张静态 PNG（不依赖 kaleido），便于直接插入 Word。

    - topic_sentiment_heatmap.png : 主题 × 三分类情感行百分比（由 make_heatmap 生成）
    - topic_keywords_barchart.png : 各主题 TOP5 c-TF-IDF 关键词得分
    - topic_sizes.png             : 各主题评论数（含 -1 噪声）

    为什么单独用 matplotlib 而不依赖 kaleido：
      Plotly 导出 PNG 需要浏览器驱动 kaleido，安装易受网络与版本影响；
      三张静态图用 matplotlib 直接绘制「不依赖额外可选依赖」，插 Word 最稳。

    参数：
      model      — 训练好的 BERTopic 模型，用 get_topic(t) 取关键词与得分；
      topic_table— 主题汇总表，提供有效主题编号列表；
      df         — 含 topic 列的影评表，用于统计主题规模。
    实现说明：
      图 2：cols=2 两列子图，np.ceil(len(topics)/cols) 算所需行数；
        np.atleast_1d(axes).ravel() 把二维 axes 拉平便于 zip 遍历；
        model.get_topic(t)[:5] 返回 (词, c-TF-IDF 得分) 列表，
        [::-1] 反转使水平条形图的最高分排在最上方；
        axes[len(topics):] 中多余子图 axis("off") 隐藏；
      图 3：labels/sizes 在有效主题后追加 "Topic -1 (Noise)"，
        颜色列表中噪声用灰色 "#b0b0b0" 区分；
        ax.text(..., v+5) 在柱顶标出计数；rotation=30 防止 x 轴标签重叠。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(IMAGES_DIR, exist_ok=True)
    topics = topic_table["Topic"].tolist()

    # 图 2：各主题 TOP5 关键词，按 c-TF-IDF 贡献度排序
    cols = 2
    rows = int(np.ceil(len(topics) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, t in zip(axes, topics):
        pairs = model.get_topic(t)[:5]
        words = [w for w, _ in pairs][::-1]
        scores = [s for _, s in pairs][::-1]
        ax.barh(words, scores, color="#3b7ea1")
        ax.set_title(f"Topic {t}: {FINAL_TOPIC_NAMES.get(t, f'Topic {t}')}", fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes[len(topics):]:
        ax.axis("off")
    fig.suptitle("Top 5 c-TF-IDF Keywords by Topic", fontsize=12)
    plt.tight_layout()
    plt.savefig(KEYWORDS_CHART_PATH, dpi=150)
    plt.close()

    # 图 3：各主题文档量，-1 噪声用灰色单独标出
    labels = [f"Topic {t}" for t in topics] + ["Topic -1 (Noise)"]
    sizes = [int((df["topic"] == t).sum()) for t in topics] + [int((df["topic"] == -1).sum())]
    colors = ["#3b7ea1"] * len(topics) + ["#b0b0b0"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(labels, sizes, color=colors)
    for b, v in zip(bars, sizes):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, str(v), ha="center", fontsize=9)
    ax.set_ylabel("Number of Reviews")
    ax.set_title("Document Count per Topic (incl. Unassigned Noise)")
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    plt.tight_layout()
    plt.savefig(TOPIC_SIZES_PATH, dpi=150)
    plt.close()


# ===============================================================================
# Step 8 / 第 8 步：导出结果与可视化
# ===============================================================================
def save_visualizations(model, tokenized_docs, df):
    """保存 Plotly 交互图到 results/<SOURCE_NAME>/html/；若已装 kaleido 则另存 PNG。

    参数：
      model         — 训练好的 BERTopic 模型；
      tokenized_docs— Step 5 分词文本，供层次主题与时间趋势计算；
      df            — 含 submissionDate 列的影评表，用于时间分箱。
    返回：saved — 实际成功写出的相对路径列表，供 main() 打印。

    实现说明：
      kaleido：可选依赖，try/except ImportError 实现「有则额外出 PNG，无则只出 HTML」，
        不让可选包缺失中断主流程；
      内部闭包 _write(fig, stem)：统一写 HTML（fig.write_html 内嵌 plotly.js，
        单个文件可离线双击打开）并记录路径；若 has_kaleido 则再写 PNG（scale=1.5 提清晰度）；
      四张图各自 try/except：某张图因数据条件不满足而失败时只打印 [skip]，
        其余图照常保存；
        - visualize_barchart(top_n_topics=10)：TOP10 主题关键词条形图；
        - visualize_topics()：UMAP 二维主题地图（含 -1 噪声位置）；
        - hierarchical_topics(tokenized_docs) + visualize_hierarchy()：主题层次聚类树；
        - topics_over_time(tokenized_docs, ym[ok].tolist(), nr_bins=8)：
          先把 submissionDate 用 pd.to_datetime(..., errors="coerce") 转日期，
          dt.to_period("M").astype(str) 取年月字符串；有效日期 > 60 条才绘制，
          nr_bins=8 把时间轴切成 8 段以观察上映初期、奖项季与长尾变化。
    """
    os.makedirs(HTML_DIR, exist_ok=True)
    saved = []
    # kaleido 为可选依赖：安装后每个交互图会同步导出一份静态 PNG 到 images/。
    try:
        import kaleido  # noqa: F401
        has_kaleido = True
    except ImportError:
        has_kaleido = False

    def _write(fig, stem):
        fig.write_html(os.path.join(HTML_DIR, stem + ".html"))
        saved.append(os.path.join("html", stem + ".html"))
        if has_kaleido:
            try:
                fig.write_image(os.path.join(IMAGES_DIR, stem + ".png"), scale=1.5)
                saved.append(os.path.join("images", stem + ".png"))
            except Exception as e:
                print(f"      [skip] {stem}.png:", type(e).__name__)

    try:
        # 图 1：TOP10 主题关键词条形图
        _write(model.visualize_barchart(top_n_topics=10), "topic_barchart")
    except Exception as e:
        print("      [skip] barchart:", type(e).__name__)
    try:
        # 图 2：UMAP 二维主题距离地图（含 -1 噪声簇）
        _write(model.visualize_topics(), "topic_map")
    except Exception as e:
        print("      [skip] topic map:", type(e).__name__)
    try:
        # 图 3：基于词项余弦距离的主题层次树
        ht = model.hierarchical_topics(tokenized_docs)
        _write(model.visualize_hierarchy(hierarchical_topics=ht), "topic_hierarchy")
    except Exception as e:
        print("      [skip] hierarchy:", type(e).__name__)
    try:
        # 图 4：按年月分箱的动态主题趋势；errors="coerce" 把非法日期转 NaT
        ym = pd.to_datetime(df["submissionDate"], errors="coerce").dt.to_period("M").astype(str)
        ok = ym.notna() & (ym != "NaT")
        if ok.sum() > 60:   # 有效日期太少则跳过，避免趋势图无意义
            tot = model.topics_over_time(tokenized_docs, ym[ok].tolist(), nr_bins=8)
            _write(model.visualize_topics_over_time(tot), "topics_over_time")
    except Exception as e:
        print("      [skip] topics_over_time:", type(e).__name__)
    return saved


def main():
    """主流程：按 Step 1 -> Step 8 顺序串起全部函数，并导出 Excel、PNG 与交互 HTML。

    执行顺序与数据流：
      CSV + userdict.txt + stopwords.txt
        -> Step 1 环境自检 -> Step 2 读数据 -> Step 3 清洗标注
        -> Step 4 词向量 embeddings.npy -> Step 5 分词 tokenized_docs
        -> Step 6 BERTopic 主题簇 -> Step 7 交叉表与三项诊断
        -> Step 8 导出 8 张工作表 + 3 张静态图 + 4 张交互图
    """
    # 输出目录统一创建：过程文件在 data/，最终成果在 results/<SOURCE_NAME>/
    # exist_ok=True 表示目录已存在时不报错，保证重复运行幂等。
    for d in (DATA_DIR, RESULTS_DIR, IMAGES_DIR, HTML_DIR):
        os.makedirs(d, exist_ok=True)

    # Step 1–6：严格按「原始文本 -> 嵌入 -> UMAP/HDBSCAN -> 分词去停用词 -> c-TF-IDF」
    # 的顺序执行。嵌入输入绝不先分词或删停用词，以保留否定与转折语义。
    check_environment()                                          # Step 1
    df = scrape_if_needed()                                      # Step 2
    df = build_documents_and_labels(df)                          # Step 3
    embedder, embeddings = load_or_generate_embeddings(df)       # Step 4
    userdict = load_userdict()                                   # Step 5
    tokenized_docs = tokenize_corpus(df, userdict)
    df, model = fit_topic_model(df, tokenized_docs, embedder, embeddings)  # Step 6

    # ---------------------------------------------------------------------------
    # Step 7：主题×情感交叉表、主题关键词与代表评论、三项诊断
    # ---------------------------------------------------------------------------
    print("[7/8] 汇总主题、情感交叉表与诊断 / Summarizing results...")
    # get_topic_info()：BERTopic 自带主题总表，含 Topic 编号与 Count 文档量；
    # 剔除 -1（噪声）后得到参与解读的有效主题列表。
    topic_info = model.get_topic_info()
    valid_topics = [t for t in topic_info["Topic"] if t != -1]
    print(topic_info[["Topic", "Count", "Name"]].to_string(index=False))

    # pd.crosstab(..., normalize="index")：按行归一，使每主题内三分类百分比合计 100%，
    # 便于比较不同规模主题的情感构成；mul(100).round(1) 转为百分数并保留一位小数。
    sub = df[df["topic"] != -1]
    ct = pd.crosstab(sub["topic"], sub["sentiment"], normalize="index").mul(100).round(1)
    for c in ["Negative", "Neutral", "Positive"]:
        if c not in ct.columns:      # 某类情感在某主题为 0 时补列，保证列顺序固定
            ct[c] = 0.0
    ct = ct[["Negative", "Neutral", "Positive"]]
    ct.index = [f"Topic {t}" for t in ct.index]   # 行标签加 "Topic " 前缀便于读图
    make_heatmap(ct, HEATMAP_PATH)

    # 平台自适应：只有成对赞/踩时才有 helpfulness_ratio 与 Wilson 下限列。
    has_votes = "helpfulness_ratio" in df.columns
    example1_label = ("Example 1 (highest Wilson lower bound)" if has_votes
                      else "Example 1 (representative)")
    rows = []
    for t in valid_topics:
        # model.get_topic(t)[:10]：按 c-TF-IDF 贡献度降序返回该主题 TOP10 (词, 得分)
        words = [w for w, _ in model.get_topic(t)[:10]]
        # 代表评论不再按原始比率挑，改由 pick_representative_reviews() 做三级降级
        sample = pick_representative_reviews(df, t, n=3)
        rows.append({
            "Topic": t,
            # 预设主题标签优先，未在 FINAL_TOPIC_NAMES 中的主题退回自动编号
            "Assigned Label": FINAL_TOPIC_NAMES.get(t, f"Topic {t}"),
            "Reviews": int((df["topic"] == t).sum()),
            "Usable (>=20)": "Yes" if int((df["topic"] == t).sum()) >= USABLE_MIN_DOCS else "No",
            "TOP10 Keywords": ", ".join(words),
            example1_label: sample["doc"].iloc[0][:300] if len(sample) > 0 else "",
            "Example 2": sample["doc"].iloc[1][:300] if len(sample) > 1 else "",
        })
    topic_table = pd.DataFrame(rows)

    # 文档级聚类结果：get_document_info() 返回每篇文档的 Topic/Probability/Name 等，
    # insert(pos, col, values) 把星级、情感、有用性比率按行序并排插入前几列。
    doc_info = model.get_document_info(df["doc"].tolist())
    doc_info.insert(1, "rating", df["authorRating"].values)
    doc_info.insert(2, "sentiment", df["sentiment"].values)
    if has_votes:
        doc_info.insert(3, "helpfulness_ratio", df["helpfulness_ratio"].values)
    doc_info.to_csv(CLUSTERING_PATH, index=False, encoding="utf-8-sig")

    # 诊断一：-1 噪声是否存在系统性情感/长度偏差
    noise_table = noise_diagnostic(df)
    print("\n      [-1 噪声诊断 / Noise diagnostic]")
    print(noise_table.to_string(index=False))

    # 诊断二（平台内描述补充）：主题级读者投票汇总
    helpfulness_table = topic_helpfulness_table(df, valid_topics) if has_votes else None
    if helpfulness_table is not None:
        print("\n      [主题级有用性 / Topic-level helpfulness]")
        print(helpfulness_table.to_string(index=False))

    # 诊断三：VADER 文本情感与星级弱监督标签的一致性稳健性检验（不改动 sentiment 列）
    consistency_table, conflict_examples = sentiment_consistency_diagnostic(df)
    print("\n      [星级—文本情感一致性诊断 / Star vs. text sentiment consistency]")
    print(consistency_table.to_string(index=False))

    # 把 HYPERPARAMETER_NOTES 元组列表转成 DataFrame，随结果导出，实现参数全程留痕
    param_table = pd.DataFrame(
        [{"Module": m, "Parameter": p, "Value": v, "Function": f, "Tuning": t}
         for m, p, v, f, t in HYPERPARAMETER_NOTES]
    )

    # ---------------------------------------------------------------------------
    # Step 8：导出 Excel（8 张工作表）、静态 PNG 与 Plotly 交互 HTML
    # ---------------------------------------------------------------------------
    print("[8/8] 导出结果 / Exporting Excel and visualizations...")
    base_detail_cols = ["id", "submissionDate", "authorRating", "sentiment",
                        "vader_compound", "vader_sentiment", "topic", "topic_name",
                        "helpfulUpVotes", "helpfulDownVotes", "helpfulness_ratio",
                        "vote_count", "wilson_lower", "summary", "text"]
    # 只保留实际存在的列；其他平台的 likes/views/comments 等原样透传，不补 0。
    detail_cols = [c for c in base_detail_cols if c in df.columns]
    detail_cols += [c for c in OPTIONAL_ENGAGEMENT_COLS
                    if c in df.columns and c not in detail_cols]
    # ExcelWriter(engine="openpyxl")：支持 .xlsx 与多工作表写入；
    # 每个 to_excel 指定 sheet_name，index=False 避免把 DataFrame 行号写成额外一列。
    with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as writer:
        df[detail_cols].to_excel(writer, sheet_name="Review_Details", index=False)
        ct.to_excel(writer, sheet_name="Topic_x_Sentiment")
        topic_table.to_excel(writer, sheet_name="Topics_Keywords_Examples", index=False)
        noise_table.to_excel(writer, sheet_name="Noise_Diagnostic", index=False)
        consistency_table.to_excel(writer, sheet_name="Sentiment_Consistency", index=False)
        conflict_examples.to_excel(writer, sheet_name="Conflict_Examples", index=False)
        if helpfulness_table is not None:   # 无成对投票时该表不存在，保持 7 张表
            helpfulness_table.to_excel(writer, sheet_name="Topic_Helpfulness", index=False)
        param_table.to_excel(writer, sheet_name="Hyperparameters", index=False)

    # 静态 PNG 与交互 HTML 分别存入 results/<SOURCE_NAME>/images/ 与 html/
    save_static_charts(model, topic_table, df)
    saved_viz = save_visualizations(model, tokenized_docs, df)

    # 控制台汇总：可用主题数按 USABLE_MIN_DOCS 门槛统计，噪声比例按 -1 文档数计算
    usable = int((topic_table["Reviews"] >= USABLE_MIN_DOCS).sum())
    noise_n = int((df["topic"] == -1).sum())
    print(f"完成 / DONE | 可用主题 / Usable topics (>={USABLE_MIN_DOCS} docs): {usable} | "
          f"噪声 / Noise (-1): {noise_n} ({noise_n / len(df) * 100:.1f}%)")
    print(f"      结果目录 / Results: {RESULTS_DIR}")
    print(f"      Excel: {EXCEL_PATH} | 文档级聚类: {CLUSTERING_PATH}")
    print(f"      静态图 / PNG ({IMAGES_DIR}): topic_sentiment_heatmap.png, "
          f"topic_keywords_barchart.png, topic_sizes.png")
    print(f"      交互图 / HTML ({HTML_DIR}): "
          f"{', '.join(saved_viz) if saved_viz else 'none'}")


# 仅在直接运行本脚本时执行 main()；被 import 做单元测试时不自动跑完整流程。
if __name__ == "__main__":
    main()
