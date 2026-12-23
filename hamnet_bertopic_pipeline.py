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
→ 主题级有用性汇总（仅在平台提供成对赞/踩数据时）→ 结果导出与可视化。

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
    使用范围：仅用于代表评论排序、文档级描述列与主题级有用性汇总；
    不参与情感标签、不参与 UMAP/HDBSCAN 聚类、不参与 c-TF-IDF 加权。
    三点局限：
      (1) 比率不含票数置信度：1 赞 0 踩与 500 赞 250 踩同为 0.667，
          故代表评论排序要求至少 1 张总票，同分时按总票数降序；
      (2) 主题级汇总同时给出 Weighted_Ratio = (Σup+1)/(Σup+Σdown+2)
          与 Downvote_Share，以识别「评论量大但反对票也多」的主题；
          比率高低只反映读者投票倾向，不等同于评论质量或主题价值；
      (3) 该指标只在「赞/踩成对」的 IMDb 语义下成立，跨平台不可直接比较。
          若新平台只提供赞数、浏览量或评论数，脚本自动跳过该比率，
          代表评论改按 BERTopic 的 topic_probability 排序，避免把
          「没有踩数据」误算成「零踩」的伪比率。

二、执行顺序 / Processing order
-------------------------------------------------------------------------------
文本（仅去除 HTML 标签、URL 与 emoji，不分词、不删停用词）
    │  Sentence-BERT: all-MiniLM-L6-v2
    ▼
文档向量 data/embeddings.npy（892 × 384）
    │  UMAP 降维 → HDBSCAN 聚类
    ▼
主题簇（含 -1 噪声文档）
    │  英文分词（userdict 专名保护 + 词边界切分）→ 移除停用词 → CountVectorizer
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
     停用词 (314 个) 与影评领域高频词 (23 个) 组成，并配合 userdict.txt 保护
     专名与固定表达。主题词按 c-TF-IDF 贡献度排序，而非按词频排序。
  6. 离群值 -1：保留 -1，不调用 reduce_outliers()，并通过 Noise_Diagnostic
     工作表检验噪声组与全体样本在情感分布、平均星级和平均词数上是否一致。
     若需降低噪声，可依次调节 min_samples、min_dist、min_cluster_size、
     random_state，或显式指定策略调用 reduce_outliers(strategy="c-tf-idf")。

四、运行方式与输出目录 / Execution and output layout
-------------------------------------------------------------------------------
    python hamnet_bertopic_pipeline.py

输入文件：hamnet_reviews.csv（与脚本同目录）、userdict.txt（与脚本同目录）。

输出目录按用途分开，方便直接查看：
    data/                 过程文件：raw_docs.txt、embedding_input.txt、embeddings.npy、
                          tokenized_docs.txt、metadata.csv
    results/              最终成果：
        hamnet_results.xlsx                汇总表（5 张工作表；有赞/踩数据时为 6 张）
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
Joyce, B., & Deng, J. (2019). Sentiment analysis using Naive Bayes approach with
    weighted reviews. IEEE GLOBECOM, 1-6.
Kim, M.-S., Lim, B.-Y., Shin, H.-S., & Kwon, H.-Y. (2020). Historical credibility
    for movie reviews and its application to weakly supervised classification.
    arXiv:2010.05025.
Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011).
    Learning word vectors for sentiment analysis. ACL, 142-150.
Pang, B., & Lee, L. (2005). Seeing stars: Exploiting class relationships for
    sentiment categorization with respect to rating scales. ACL, 115-124.
Zhang, K., Cheng, Y., Liao, W.-K., & Choudhary, A. (2011). Mining millions of
    reviews: A technique to rank products based on importance of reviews. ICEC '11.
"""

import os
import re
import sys
import time
import warnings
warnings.filterwarnings("ignore")

# 国内网络直连 huggingface.co 常超时，默认使用镜像；已设 HF_ENDPOINT 时不覆盖。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import pandas as pd


# ===============================================================================
# 配置区 / Configuration
# 所有路径使用相对路径，保证目录整体迁移后可复现。
# ===============================================================================
# 数据来源配置：换平台时改 SOURCE_NAME、CSV_PATH 与 SENTIMENT_BINS 即可
SOURCE_NAME = "imdb"                               # 输出子目录名，如 "rottentomatoes" / "letterboxd"
CSV_PATH = "hamnet_reviews.csv"                    # 输入：Apify 导出的用户影评
USERDICT_PATH = "userdict.txt"                     # 输入：英文自定义词典
# 各平台星级范围不同，三分类阈值按来源配置；IMDb 为 1-3 / 4-7 / 8-10
SENTIMENT_BINS = [0, 3, 7, 10]
SENTIMENT_LABELS = ["Negative", "Neutral", "Positive"]
SENTIMENT_VALID_RANGE = (1, 10)

# 输出目录：过程文件放 data/，最终成果统一放 results/<SOURCE_NAME>/
DATA_DIR = "data"
RESULTS_ROOT = "results"
RESULTS_DIR = os.path.join(RESULTS_ROOT, SOURCE_NAME)
IMAGES_DIR = os.path.join(RESULTS_DIR, "images")    # 静态 PNG，可直接插入 Word
HTML_DIR = os.path.join(RESULTS_DIR, "html")        # Plotly 交互图，浏览器打开

EXCEL_PATH = os.path.join(RESULTS_DIR, "hamnet_results.xlsx")
HEATMAP_PATH = os.path.join(IMAGES_DIR, "topic_sentiment_heatmap.png")
KEYWORDS_CHART_PATH = os.path.join(IMAGES_DIR, "topic_keywords_barchart.png")
TOPIC_SIZES_PATH = os.path.join(IMAGES_DIR, "topic_sizes.png")
CLUSTERING_PATH = os.path.join(RESULTS_DIR, "clustering_results.csv")

RAW_DOCS_PATH = os.path.join(DATA_DIR, "raw_docs.txt")               # 原始标题+正文
EMBED_INPUT_PATH = os.path.join(DATA_DIR, "embedding_input.txt")     # 送入 BERT 的轻度清洗文本
EMBEDDINGS_PATH = os.path.join(DATA_DIR, "embeddings.npy")           # 892 × 384 文档向量
TOKENIZED_DOCS_PATH = os.path.join(DATA_DIR, "tokenized_docs.txt")   # 分词并去停用词后的文本
META_PATH = os.path.join(DATA_DIR, "metadata.csv")                   # 与向量一一对应的元数据

MODEL_NAME = "all-MiniLM-L6-v2"      # 英文句向量模型，384 维，BERTopic 英文默认模型
IMDB_REVIEWS_URL = "https://www.imdb.com/title/tt14905854/reviews/"
ACTOR_ID = "omkar-cloud/imdb-reviews-scraper"
MAX_ITEMS = 2000                     # 实际约 934 条，设大以确保全量抓取
RANDOM_STATE = 42                    # 固定随机种子，保证 UMAP 与抽样结果可复现
USABLE_MIN_DOCS = 20                 # 可用主题门槛：文档量 >= 20 且关键词可解释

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
    "vectorizer_stop_words": "sklearn English 314 + domain 23 = 337",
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
    ("CountVectorizer", "stop_words", 337,
     "移除 sklearn 英文停用词与影评领域高频词，仅作用于主题词表示。",
     "关键词被通用高频词挤占时可扩充领域停用词；否定词与转折词已包含在停用词表中，"
     "仅从关键词表移除，不影响嵌入输入。"),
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
     "带 add-one 平滑的赞成比例，仅用于代表评论排序与描述统计，不参与主题建模与情感标注。",
     "零投票为 0.5；代表评论要求至少 1 张总票，同分按总票数降序。"
     "主题级另给 Weighted_Ratio 与 Downvote_Share 以识别「量大但踩多」的主题。"
     "仅当赞/踩字段成对存在时计算，否则自动跳过并改用 topic_probability 排序，"
     "避免把缺失的踩票误当作零踩。跨平台不可直接比较。"),
    ("Visualization", "topics_over_time nr_bins", 8,
     "按年月分箱绘制动态主题趋势。",
     "分箱数可与时间跨度配合调整。"),
]

# 人工主题命名：依据 TOP10 关键词与代表评论逐条核对后确定。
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

# 影评领域停用词：在各主题中均高频出现，会挤占 c-TF-IDF 的 TOP10 关键词位置。
DOMAIN_STOPWORDS = {
    "film", "films", "movie", "movies", "watch", "watched", "watching",
    "review", "reviews", "just", "like", "really", "very", "feel", "feels",
    "felt", "it's", "one", "get", "got", "make", "makes", "made",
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
    required = ["pandas", "sklearn", "sentence_transformers", "umap",
                "hdbscan", "bertopic", "matplotlib", "openpyxl"]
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
    try:
        __import__(name)
        return True
    except ImportError:
        return False


# ===============================================================================
# 文本处理辅助函数 / Text processing helpers
# ===============================================================================
def is_english(text):
    """判定影评是否为英文；仅保留英文语料。

    优先采用 langdetect（固定种子保证可复现），未安装时退化为
    「ASCII 占比 + 英文功能词密度」启发式判定。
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
    """嵌入阶段轻度清洗：仅去除 HTML 标签、URL 与 emoji。

    本阶段不分词、不删停用词、不改写大小写与标点，以保持 Sentence-BERT
    预训练时的完整上下文，保留 not / no / but / however 等情感承载词。
    """
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = EMOJI_PATTERN.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_english_stopwords():
    """c-TF-IDF 主题词表示阶段使用的停用词表（sklearn 英文 + 影评领域词）。"""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return sorted(set(ENGLISH_STOP_WORDS) | DOMAIN_STOPWORDS)


def load_userdict(path=USERDICT_PATH):
    """读取英文自定义词典，返回按长度降序排列的词组列表。

    词组中的空格在分词后以 "_" 连接，作为一个整体词项参与 c-TF-IDF。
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

    处理顺序：轻度清洗 → userdict 专名保护 → 小写化 → 词边界切分
              → 移除停用词与单字符词 → 返回空格分隔的词项串。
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
    """优先读取本地 CSV；缺失且设置了 APIFY_API_TOKEN 时调用 Apify 抓取。"""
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
    """将不同爬虫的列名统一为内部标准列名。

    注意：赞/踩列缺失时不再补 0。补 0 会把「平台没有踩数据」伪装成「零踩」，
    导致 (up+1)/(up+2) 全部虚高；是否计算 helpfulness_ratio 由
    build_documents_and_labels() 按两列是否成对存在自动判定。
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
    add-one 平滑，零投票时为 0.5，避免 0/0 与极端比率。该指标仅用于代表评论
    排序与描述统计，不作为情感标签，也不参与主模型加权（Zhang et al., 2011；
    Joyce & Deng, 2019；Kim et al., 2020）。代表评论排序要求至少 1 张总票，
    同分按总票数降序；跨平台若缺少任一侧投票列，则完全跳过该指标。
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
    """生成或加载文档向量，并保存嵌入输入与元数据。"""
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
    """基于 userdict 与词边界规则完成分词，输出空格分隔的词项文本。"""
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
          f"(sklearn English + {len(DOMAIN_STOPWORDS)} domain terms)")
    print("      分词示例 / Tokenized sample:")
    print("        INPUT :", df["embed_doc"].iloc[0][:100])
    print("        TOKENS:", tokenized[0][:100])
    return tokenized


# ===============================================================================
# Step 6 / 第 6 步：UMAP 降维、HDBSCAN 聚类与 c-TF-IDF 主题表示
# ===============================================================================
def fit_topic_model(df, tokenized_docs, embedder, embeddings):
    """数据驱动主题建模（未使用 seed_topic_list）。

    执行顺序：
        1) UMAP 对预计算文档向量降维（384 维 → 5 维）；
        2) HDBSCAN 基于密度聚类，低密度文档标为 -1；
        3) 对已分词文本做 c-TF-IDF，提取各主题 TOP10 关键词；
        4) nr_topics=8 将主题数收敛至可解释范围。

    注意：传入自定义 hdbscan_model 时，BERTopic 0.16.4 的 min_topic_size 参数
    不生效，实际最小簇大小由 HDBSCAN(min_cluster_size=10) 控制。
    """
    print("[6/8] 训练 BERTopic / UMAP + HDBSCAN + c-TF-IDF...")
    from umap import UMAP
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from bertopic import BERTopic

    umap_model = UMAP(
        n_neighbors=PARAMETERS["umap_n_neighbors"],
        n_components=PARAMETERS["umap_n_components"],
        min_dist=PARAMETERS["umap_min_dist"],
        metric=PARAMETERS["umap_metric"],
        random_state=PARAMETERS["umap_random_state"],
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=PARAMETERS["hdbscan_min_cluster_size"],
        metric=PARAMETERS["hdbscan_metric"],
        cluster_selection_method=PARAMETERS["hdbscan_cluster_selection_method"],
        prediction_data=PARAMETERS["hdbscan_prediction_data"],
    )
    # 分词与停用词移除已在 Step 5 完成，CountVectorizer 直接统计词项与二元词组。
    vectorizer_model = CountVectorizer(
        ngram_range=(1, 2),
        min_df=PARAMETERS["vectorizer_min_df"],
        lowercase=False,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9'_\-]*\b",
    )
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
    """检验 -1 噪声文档在情感分布、平均星级与平均词数上是否存在系统性偏差。"""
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


def topic_helpfulness_table(df, valid_topics):
    """按主题汇总读者投票，识别「评论量大但反对票也多」的主题。

    Weighted_Ratio = (Σup + 1) / (Σup + Σdown + 2) 按主题总票数聚合，
    比逐条 helpfulness_ratio 的算术均值更稳健；Downvote_Share 为反对票占比。
    该表仅作描述性补充，不参与主题划分与情感判定。
    仅在平台提供成对赞/踩数据时调用。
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
            "Downvote_Share (%)": round(down / total * 100, 1) if total > 0 else None,
        })
    return pd.DataFrame(rows)


def pick_representative_reviews(df, topic, n=3):
    """挑选某主题的代表评论，按平台可用证据自动降级且无额外开关。

    有成对赞/踩时：优先在总票数 >= 1 的评论中按 helpfulness_ratio 降序、
    同分按总票数降序；不足 n 条时再从零票评论补齐。
    无成对赞/踩时：按 BERTopic 的 topic_probability（文档归属该主题的概率）降序。
    """
    pool = df[df["topic"] == topic]
    if "helpfulness_ratio" in df.columns and "vote_count" in df.columns:
        voted = pool[pool["vote_count"] >= 1].sort_values(
            ["helpfulness_ratio", "vote_count"], ascending=False
        )
        if len(voted) >= n:
            return voted.head(n)
        rest = pool[pool["vote_count"] < 1].sort_values(
            "topic_probability", ascending=False
        )
        return pd.concat([voted, rest], ignore_index=True).head(n)
    return pool.sort_values("topic_probability", ascending=False).head(n)


def make_heatmap(crosstab, path):
    """生成英文主题×情感热力图（行百分比）。"""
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
    """保存 Plotly 交互图到 results/<SOURCE_NAME>/html/；若已装 kaleido 则另存 PNG。"""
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
        _write(model.visualize_barchart(top_n_topics=10), "topic_barchart")
    except Exception as e:
        print("      [skip] barchart:", type(e).__name__)
    try:
        _write(model.visualize_topics(), "topic_map")
    except Exception as e:
        print("      [skip] topic map:", type(e).__name__)
    try:
        ht = model.hierarchical_topics(tokenized_docs)
        _write(model.visualize_hierarchy(hierarchical_topics=ht), "topic_hierarchy")
    except Exception as e:
        print("      [skip] hierarchy:", type(e).__name__)
    try:
        ym = pd.to_datetime(df["submissionDate"], errors="coerce").dt.to_period("M").astype(str)
        ok = ym.notna() & (ym != "NaT")
        if ok.sum() > 60:
            tot = model.topics_over_time(tokenized_docs, ym[ok].tolist(), nr_bins=8)
            _write(model.visualize_topics_over_time(tot), "topics_over_time")
    except Exception as e:
        print("      [skip] topics_over_time:", type(e).__name__)
    return saved


def main():
    # 输出目录统一创建：过程文件在 data/，最终成果在 results/<SOURCE_NAME>/
    for d in (DATA_DIR, RESULTS_DIR, IMAGES_DIR, HTML_DIR):
        os.makedirs(d, exist_ok=True)

    check_environment()                                          # Step 1
    df = scrape_if_needed()                                      # Step 2
    df = build_documents_and_labels(df)                          # Step 3
    embedder, embeddings = load_or_generate_embeddings(df)       # Step 4
    userdict = load_userdict()                                   # Step 5
    tokenized_docs = tokenize_corpus(df, userdict)
    df, model = fit_topic_model(df, tokenized_docs, embedder, embeddings)  # Step 6

    print("[7/8] 汇总主题、情感交叉表与诊断 / Summarizing results...")
    topic_info = model.get_topic_info()
    valid_topics = [t for t in topic_info["Topic"] if t != -1]
    print(topic_info[["Topic", "Count", "Name"]].to_string(index=False))

    sub = df[df["topic"] != -1]
    ct = pd.crosstab(sub["topic"], sub["sentiment"], normalize="index").mul(100).round(1)
    for c in ["Negative", "Neutral", "Positive"]:
        if c not in ct.columns:
            ct[c] = 0.0
    ct = ct[["Negative", "Neutral", "Positive"]]
    ct.index = [f"Topic {t}" for t in ct.index]
    make_heatmap(ct, HEATMAP_PATH)

    has_votes = "helpfulness_ratio" in df.columns
    example1_label = "Example 1 (most helpful)" if has_votes else "Example 1 (representative)"
    rows = []
    for t in valid_topics:
        words = [w for w, _ in model.get_topic(t)[:10]]
        sample = pick_representative_reviews(df, t, n=3)
        rows.append({
            "Topic": t,
            "Assigned Label": FINAL_TOPIC_NAMES.get(t, f"Topic {t}"),
            "Reviews": int((df["topic"] == t).sum()),
            "Usable (>=20)": "Yes" if int((df["topic"] == t).sum()) >= USABLE_MIN_DOCS else "No",
            "TOP10 Keywords": ", ".join(words),
            example1_label: sample["doc"].iloc[0][:300] if len(sample) > 0 else "",
            "Example 2": sample["doc"].iloc[1][:300] if len(sample) > 1 else "",
        })
    topic_table = pd.DataFrame(rows)

    doc_info = model.get_document_info(df["doc"].tolist())
    doc_info.insert(1, "rating", df["authorRating"].values)
    doc_info.insert(2, "sentiment", df["sentiment"].values)
    if has_votes:
        doc_info.insert(3, "helpfulness_ratio", df["helpfulness_ratio"].values)
    doc_info.to_csv(CLUSTERING_PATH, index=False, encoding="utf-8-sig")

    noise_table = noise_diagnostic(df)
    print("\n      [-1 噪声诊断 / Noise diagnostic]")
    print(noise_table.to_string(index=False))

    helpfulness_table = topic_helpfulness_table(df, valid_topics) if has_votes else None
    if helpfulness_table is not None:
        print("\n      [主题级有用性 / Topic-level helpfulness]")
        print(helpfulness_table.to_string(index=False))

    param_table = pd.DataFrame(
        [{"Module": m, "Parameter": p, "Value": v, "Function": f, "Tuning": t}
         for m, p, v, f, t in HYPERPARAMETER_NOTES]
    )

    print("[8/8] 导出结果 / Exporting Excel and visualizations...")
    base_detail_cols = ["id", "submissionDate", "authorRating", "sentiment", "topic", "topic_name",
                        "helpfulUpVotes", "helpfulDownVotes", "helpfulness_ratio", "vote_count",
                        "summary", "text"]
    # 只保留实际存在的列；其他平台的 likes/views/comments 等原样透传，不补 0。
    detail_cols = [c for c in base_detail_cols if c in df.columns]
    detail_cols += [c for c in OPTIONAL_ENGAGEMENT_COLS
                    if c in df.columns and c not in detail_cols]
    with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as writer:
        df[detail_cols].to_excel(writer, sheet_name="Review_Details", index=False)
        ct.to_excel(writer, sheet_name="Topic_x_Sentiment")
        topic_table.to_excel(writer, sheet_name="Topics_Keywords_Examples", index=False)
        noise_table.to_excel(writer, sheet_name="Noise_Diagnostic", index=False)
        if helpfulness_table is not None:
            helpfulness_table.to_excel(writer, sheet_name="Topic_Helpfulness", index=False)
        param_table.to_excel(writer, sheet_name="Hyperparameters", index=False)

    # 静态 PNG 与交互 HTML 分别存入 results/<SOURCE_NAME>/images/ 与 html/
    save_static_charts(model, topic_table, df)
    saved_viz = save_visualizations(model, tokenized_docs, df)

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


if __name__ == "__main__":
    main()
