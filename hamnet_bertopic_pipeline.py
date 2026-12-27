# -*- coding: utf-8 -*-
"""
===============================================================================
《哈姆奈特》(Hamnet, tt14905854) IMDb 英文用户影评主题建模与情感分析
Topic Modeling and Sentiment Analysis of English IMDb Reviews of Hamnet
===============================================================================

一、研究语料与方法概述 / Corpus and method
-------------------------------------------------------------------------------
语料：赵婷执导《哈姆奈特》(2025) 的 IMDb 英文用户影评，不纳入媒体/影评人评论。
流程：去重与英文筛选 → 星级对照列 → VADER 切句级情感三分类 → 轻度清洗（嵌入输入）
      → Sentence-BERT 文档向量 → UMAP/HDBSCAN → 英文分词与停用词移除
      → c-TF-IDF 主题表示 → 主题-情感交叉表 → 噪声诊断、星级分值统计与分歧样例
      → 有用性汇总 → 结果导出与可视化。

情感标签：先用 NLTK sent_tokenize() 将标题+正文切句，逐句计算 compound，
再取句级均值作为整篇得分；按 compound >= +0.05 / <= -0.05 / 其余分为
Positive / Neutral / Negative 三档并完整报告分布。±0.05 为常用阈值，非硬性规定。

星级 star_sentiment 仅作对照：1-3 / 4-7 / 8-10 / 无星 Unrated。星级与文本情感
并不等同；Star_Distribution 以 1-10 星级分值
（不三分、无星保留 NaN）给出逐分统计表，Disagreement_Examples 列出典型分歧样例。

辅助指标 helpfulness_ratio = (up + 1) / (up + down + 2)，即 Beta(1,1) 先验下的
add-one 平滑，零投票为 0.5；仅用于描述统计，不参与情感标注、聚类或 c-TF-IDF 加权。
平滑不消除小样本偏差，故代表评论另用 Wilson 95% 置信下界（z=1.96）
并设总票数 >= 5 门槛；主题级同时给出 Weighted_Ratio / Wilson_Lower_Bound /
Downvote_Share。该比率仅在赞/踩成对时有意义，跨平台不可直接比较；缺少任一侧
投票列时自动跳过比率与 Wilson，代表评论改按 topic_probability 排序。

二、执行顺序 / Processing order
-------------------------------------------------------------------------------
去重与英文筛选 → 星级对照列 star_sentiment（无星保留）
    │  VADER 切句级情感三分类（compound ±0.05）
    │  嵌入输入仅去除 HTML 标签、URL、emoji（不分词、不删停用词）
    │  Sentence-BERT: all-MiniLM-L6-v2 → data/embeddings.npy（N × 384）
    │  UMAP 降维 → HDBSCAN 聚类 → 主题簇（含 -1 噪声）
    │  英文分词（userdict 专名保护）→ 去停用词（stopwords.txt）→ CountVectorizer
    ▼  c-TF-IDF 主题表示 → 主题关键词；人工核对后再命名（topic_names.csv）

分词与停用词移除只作用于聚类后的主题词表示，绝不作用于嵌入输入，以免破坏
not / but / however 等否定与转折语义。

三、超参数设置与调节依据 / Hyperparameters
-------------------------------------------------------------------------------
完整参数表见 HYPERPARAMETER_NOTES，并同步写入 Excel 的 Hyperparameters 工作表。
要点：UMAP(15, 5, min_dist=0.0, cosine, random_state=42) 与 BERTopic 默认一致且
可复现；HDBSCAN(min_cluster_size=10, eom, prediction_data=True) 为保守密度聚类，
自定义 hdbscan_model 时 min_cluster_size 即实际生效值，不重复设 min_topic_size；
nr_topics=8 将相近小簇合并为可解释主题，保留 -1 离群值
并用 Noise_Diagnostic 检验系统偏差；CountVectorizer(ngram=(1,2), min_df=2)
仅用于 c-TF-IDF，停用词由 sklearn 内置英文词表与 stopwords.txt 领域词合并构成
（实际数量运行时打印），配合 userdict.txt 保护专名；调参以主题可解释性为准，
改动后须同步报告新参数与结果。

四、运行方式与输出目录 / Execution and output layout
-------------------------------------------------------------------------------
    python hamnet_bertopic_pipeline.py

输入文件：hamnet_reviews.csv（原始影评）、userdict.txt（专名保护词典）、
          stopwords.txt（领域停用词表），三者均与脚本同目录。

输出目录按用途分开，方便直接查看：
    data/                 过程文件：raw_docs.txt、embedding_input.txt、embeddings.npy、
                          tokenized_docs.txt、metadata.csv
    results/              最终成果：
        hamnet_results.xlsx                汇总表（工作表数量随平台字段而定）
        clustering_results.csv             文档级聚类结果
        images/                            静态 PNG：热力图、主题关键词条形图、主题规模图
        html/                              Plotly 交互图（浏览器打开）
扩展到其他平台：改 CSV_PATH / SOURCE_NAME、按需补 COLUMN_ALIASES 与
SENTIMENT_BINS / VADER_*_THRESHOLD；输出写入 results/<SOURCE_NAME>/，
互动指标按成对赞/踩列自动启用或跳过。

五、脚本配置与人工标注的边界 / Config vs. manual annotation
-------------------------------------------------------------------------------
脚本内只写算法配置、通用逻辑与公式，不写死任何运行统计或人工判断结论：
  - 人工标注/判断产物（独立于代码，按实际运行结果填写）：
      topic_names.csv  —— 跑出主题编号、TOP10 关键词与代表评论后人工拟定的主题名称；
      userdict.txt     —— 人工维护的专名与固定表达保护词典；
      stopwords.txt    —— 人工维护的影评领域停用词；
      人工标注样本（如用于核对 VADER 的抽样标注表）另存于项目外，不进入代码与结果表。
  - 算法自动产出（由当次运行的数据计算，不在代码中预置）：
      主题编号与条数、c-TF-IDF 关键词、VADER 情感分布、-1 噪声比例、
      星级相关性与分歧样例、代表评论与主题级有用性汇总。
Probability 口径：BERTopic 默认 calculate_probabilities=False，
  Probability 为 HDBSCAN 对已分配主题的近似概率，非全主题二维隶属分布。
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
#   sklearn.feature_extraction  -> get_english_stopwords()         sklearn 内置英文停用词
#                               -> fit_topic_model()               CountVectorizer 词项计数
#   sentence_transformers       -> load_or_generate_embeddings()   Sentence-BERT 句向量
#   umap                        -> fit_topic_model()               UMAP 非线性降维
#   hdbscan                     -> fit_topic_model()               HDBSCAN 密度聚类
#   bertopic                    -> fit_topic_model()               BERTopic 主模型与 c-TF-IDF
#   nltk / vaderSentiment       -> build_documents_and_labels() 切句级规则型情感打分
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
CSV_PATH = "hamnet_reviews.csv"                    # 输入 CSV：Apify 导出的用户影评（条数以文件为准，无星级行保留）
USERDICT_PATH = "userdict.txt"                     # 人工词典：专名与固定表达保护（仅用于 c-TF-IDF 表示）
STOPWORDS_PATH = "stopwords.txt"                   # 人工词表：影评领域停用词（与 sklearn 英文停用词合并）

# 主情感标签由 VADER 切句级 compound 均值按 ±0.05 分档（官方 README 常用阈值）。
# 星级仅作对照列 star_sentiment：pd.cut() 按右闭区间分箱，1-3 / 4-7 / 8-10；
# 无星或越界记 Unrated。
SENTIMENT_BINS = [0, 3, 7, 10]
SENTIMENT_LABELS = ["Negative", "Neutral", "Positive"]
SENTIMENT_VALID_RANGE = (1, 10)    # 有效星级范围，仅用于 star_sentiment 对照列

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
EMBEDDINGS_PATH = os.path.join(DATA_DIR, "embeddings.npy")           # N × 384 文档向量
TOKENIZED_DOCS_PATH = os.path.join(DATA_DIR, "tokenized_docs.txt")   # 分词并去停用词后的文本
META_PATH = os.path.join(DATA_DIR, "metadata.csv")                   # 与向量一一对应的元数据（含 id 用于校验）
TOPIC_NAMES_PATH = "topic_names.csv"                                 # 人工命名表（与脚本同目录，后处理映射）

# 嵌入模型与抓取设置
MODEL_NAME = "all-MiniLM-L6-v2"      # 英文句向量模型，384 维，BERTopic 英文默认模型；输入上限 256 token
IMDB_REVIEWS_URL = "https://www.imdb.com/title/tt14905854/reviews/"  # 《哈姆奈特》IMDb 影评页（记录用）
ACTOR_ID = "omkar-cloud/imdb-reviews-scraper"  # 已实测跑通的 Apify Actor；scrapestorm 版本已失效
MAX_ITEMS = 2000                     # 抓取上限，设大以确保全量抓取而不被默认条数截断
RANDOM_STATE = 42                    # 固定随机种子，保证 UMAP 与抽样结果可复现（对噪声比例有影响）

# 主情感标签阈值与辅助指标参数（均不参与 UMAP/HDBSCAN 聚类与 c-TF-IDF 加权）
WILSON_Z = 1.96                      # Wilson 置信区间下限的 z 值，对应 95% 置信水平
MIN_VOTES_FOR_REPRESENTATIVE = 5     # 代表评论的最低总票数门槛，避免零票/低票评论靠平滑值占优
VADER_POS_THRESHOLD = 0.05           # 主情感标签：句级均值 compound >= 0.05 判 Positive（官方 README 常用阈值）
VADER_NEG_THRESHOLD = -0.05          # 句级均值 compound <= -0.05 判 Negative；中间为 Neutral

# BERTopic 各阶段超参数（单一来源，同时用于建模与 Excel 参数表）
PARAMETERS = {
    "sentiment_method": "VADER sentence-level mean compound (text-based, primary label)",
    "vader_thresholds": ">= +0.05 Positive; <= -0.05 Negative; otherwise Neutral",
    "star_rating_filter": "none (unrated reviews retained; star_sentiment as comparison only)",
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
    "vectorizer_stop_words": "dynamic (sklearn English + stopwords.txt), filled at runtime",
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
     "设为 UMAP 默认 0.1 通常会产生更多离群值，具体以运行结果为准。"),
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
    ("Probability", "calculate_probabilities", False,
     "Probability 为 HDBSCAN 对已分配主题的近似概率（BERTopic 默认口径），非文档对全部主题的二维隶属分布。",
     "默认 False 即一维归属概率；设为 True 时改为二维近似隶属矩阵，仅影响概率列，不改变聚类与主题归属。"),
    ("Topic reduction", "nr_topics", 8,
     "通过层次合并将相近小簇收敛为指定数量的主题。",
     "设为 8 以合并关键词重复的小簇；实际主题数与 -1 噪声比例以当次运行结果为准，"
     "可查看控制台主题表与 Noise_Diagnostic 工作表。也可改为 None 仅用 min_cluster_size 控制，"
     "或设为 'auto' 自动合并；调参后须同步报告新参数与结果。"),
    ("Tokenization", "userdict", "userdict.txt",
     "保护影片专名与固定表达，使其在分词后作为单一词项参与 c-TF-IDF。",
     "英文采用词边界切分，userdict 以空格转下划线的方式保留专有词组。"),
    ("CountVectorizer", "stop_words", "dynamic (sklearn English + stopwords.txt)",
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
    ("Sentiment labeling", "VADER sentence-level mean compound", "±0.05 (primary label)",
     "先用 NLTK sent_tokenize() 切句，逐句计算 compound 后取均值，"
     "再按 ±0.05 分为 Positive/Neutral/Negative 三档并完整报告分布；星级另存 "
     "star_sentiment 作对照，输出 Star_Distribution 与 Disagreement_Examples。",
     "±0.05 为常用阈值，调高会减少 Neutral 档。VADER 属弱监督代理标签，"
     "须结合星级分值分布解读，不等同于人工金标准。"),
    ("Visualization", "topics_over_time nr_bins", 8,
     "按年月分箱绘制动态主题趋势。",
     "分箱数可与时间跨度配合调整。"),
]

# 人工主题命名表 topic_names.csv 的读取与套用（严格后处理，不参与建模）。
# 「先跑模型、后人工命名」：BERTopic 先只用数据跑出主题编号 0..k 与关键词
# （编号按簇规模从大到小自动编排）；人工查看每个主题的 TOP10 关键词与代表评论后，
# 把「主题编号,名称」写入项目根目录的 topic_names.csv（两列：topic,name）。
# 该文件只影响展示列（topic_name / Assigned Label / 图表标题），不参与聚类、
# 情感标注或任何数值统计；换语料或调参后主题编号可能变化，须核对后再更新此表。


def load_manual_topic_names(path=TOPIC_NAMES_PATH):
    """读取人工命名表 topic_names.csv（两列：topic,name），返回 {int: str}。

    这是「先跑模型、后人工命名」的持久化入口：文件不存在或列为空时返回空字典，
    主题先用自动编号 Topic N 占位；人工核对关键词后填写该 CSV，再次运行即自动套用。
    文件缺失或格式异常不阻断主流程。
    """
    if not os.path.exists(path):
        return {}
    try:
        import csv
        names = {}
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    topic = int(str(row.get("topic", "")).strip())
                    name = str(row.get("name", "")).strip()
                    if name:
                        names[topic] = name
                except (KeyError, TypeError, ValueError):
                    print(f"      跳过无效命名行: {row}")
                    continue
        return names
    except OSError:
        return {}


def apply_topic_names(df, model, valid_topics, names=None):
    """把人工主题标签套到 df["topic_name"] 与 model 的展示名上（不改变聚类结果）。

    参数：
      df          — 已含 topic 列的影评表；
      model       — 训练好的 BERTopic 模型；
      valid_topics— 非 -1 的主题编号列表（来自 model.get_topic_info()）；
      names       — {int: str} 名称映射；None 时读取 topic_names.csv。
    返回：实际生效的名称字典（缺失的主题保持 "Topic <id>"，不伪造名称）。
    实现说明：set_topic_labels()/set_topic_names() 只改展示层标签；
    主题编号、归属、c-TF-IDF 均不变。
    """
    if names is None:
        names = load_manual_topic_names()
    names = {int(k): str(v).strip() for k, v in names.items() if str(v).strip()}

    df["topic_name"] = df["topic"].map(
        lambda t: names.get(int(t), "Unassigned (Noise)" if t == -1 else f"Topic {t}")
    )
    if model is not None and valid_topics:
        # 只影响展示层标签；缺失主题保留 "Topic N"，不伪造名称
        labels = {int(t): names.get(int(t), f"Topic {t}") for t in sorted(valid_topics)}
        try:
            # BERTopic 0.16.4 用 set_topic_labels(topic_labels=dict)；
            # 新版本改名 set_topic_names，做兼容回退。
            if hasattr(model, "set_topic_labels"):
                model.set_topic_labels(labels)
            elif hasattr(model, "set_topic_names"):
                model.set_topic_names(names=labels)
        except Exception:
            pass
    return names


def manual_label(t):
    """返回主题 t 的人工标签（来自 topic_names.csv；未命名时退回 'Topic t'）。"""
    return load_manual_topic_names().get(int(t), f"Topic {t}")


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
      required：10 个必需包，与 requirements.txt 一一对应；
        - pandas / sklearn / matplotlib / openpyxl：表格处理、词频与绘图、Excel 写出
        - sentence_transformers / umap / hdbscan / bertopic：嵌入与主题建模主链路
        - nltk / vaderSentiment：切句级文本情感三分类
      _module_exists()：用内置 __import__ 逐个试探，比 importlib 更轻量；
        只捕获 ImportError，若包已装但底层 DLL 冲突（如 scipy/numba）仍会照常抛错，
        便于暴露真实环境问题而不是被误报为「未安装」。
      sys.executable：打印当前解释器路径，PyCharm 里能一眼看出是否选错 Conda 环境
        （常见错误是跑进了缺依赖的 base 或 test 环境）。
      raise SystemExit(1)：缺包时直接以退出码 1 结束，并打印一键安装命令。
      NLTK punkt_tab 检查：nltk 包已装但分句模型未下载时，VADER 切句阶段会抛
        LookupError；这里提前做一次试分句并给出明确的下载命令，避免跑到 Step 3 才失败。
    """
    required = ["pandas", "sklearn", "sentence_transformers", "umap",
                "hdbscan", "bertopic", "matplotlib", "openpyxl", "nltk", "vaderSentiment"]
    missing = [m for m in required if not _module_exists(m)]
    if missing:
        print("=" * 60)
        print("Python interpreter:", sys.executable)
        print("Missing packages:", ", ".join(missing))
        print("Install command: pip install " + " ".join(missing))
        print("=" * 60)
        raise SystemExit(1)

    from nltk import tokenize as nltk_tokenize
    try:
        nltk_tokenize.sent_tokenize("This is a test.")
    except LookupError as e:
        raise RuntimeError(
            "NLTK punkt_tab not found. Run: python -m nltk.downloader punkt_tab"
        ) from e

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
      add-one 平滑 (up+1)/(up+down+2) 相当于 Laplace 继承法则下的后验均值，
      能避免 0/0 与 1 赞 0 踩 = 1.000 这类极端值，但不反映票数置信度：
      1 赞 0 踩与 500 赞 250 踩几乎同分。Wilson 下限把二项比例的不确定性
      显式纳入排序，票数越少下界压得越低，从而抑制「低票评论靠零踩挤进前列」
      的小样本偏差。低票数下的投票不足问题同样会令单纯赞成比例失真，
      但本项目仅作主题级描述统计，故采用轻量的 Wilson 下限，而不训练预测模型。

    公式：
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
      会破坏否定与转折语义，故本阶段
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

    从 sklearn.feature_extraction.text 导入 ENGLISH_STOP_WORDS（通用英文停用词），
    与 load_domain_stopwords() 返回的影评领域词做集合并集（|）；具体词数在运行时统计打印。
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
      stopwords — get_english_stopwords() 返回的停用词集合。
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
      5) len(t) >= 2 and t not in stopwords：滤掉单字符噪声与停用词。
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
      startUrls 指向《哈姆奈特》IMDb 主页，maxReviewsPerTitle=MAX_ITEMS
      保证不被默认条数截断（实际抓取条数以 CSV 为准）；
      client.dataset(run["default_dataset_id"]).iterate_items() 逐条拉取结果集；
      df.to_csv(..., index=False, encoding="utf-8-sig")：不写行号，带 UTF-8 BOM
      以保证 Excel 直接双击打开 CSV 不出现中文乱码（若有中文列）。
    """
    if os.path.exists(CSV_PATH):
        print(f"[2/8] 读取本地数据 / Reading local CSV: {CSV_PATH}")
        return pd.read_csv(CSV_PATH, encoding="utf-8-sig")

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
    """生成轻度清洗的嵌入输入、英文筛选结果、VADER 切句级情感标签与星级对照列。

    主情感标签口径：VADER 在短句上表现最好，因此先用 NLTK sent_tokenize()
    将标题+正文切句，逐句打分后取 compound 均值作为整篇得分，再按 ±0.05 分三档
    （>= +0.05 Positive，<= -0.05 Negative，其余 Neutral）；保留三分类并报告分布。
    星级仅存对照列 star_sentiment（1-3 / 4-7 / 8-10 / 无星 Unrated），不参与分层。

    逐步处理说明（对应下方代码）：
      1) drop_duplicates(subset="id") + .copy()：按主键去重并显式复制，避免链式赋值告警；
      2) fillna("") + (summary + ". " + text)：拼接标题与正文，保留标题语义；
      3) doc.str.len() >= 30：剔除过短或空内容；
      4) df["doc"].apply(is_english)：逐条语言识别，保证英文模型只编码英文语料；
      5) pd.to_numeric(..., errors="coerce")：星级转数值，不按星级过滤行，
         仅分箱为 star_sentiment，无星记 Unrated；
      6) nltk.tokenize.sent_tokenize() + analyzer.polarity_scores()["compound"]：
         逐句计算 [-1, 1] 分并取均值，保留三位小数；np.where 向量化分档得到
         sentiment，同时记 vader_sentences 便于核对切句数；
      7) 成对投票检查：清洗票数后计算 helpfulness_ratio 与 wilson_lower（详见模块说明）；
      8) embed_doc = doc.apply(clean_for_embedding)：嵌入输入只去 HTML/URL/emoji，
         不分词、不删停用词。
    """
    from nltk import tokenize as nltk_tokenize
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    print("[3/8] 清洗、英文筛选与 VADER 情感标注 / Cleaning, English filtering, VADER labeling...")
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
    if len(df) == 0:
        raise RuntimeError("过滤后无有效影评，请检查 CSV、语言筛选与星级列。 / "
                           "No valid reviews after filtering; check CSV, language filter and rating column.")

    # 星级只作对照列，不再过滤主语料：无星评论照常进入主题建模与情感分层。
    df["authorRating"] = pd.to_numeric(df["authorRating"], errors="coerce")
    lo, hi = SENTIMENT_VALID_RANGE
    star = pd.cut(
        df["authorRating"].where(df["authorRating"].between(lo, hi)),
        bins=SENTIMENT_BINS, labels=SENTIMENT_LABELS
    ).astype(object)
    df["star_sentiment"] = star.where(star.notna(), "Unrated").astype(str)

    # 主情感标签：按 VADER 官方指导切句后逐句打分，取句级 compound 均值再按 ±0.05 分档。
    # 首次在其他机器运行若缺分句模型：python -m nltk.downloader punkt_tab
    analyzer = SentimentIntensityAnalyzer()
    sentence_scores = []
    sentence_counts = []
    for text in df["doc"]:
        sents = nltk_tokenize.sent_tokenize(str(text))
        if not sents:                      # 极端空串时退回整篇打分，避免除零
            sents = [str(text)]
        scores = [analyzer.polarity_scores(s)["compound"] for s in sents]
        sentence_scores.append(round(sum(scores) / len(scores), 3))
        sentence_counts.append(len(sents))
    df["vader_compound"] = sentence_scores
    df["vader_sentences"] = sentence_counts
    df["sentiment"] = np.where(
        df["vader_compound"] >= VADER_POS_THRESHOLD, "Positive",
        np.where(df["vader_compound"] <= VADER_NEG_THRESHOLD, "Negative", "Neutral"),
    )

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
    if len(df) > 0:
        print("        RAW   :", df["doc"].iloc[0][:110].replace("\n", " "))
        print("        LIGHT :", df["embed_doc"].iloc[0][:110])
    else:
        print("        [skip] no rows to display")
    print(f"      原始 {n0} 条 -> 有效 {len(df)} 条 | "
          f"无星保留 / Unrated retained: {int((df['star_sentiment'] == 'Unrated').sum())} 条")
    print("      VADER 情感分布 / Sentiment:")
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
      2) 省时：Sentence-BERT 编码耗时取决于语料条数与硬件，调 UMAP/HDBSCAN 参数时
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
            cached_ids = pd.read_csv(META_PATH, encoding="utf-8-sig")["id"].astype(str).tolist()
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

    # 原始 text 可能含换行，先把文档内部换行压成空格，保证「一行一条文档」，
    # 与 embedding_input.txt、embeddings.npy、metadata.csv 的行序严格一一对应。
    with open(RAW_DOCS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(str(d).replace("\r", " ").replace("\n", " ") for d in df["doc"]))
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
        来源为 sklearn 内置英文停用词与 stopwords.txt 领域词（实际数量运行时打印）；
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
    if len(df) > 0 and tokenized:
        print("        INPUT :", df["embed_doc"].iloc[0][:100])
        print("        TOKENS:", tokenized[0][:100])
    else:
        print("        [skip] no rows to display")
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
      embeddings    — Step 4 的 (N, 384) 文档向量矩阵，聚类的唯一数据输入。
    返回：(df, model)

    执行顺序（对应 BERTopic 的四阶段架构）：
      1) UMAP 对预计算文档向量降维（384 维 → 5 维）；
      2) HDBSCAN 基于密度聚类，低密度文档标为 -1（噪声，非错误）；
      3) CountVectorizer 对已分词文本计数，c-TF-IDF 提取各主题 TOP10 关键词；
      4) nr_topics=8 通过层次合并把相近小簇收敛为可解释的主题数（实际数量以运行结果为准）。

    为什么各组件都显式构造而不是直接用 BERTopic 默认参数：
      参数集中写在 PARAMETERS 字典，既驱动建模又导出到 Excel 的 Hyperparameters
      工作表，保证「代码实际跑的值」与「报告中的值」完全一致，便于复现与调参。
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
    # nr_topics=8：合并相近小簇，避免关键词重复；实际主题数与 -1 噪声比例以运行输出为准；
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
    # 兼容 BERTopic 不同版本的概率返回形态：
    #   - calculate_probabilities=False（当前默认，低内存近似）：一维数组，每条文档一个归属概率；
    #   - calculate_probabilities=True：二维 (n_docs, n_topics) 矩阵，取每行最大值作为
    #     「文档归属最高主题的概率」，供无投票平台代表评论排序降级使用；
    #   - 低内存或不支持概率估计时可能为 None，用 NaN 填充并在排序时自然退化。
    if probs is not None and getattr(probs, "ndim", 1) > 1:
        doc_prob = np.asarray(probs).max(axis=1)
    else:
        doc_prob = probs
    df["topic_probability"] = doc_prob if doc_prob is not None else np.full(len(df), np.nan)
    print("      UMAP(15, 5, min_dist=0.0, cosine, seed=42) | "
          "HDBSCAN(min_cluster_size=10, eom) | nr_topics=8")

    # ---- 主题命名（后处理，不参与建模）--------------------------------------
    # 此刻模型已只凭数据跑出主题编号 0..k 与关键词；命名完全发生在建模之后。
    topic_info = model.get_topic_info()
    valid_ids = [int(x) for x in topic_info["Topic"] if x != -1]
    counts = dict(zip(topic_info["Topic"].astype(int), topic_info["Count"].astype(int)))
    print("      先看自动主题结果（编号 / TOP5 关键词），再人工命名：")
    for t in valid_ids:
        words = [w for w, _ in (model.get_topic(t) or [])[:5]]
        print(f"        Topic {t} (n={counts.get(t, 0)}): {', '.join(words)}")

    names = load_manual_topic_names()
    if names:
        print("      人工命名表 / manual names (topic_names.csv):", names)
    else:
        print("      未找到 topic_names.csv：主题暂用自动编号 Topic N，"
              "请核对上方关键词与代表评论后填写人工命名表。")
    applied = apply_topic_names(df, model, valid_ids, names=names)
    print("      已套用名称 / applied names:", applied)
    if set(applied.keys()) != set(valid_ids):
        print("      注意：名称映射与当前有效主题编号不一致，缺失编号保持 Topic N，请核对名称表。")
    return df, model


# ===============================================================================
# Step 7 / 第 7 步：噪声诊断与结果汇总
# ===============================================================================
def noise_diagnostic(df):
    """检验 -1 噪声文档在情感分布、平均星级（仅有星评论）与平均词数上是否存在系统性偏差。

    为什么需要这张表：
      HDBSCAN 把低密度离群文档标为 -1，
      保留 -1 而不强行归类是保守做法，但必须说明这批文档不是「被系统性剔除的
      某一类情感」。本表把 -1 组、已归类组、全体样本三组并列对比。

    实现说明：
      groups：三个 (组名, 布尔行掩码) 元组；pd.Series([True]*len(df), index=df.index)
        构造「全选」掩码，保证三组都基于同一索引；
      sub["sentiment"].value_counts()：统计三分类计数，dist.get(标签, 0) 避免某类缺失报错；
      sub["doc"].str.split().str.len().mean()：按空白切词后求平均词数，
        用于检验噪声是否集中在「太短/没信息量」的评论；
      sub["authorRating"].mean()：仅对有星评论求均值，无星行自动跳过，
        列名标注 (rated only)，以免把缺失星级误读成 0 分；
      返回 DataFrame，直接写入 Excel 的 Noise_Diagnostic 工作表。
    """
    groups = [
        ("Topic -1 (noise)", df["topic"] == -1),
        ("Assigned topics", df["topic"] != -1),
        ("All reviews", pd.Series([True] * len(df), index=df.index)),
    ]
    rows = []
    total = len(df)
    for label, mask in groups:
        sub = df[mask]
        n = len(sub)
        dist = sub["sentiment"].value_counts()
        rated = sub["authorRating"].dropna()
        rows.append({
            "Group": label,
            "Reviews": n,
            "Share (%)": round(n / total * 100, 1) if total else 0.0,
            "Negative (%)": round(dist.get("Negative", 0) / n * 100, 1) if n else None,
            "Neutral (%)": round(dist.get("Neutral", 0) / n * 100, 1) if n else None,
            "Positive (%)": round(dist.get("Positive", 0) / n * 100, 1) if n else None,
            "Mean Rating (rated only)": round(rated.mean(), 2) if len(rated) else None,
            "Mean Word Count": round(sub["doc"].str.split().str.len().mean(), 1) if n else None,
        })
    return pd.DataFrame(rows)


def disagreement_examples_table(df):
    """列出两类典型分歧样例：8-10 星但 VADER 判负、1-3 星但 VADER 判正，各 5 条。

    星级与文本评价并不等同，样例仅作定性说明。
    参数：df — 已含 authorRating、vader_compound、sentiment、vader_sentences。
    """
    pos_star_neg_text = df[(df["star_sentiment"] == "Positive") &
                           (df["sentiment"] == "Negative")].sort_values("vader_compound").head(5)
    neg_star_pos_text = df[(df["star_sentiment"] == "Negative") &
                           (df["sentiment"] == "Positive")].sort_values(
        "vader_compound", ascending=False).head(5)
    conflicts = pd.concat([pos_star_neg_text, neg_star_pos_text], ignore_index=True)
    example_cols = ["id", "authorRating", "vader_sentences", "vader_compound",
                    "sentiment", "doc"]
    disagreement_examples = conflicts[example_cols].copy()
    disagreement_examples["doc"] = disagreement_examples["doc"].str[:300]
    return disagreement_examples


def star_distribution_tables(df):
    """以星级分值（1-10，不做三分）为参照，输出两张描述统计表。

    表 A（Star_Distribution 上半部分）：1-10 星逐分一行，报告条数、占有星比例、
      各 VADER 情感档占比与平均句级 compound；底部附「All rated reviews」与
      「Unrated (no star)」两行。无星评论保留 NaN，绝不填 0 或 -1——0/-1 不是
      1-10 量表的合法分值，会在均值、中位数与 Spearman 秩中把无星误当作「低于 1 星」。
    表 B（Star_Distribution 下半部分）：按 VADER 三分类看原始星级的条数、均值、
      中位数与平均 compound，附 Spearman 秩相关（成对删除，n = 有星条数）。

    星级是序数评分而非无噪声金标签，故相关性与均值
      只用于说明两套口径的收敛趋势与分歧规模，不称作「准确率」。

    返回：(table_a, table_b, corr_info)；corr_info 为 dict，缺 scipy 时为 None。
    """
    rated = df[df["authorRating"].notna()].copy()
    unrated = df[df["authorRating"].isna()].copy()
    n_rated = len(rated)

    def _dist_block(sub, label, reviews, share):
        dist = sub["sentiment"].value_counts()
        return {
            "Row": label,
            "Reviews": reviews,
            "Share_of_Rated (%)": share,
            "VADER_Negative (%)": round(dist.get("Negative", 0) / len(sub) * 100, 1) if len(sub) else None,
            "VADER_Neutral (%)": round(dist.get("Neutral", 0) / len(sub) * 100, 1) if len(sub) else None,
            "VADER_Positive (%)": round(dist.get("Positive", 0) / len(sub) * 100, 1) if len(sub) else None,
            "Mean_VADER_Compound": round(sub["vader_compound"].mean(), 3) if len(sub) else None,
        }

    rows_a = []
    for star in range(1, 11):
        sub = rated[rated["authorRating"] == star]
        if len(sub) == 0:
            continue
        rows_a.append(_dist_block(sub, f"{star} stars", len(sub),
                                  round(len(sub) / n_rated * 100, 1) if n_rated else None))
    rows_a.append(_dist_block(rated, "All rated reviews", n_rated, 100.0 if n_rated else None))
    # 无星行：星级与占有星比例留空（"—"），只报告 VADER 分布与平均 compound
    unrated_row = _dist_block(unrated, "Unrated (no star)", len(unrated), "—")
    rows_a.append(unrated_row)
    table_a = pd.DataFrame(rows_a)

    rows_b = []
    for label in ["Negative", "Neutral", "Positive"]:
        sub = rated[rated["sentiment"] == label]
        stars = sub["authorRating"]
        rows_b.append({
            "VADER_Sentiment": label,
            "Reviews (rated)": len(sub),
            "Mean_Star_Rating": round(stars.mean(), 2) if len(sub) else None,
            "Median_Star_Rating": round(float(stars.median()), 1) if len(sub) else None,
            "Mean_VADER_Compound": round(sub["vader_compound"].mean(), 3) if len(sub) else None,
        })
    rows_b.append({
        "VADER_Sentiment": "All rated reviews",
        "Reviews (rated)": n_rated,
        "Mean_Star_Rating": round(rated["authorRating"].mean(), 2) if n_rated else None,
        "Median_Star_Rating": round(float(rated["authorRating"].median()), 1) if n_rated else None,
        "Mean_VADER_Compound": round(rated["vader_compound"].mean(), 3) if n_rated else None,
    })
    rows_b.append({
        "VADER_Sentiment": "Unrated (no star)",
        "Reviews (rated)": "—",          # 明确该行不在有星统计内，避免混淆
        "Mean_Star_Rating": "—",
        "Median_Star_Rating": "—",
        "Mean_VADER_Compound": round(unrated["vader_compound"].mean(), 3) if len(unrated) else None,
    })
    table_b = pd.DataFrame(rows_b)

    corr_info = None
    if n_rated >= 3 and rated["authorRating"].nunique() > 1:
        try:
            from scipy.stats import pearsonr, spearmanr
            rho, p_rho = spearmanr(rated["authorRating"], rated["vader_compound"])
            r, p_r = pearsonr(rated["authorRating"], rated["vader_compound"])
            corr_info = {
                "n": n_rated,
                "spearman_rho": round(float(rho), 3),
                "spearman_p": float(p_rho),
                "pearson_r": round(float(r), 3),
                "pearson_p": float(p_r),
            }
        except (ImportError, ValueError):
            # 常数序列、NaN 或异常输入时 scipy 会抛 ValueError，此时仅跳过相关性说明
            corr_info = None
    return table_a, table_b, corr_info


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
            "Assigned Label": manual_label(t),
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
    因此首条在发生降级时并非「最高 Wilson 下界」，Excel 列名统一写作
    "Example 1 (representative)"，不再声称固定排序口径。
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
            "topic_probability", ascending=False, na_position="last"
        )
        return pd.concat([voted, low, rest], ignore_index=True).head(n)
    return pool.sort_values(
        "topic_probability", ascending=False, na_position="last"
    ).head(n)


def make_heatmap(crosstab, path):
    """生成英文主题-情感热力图（行百分比），保存为 150 dpi PNG。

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
    ax.set_title("Hamnet IMDb Reviews: Topic - Sentiment (%)")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Topic")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_static_charts(model, topic_table, df):
    """用 matplotlib 生成两张静态 PNG（不依赖 kaleido），便于直接插入 Word。

    - topic_keywords_barchart.png : 各主题 TOP5 c-TF-IDF 关键词得分
    - topic_sizes.png             : 各主题评论数（含 -1 噪声）
    热力图 topic_sentiment_heatmap.png 另由 main() 调用 make_heatmap() 生成；
    三张静态 PNG 合计由本函数与 make_heatmap() 共同产出。

    为什么单独用 matplotlib 而不依赖 kaleido：
      Plotly 导出 PNG 需要浏览器驱动 kaleido，安装易受网络与版本影响；
      静态图用 matplotlib 直接绘制「不依赖额外可选依赖」，插 Word 最稳。

    参数：
      model      — 训练好的 BERTopic 模型，用 get_topic(t) 取关键词与得分；
      topic_table— 主题汇总表，提供有效主题编号列表；
      df         — 含 topic 列的影评表，用于统计主题规模。
    实现说明：
      图 2：cols=2 两列子图，np.ceil(len(topics)/cols) 算所需行数；
        所有子图共用统一 x 轴（上限取各主题 TOP5 得分的全局最大值，随语料动态计算）；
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
    if not topics:
        print("      [skip] static charts: no valid topics")
        return

    # 图 2：各主题 TOP5 关键词，按 c-TF-IDF 贡献度排序；统一 x 轴以便跨主题比较
    all_kw_scores = [s for t in topics for _, s in (model.get_topic(t) or [])[:5]]
    global_max = max(all_kw_scores, default=0.0)
    cols = 2
    rows = int(np.ceil(len(topics) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, t in zip(axes, topics):
        pairs = (model.get_topic(t) or [])[:5]
        words = [w for w, _ in pairs][::-1]
        scores = [s for _, s in pairs][::-1]
        ax.barh(words, scores, color="#3b7ea1")
        if global_max > 0:
            ax.set_xlim(0, global_max)
        ax.set_title(f"Topic {t}: {manual_label(t)}", fontsize=9)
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
        - topics_over_time(docs_for_time, times_for_time, nr_bins=8)：
          先把 submissionDate 用 pd.to_datetime(..., errors="coerce") 转日期，
          以日期列本身（而非 astype(str) 后的 "NaT" 字符串）筛出有效行，
          并同步过滤文档与时间标签，保证两者长度一致；有效日期 > 60 条才绘制，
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
        # 图 4：按年月分箱的动态主题趋势；errors="coerce" 把非法日期转 NaT。
        # 必须先按有效日期同时筛选文档与时间标签，否则长度不匹配会直接报错；
        # 且 ym 已 astype(str)，NaT 会变成字符串 "NaT"，不能用 ym.notna() 判断有效性。
        dates = pd.to_datetime(df["submissionDate"], errors="coerce")
        ym = dates.dt.to_period("M").astype(str)
        valid = dates.notna()
        if valid.sum() > 60:   # 有效日期太少则跳过，避免趋势图无意义
            docs_for_time = [d for d, v in zip(tokenized_docs, valid) if v]
            times_for_time = ym[valid].tolist()
            tot = model.topics_over_time(docs_for_time, times_for_time, nr_bins=8)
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
        -> Step 6 BERTopic 主题簇 -> Step 7 交叉表与诊断
        -> Step 8 导出工作表 + 静态 PNG + Plotly 交互 HTML（数量随平台字段而定）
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
    # Step 7：主题-VADER 情感交叉表、主题关键词与代表评论、三项诊断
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
    ct.index.name = "Topic"                      # 写出 Excel 时首列表头明确为 Topic
    if not ct.empty:
        make_heatmap(ct, HEATMAP_PATH)
    else:
        print("      [skip] heatmap: no assigned topics")

    # 平台自适应：只有成对赞/踩时才有 helpfulness_ratio 与 Wilson 下限列。
    has_votes = "helpfulness_ratio" in df.columns
    # 代表评论按「>=5 票 Wilson 下限 -> >=1 票 -> 零票 topic_probability」三级降级，
    # 首条不保证总是最高 Wilson 下界，故列名固定为 "Example 1 (representative)"。
    example1_label = "Example 1 (representative)"
    rows = []
    for t in valid_topics:
        # model.get_topic(t)[:10]：按 c-TF-IDF 贡献度降序返回该主题 TOP10 (词, 得分)；
        # 空主题时 get_topic(t) 可能返回 None，与 save_static_charts() 保持一致保护
        words = [w for w, _ in (model.get_topic(t) or [])[:10]]
        # 代表评论不再按原始比率挑，改由 pick_representative_reviews() 做三级降级
        sample = pick_representative_reviews(df, t, n=3)
        rows.append({
            "Topic": t,
            # 人工命名表 topic_names.csv；未命名的主题退回自动编号 Topic N
            "Assigned Label": manual_label(t),
            "Reviews": int((df["topic"] == t).sum()),
            "TOP10 Keywords": ", ".join(words),
            example1_label: sample["doc"].iloc[0][:300] if len(sample) > 0 else "",
            "Example 2": sample["doc"].iloc[1][:300] if len(sample) > 1 else "",
        })
    topic_table = pd.DataFrame(rows)

    # 文档级聚类结果：get_document_info() 返回每篇文档的 Topic/Probability/Name 等，
    # insert(pos, col, values) 把星级、VADER 情感、星级对照与有用性比率并排插入前几列。
    doc_info = model.get_document_info(df["doc"].tolist())
    doc_info.insert(1, "rating", df["authorRating"].values)
    doc_info.insert(2, "sentiment", df["sentiment"].values)
    doc_info.insert(3, "star_sentiment", df["star_sentiment"].values)
    if has_votes:
        doc_info.insert(4, "helpfulness_ratio", df["helpfulness_ratio"].values)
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

    # 诊断三：典型分歧样例（不改动 sentiment 列）
    disagreement_examples = disagreement_examples_table(df)

    # 诊断四：星级分值（不三分）与 VADER 分布的两张统计表
    star_dist_a, star_dist_b, star_corr = star_distribution_tables(df)
    print("\n      [表 A：原始星级-VADER 分布 / Raw star rating vs. VADER]")
    print(star_dist_a.to_string(index=False))
    print("\n      [表 B：按 VADER 三分类看原始星级 / Raw star rating by VADER class]")
    print(star_dist_b.to_string(index=False))
    if star_corr is not None:
        print(f"      Spearman rho = {star_corr['spearman_rho']} "
              f"(p = {star_corr['spearman_p']:.2e}, n = {star_corr['n']}); "
              f"Pearson r = {star_corr['pearson_r']}")

    # 停用词数量随外部 stopwords.txt 变化，运行时动态填入参数表，避免代码写死统计值
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    stop_words_value = (f"sklearn English {len(ENGLISH_STOP_WORDS)} + "
                        f"stopwords.txt ({len(load_domain_stopwords())}) = "
                        f"{len(get_english_stopwords())}")
    PARAMETERS["vectorizer_stop_words"] = stop_words_value
    for i, row in enumerate(HYPERPARAMETER_NOTES):
        if row[1] == "stop_words":
            HYPERPARAMETER_NOTES[i] = (row[0], row[1], stop_words_value, row[3], row[4])
            break

    # 把 HYPERPARAMETER_NOTES 元组列表转成 DataFrame，随结果导出，实现参数全程留痕
    param_table = pd.DataFrame(
        [{"Module": m, "Parameter": p, "Value": v, "Function": f, "Tuning": t}
         for m, p, v, f, t in HYPERPARAMETER_NOTES]
    )

    # ---------------------------------------------------------------------------
    # Step 8：导出 Excel（8 张工作表，含成对投票时）、静态 PNG 与 Plotly 交互 HTML
    # ---------------------------------------------------------------------------
    print("[8/8] 导出结果 / Exporting Excel and visualizations...")
    base_detail_cols = ["id", "submissionDate", "authorRating", "sentiment",
                        "star_sentiment", "vader_compound", "vader_sentences",
                        "topic", "topic_name", "helpfulUpVotes", "helpfulDownVotes",
                        "helpfulness_ratio", "vote_count", "wilson_lower", "summary", "text"]
    # 只保留实际存在的列；其他平台的 likes/views/comments 等原样透传，不补 0。
    detail_cols = [c for c in base_detail_cols if c in df.columns]
    detail_cols += [c for c in OPTIONAL_ENGAGEMENT_COLS
                    if c in df.columns and c not in detail_cols]
    # ExcelWriter(engine="openpyxl")：支持 .xlsx 与多工作表写入；
    # 每个 to_excel 指定 sheet_name，index=False 避免把 DataFrame 行号写成额外一列。
    with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as writer:
        df[detail_cols].to_excel(writer, sheet_name="Review_Details", index=False)
        ct.to_excel(writer, sheet_name="Topic_x_Sentiment", index=True)  # index.name="Topic"
        topic_table.to_excel(writer, sheet_name="Topics_Keywords_Examples", index=False)
        noise_table.to_excel(writer, sheet_name="Noise_Diagnostic", index=False)
        disagreement_examples.to_excel(writer, sheet_name="Disagreement_Examples", index=False)
        if helpfulness_table is not None:   # 无成对投票时该表不存在
            helpfulness_table.to_excel(writer, sheet_name="Topic_Helpfulness", index=False)
        # 原始星级统计表：同一工作表上下排布表 A 与表 B，附相关性说明
        dist_sheet = "Star_Distribution"
        star_dist_a.to_excel(writer, sheet_name=dist_sheet, startrow=1, index=False)
        star_dist_b.to_excel(writer, sheet_name=dist_sheet,
                             startrow=len(star_dist_a) + 5, index=False)
        ws_dist = writer.sheets[dist_sheet]
        ws_dist.cell(row=1, column=1,
                     value="Table A: Raw star rating (1-10) vs. VADER distribution; "
                           "unrated = missing (NaN), never coded 0/-1")
        ws_dist.cell(row=len(star_dist_a) + 5, column=1,
                     value="Table B: Raw star rating by VADER sentiment class")
        if star_corr is not None:
            ws_dist.cell(row=len(star_dist_a) + 5 + len(star_dist_b) + 2, column=1,
                         value=f"Spearman rho = {star_corr['spearman_rho']}, "
                               f"p = {star_corr['spearman_p']:.2e}, n = {star_corr['n']}; "
                               f"Pearson r = {star_corr['pearson_r']} (rated reviews only)")
        param_table.to_excel(writer, sheet_name="Hyperparameters", index=False)

    # 静态 PNG 与交互 HTML 分别存入 results/<SOURCE_NAME>/images/ 与 html/
    save_static_charts(model, topic_table, df)
    saved_viz = save_visualizations(model, tokenized_docs, df)

    # 控制台汇总：主题数与噪声比例
    noise_n = int((df["topic"] == -1).sum())
    noise_pct = noise_n / len(df) * 100 if len(df) else 0.0
    print(f"完成 / DONE | 主题 / Topics: {len(topic_table)} | "
          f"噪声 / Noise (-1): {noise_n} ({noise_pct:.1f}%)")
    print(f"      结果目录 / Results: {RESULTS_DIR}")
    print(f"      Excel: {EXCEL_PATH} | 文档级聚类: {CLUSTERING_PATH}")
    print(f"      静态图 / PNG ({IMAGES_DIR}): topic_sentiment_heatmap.png, "
          f"topic_keywords_barchart.png, topic_sizes.png")
    print(f"      交互图 / HTML ({HTML_DIR}): "
          f"{', '.join(saved_viz) if saved_viz else 'none'}")


# 仅在直接运行本脚本时执行 main()；被 import 做单元测试时不自动跑完整流程。
if __name__ == "__main__":
    main()
