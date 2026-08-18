# Environment Health AI Platform V9.1

面向环境健康科研的可训练、可部署平台，整合以下能力：

- **PubMed / PMC 全文获取**：先检索 PubMed，再解析 PMCID 并读取 PMC JATS XML 的正文、章节、表格文字、图注、附录与参考文献文本；默认不把摘要冒充全文。
- **PubMedBERT NER**：使用 `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` 作为 token classification 主干，支持长文档分块推理、Kaggle/本机微调、保存与热加载。
- **污染物—疾病知识图谱**：Neo4j 保存 `Pollutant`、`Disease`、`Article`、`Evidence` 节点，关系保留证据原句、置信度、PMID/PMCID 和来源。
- **LLM Multi-Agent**：Supervisor、Literature、Knowledge Graph、Risk、Report Agent；预留 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`，兼容 Chat Completions 或 Responses API。
- **实时 AQI 与预测**：读取当前 AQI、污染物浓度和最多七天小时预测，并与人群特征合并进入本地风险模型。
- **FastAPI**：提供全文、NER、RAG、Neo4j、AQI、训练、Agent 分析及模型下载接口。
- **Kaggle 训练与本地部署**：支持附加 Kaggle 数据集、`kagglehub` 下载、上传训练表格；训练后生成 `.joblib`、Transformers 模型目录和完整部署 ZIP。

> 风险结果用于科研筛查和工程验证，不是临床诊断、医疗器械输出或个体治疗建议。

## 1. 架构

```text
用户问题 / 文献文件 / 实时坐标 / 训练数据
                    │
             Supervisor Agent
                    │
      ┌─────────────┼──────────────┐
      │             │              │
Literature Agent  KG Agent      Risk Agent
PubMed→PMC全文    Neo4j          Open-Meteo AQI
PubMedBERT NER    证据原句        本地训练模型
RAG/关系抽取      可追溯关系       风险预测
      └─────────────┼──────────────┘
                    │
              Report LLM Agent
                    │
          结构化 JSON + 中文报告
```

## 2. 本机快速启动

推荐并校验 Python 3.10–3.12。安装脚本只接受二进制 wheel，不会回退到旧式 `setup.py egg_info`。

```bash
cd environment_health_ai_platform_v9
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python scripts/install_dependencies.py
cp .env.example .env
```

在 `.env` 中至少修改：

```dotenv
NCBI_EMAIL=你的真实邮箱
NEO4J_PASSWORD=一个安全密码

# LLM 可选；填写后 Agent 自动启用
LLM_BASE_URL=https://你的兼容服务/v1
LLM_API_KEY=你的API密钥
LLM_MODEL=模型名称
LLM_API_MODE=chat_completions
```

同时启动 Neo4j 与 API：

```bash
docker compose up --build
```

服务地址：

- FastAPI Swagger：`http://localhost:8000/docs`
- Neo4j Browser：`http://localhost:7474`
- 健康检查：`http://localhost:8000/health`

不使用 Docker 时，可单独启动 API：

```bash
uvicorn ehai.main:app --host 0.0.0.0 --port 8000 --reload
```

## 3. “全文”处理规则

PubMed 本身主要提供书目信息和摘要，不能保证每篇文章都有可合法读取的全文。本项目采用以下明确规则：

1. PubMed 搜索得到 PMID。
2. 通过 PubMed 记录或 ELink 解析 PMCID。
3. 只有取得 PMC JATS XML 且存在正文 `<body>` 时，才标记 `full_text_available=true`。
4. `require_full_text=true` 时，无 PMC 正文的文章被跳过，不会把摘要填进 `full_text`。
5. 对用户有权使用的 PDF、NXML/XML、TXT、Markdown，可调用上传接口读取完整可提取文本。
6. 扫描型 PDF 没有文本层时会返回警告；当前包不自动执行 OCR。

示例：

```bash
curl -X POST http://localhost:8000/literature/search-fulltext \
  -H "Content-Type: application/json" \
  -d '{"query":"PM2.5 asthma","max_results":3,"require_full_text":true}'
```

上传本地全文：

```bash
curl -X POST http://localhost:8000/literature/upload-fulltext \
  -F "file=@article.pdf" \
  -F "run_ner=true" \
  -F "ingest_graph=true"
```

## 4. PubMedBERT NER

基础 checkpoint 是预训练语言模型，**必须经过 token classification 微调后，才能作为学习型 NER 使用**。未找到本地微调模型时，API 会返回 `model_ready=false`，并仅在启用时使用带 `backend=lexicon_fallback` 标记的污染物/疾病词典结果，不会声称它来自 PubMedBERT。

支持的 NER 数据格式：

### CoNLL/TXT

```text
PM2.5 B-POLLUTANT
exposure O
increases O
asthma B-DISEASE
risk O

Lead B-POLLUTANT
causes O
...
```

### CSV：逐 token

```csv
sentence_id,token,label
1,PM2.5,B-POLLUTANT
1,exposure,O
1,asthma,B-DISEASE
```

### CSV/JSON：列表

```json
{"tokens":["PM2.5","exposure","asthma"],"labels":["B-POLLUTANT","O","B-DISEASE"]}
```

API 训练：

```bash
curl -X POST http://localhost:8000/training/ner \
  -F "file=@ner_train.conll" \
  -F "epochs=3" \
  -F "batch_size=8" \
  -F "learning_rate=0.00002"
```

训练输出保存到 `models/pubmedbert_ner/`，并写入部署 ZIP。

## 5. 污染物—疾病 Neo4j 图谱

核心模式：

```text
(Pollutant)-[:HAS_EVIDENCE]->(Evidence)-[:SUPPORTS]->(Disease)
(Evidence)-[:FROM_ARTICLE]->(Article)
(Pollutant)-[:ASSOCIATED_WITH {evidence_count, relation_types}]->(Disease)
```

`Evidence` 保存：

- 全文证据原句；
- 自动关系类型；
- 抽取置信度；
- PMID、PMCID、文章标题；
- 抽取来源。

初始化示例图谱：

```bash
curl -X POST http://localhost:8000/kg/seed
```

`data/seed_pollutant_disease.csv` 只用于演示 schema，所有行都标记为 `demo_seed_not_for_scientific_use`。科研使用时应通过全文抽取或人工审核数据替换。

## 6. 实时 AQI 与风险预测

实时接口：

```bash
curl "http://localhost:8000/aqi/current?latitude=34.0522&longitude=-118.2437"
curl "http://localhost:8000/aqi/forecast?latitude=34.0522&longitude=-118.2437&forecast_days=3"
```

风险预测会合并：

- `us_aqi`、PM2.5、PM10、NO₂、SO₂、O₃、CO；
- 用户提供的年龄、吸烟、哮喘、心血管疾病等字段；
- 上传数据集训练得到的任意额外特征。

模型未训练时返回 `transparent_rule_based_screening_fallback`，并明确 `calibrated_probability=false`。训练后自动切换到本地 `.joblib` 模型。

## 7. Kaggle 直接训练

仓库附带的 `environment_health_AI_platform_V9_fullstack.ipynb` 可直接上传 Kaggle Notebook。建议：

1. 开启 Internet，便于安装依赖、下载模型及调用外部 API。
2. 训练 PubMedBERT 时启用 GPU。
3. 在右侧 **Input** 附加数据集，或填写 `KAGGLE_DATASET_HANDLE="owner/dataset"`。
4. 设置 `TARGET_COLUMN`；`FEATURE_COLUMNS=[]` 表示除目标列外全部使用。
5. 执行风险或 NER 训练单元。
6. 最后执行部署打包单元，下载 `environment_health_ai_deployment_bundle.zip`。

Python 调用：

```python
from ehai.training import KaggleDataManager, train_risk_from_source

manager = KaggleDataManager()
source = manager.resolve(
    dataset_handle="owner/environment-health-dataset",  # 或 local_path
)
result = train_risk_from_source(
    source,
    target_column="target",
    feature_columns=["us_aqi", "pm2_5", "age", "asthma"],
    task="classification",
    positive_label=1,
)
print(result)
```

## 8. 通过 FastAPI 上传风险数据训练

```bash
curl -X POST http://localhost:8000/training/risk \
  -F "file=@risk_training.csv" \
  -F "target_column=target" \
  -F 'feature_columns=["us_aqi","pm2_5","pm10","age","asthma"]' \
  -F "task=classification" \
  -F "positive_label=1"
```

训练完成后：

- 模型：`models/environment_health_risk.joblib`
- 部署包：`artifacts/environment_health_ai_deployment_bundle.zip`
- 下载：`GET /models/download`

## 9. LLM Agent

填写 `.env` 后无需改源代码：

```dotenv
LLM_BASE_URL=https://provider.example/v1
LLM_API_KEY=replace_me
LLM_MODEL=your-model
LLM_API_MODE=chat_completions
```

完整分析：

```bash
curl -X POST http://localhost:8000/agent/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "question":"PM2.5 与哮喘的全文证据和当前风险是什么？",
    "latitude":34.0522,
    "longitude":-118.2437,
    "profile":{"age":68,"asthma":true},
    "max_articles":3,
    "ingest_graph":true
  }'
```

若 LLM 未配置或调用失败，系统返回结构化证据和确定性中文报告，不会中断其他模块。

## 10. 主要 API

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/health` | 查看 Neo4j、NER、风险模型和 LLM 状态 |
| POST | `/literature/search-fulltext` | PubMed→PMC 全文检索 |
| POST | `/literature/upload-fulltext` | 上传并解析 PDF/XML/TXT 全文 |
| POST | `/ner/extract` | 长文本 NER |
| POST | `/rag/build` | 从完整文章建立向量索引 |
| POST | `/rag/query` | 全文语义检索 |
| GET | `/kg/relations` | 查询污染物—疾病图谱 |
| POST | `/kg/ingest` | 写入带证据关系 |
| GET | `/aqi/current` | 当前 AQI/污染物浓度 |
| GET | `/aqi/forecast` | 小时 AQI 预测 |
| POST | `/risk/predict` | 本地风险预测 |
| POST | `/training/risk` | 上传表格训练风险模型 |
| POST | `/training/ner` | 微调 PubMedBERT NER |
| POST | `/agent/analyze` | 完整 Multi-Agent 分析 |
| GET | `/models/download` | 下载模型与部署包 |

## 11. 测试

```bash
pytest
python -m compileall ehai
```


## 13. 安装错误排查

若旧版 Notebook 曾显示 `metadata-generation-failed`：

1. 使用本版本的 `scripts/install_dependencies.py`，不要继续执行旧的静默 `pip install -q ...` 单元。
2. 确认解释器为 Python 3.10、3.11 或 3.12；Python 3.13 会被安装脚本提前拦截并给出明确提示。
3. `seqeval` 已从依赖中移除，NER 的 BIO/BILOU 实体级 precision、recall、F1 和 token accuracy 由 `ehai.training.compute_ner_metrics` 内置计算。
4. `faiss-cpu` 改为可选 wheel；没有兼容 wheel 时自动继续使用 NumPy 余弦检索后端。
5. Jupyter/Kaggle 安装完成后重启一次 kernel，再从项目导入包。

诊断安装命令：

```bash
python scripts/install_dependencies.py
```

跳过可选 FAISS：

```bash
python scripts/install_dependencies.py --skip-faiss
```

## 14. 生产注意事项

- 对公网开放前，应添加身份认证、速率限制、审计日志、上传病毒扫描和更严格的 CORS。
- 大规模训练不应与在线推理共用单个 API 进程；可把训练任务迁移到独立 worker/队列。
- 自动 NER 与关系抽取需要领域标注集评估；知识图谱证据应经过人工审核或置信度门槛。
- AQI 数据是外部服务返回的当前/预测数据；应保留时间、位置和来源字段，不应当作个人真实暴露剂量。
- 模型部署前应进行外部验证、校准、偏差分析、数据漂移监控和适用范围说明。
