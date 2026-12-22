# 自然语言处理 MUIA_PLNA

本仓库收录 U-tad 人工智能硕士（MUIA）课程《**自然语言处理**》的教学资料。 

## 课程内容

### Jupyter Notebook

| Notebook | 内容简介 |
|---|---|
| [`01_安装与测试spaCy-instalacion_y_prueba_spacy.ipynb`](01_安装与测试spaCy-instalacion_y_prueba_spacy.ipynb) | 检查运行环境，并用 spaCy 处理中文文本。 |
| [`02_spaCy入门示例-primer_ejemplo_spacy.ipynb`](02_spaCy入门示例-primer_ejemplo_spacy.ipynb) | 用一个中文句子演示 spaCy 的基本处理流程。 |
| [`03_文本规范化实例-normalizacion_texto_caso_practico.ipynb`](03_文本规范化实例-normalizacion_texto_caso_practico.ipynb) | 逐步演示中文文本规范化。 |
| [`04_文本规范化练习-actividad_practica_normalizacion.ipynb`](04_文本规范化练习-actividad_practica_normalizacion.ipynb) | 使用正则表达式进行文本规范化的练习。 |
| [`05_词袋模型与TF-IDF-BoW_Tfidf.ipynb`](05_词袋模型与TF-IDF-BoW_Tfidf.ipynb) | 使用 scikit-learn 和 Gensim 进行 Bag of Words 和 TF-IDF 向量化。 |
| [`06_分类模型评估指标-metricas_clasificacion.ipynb`](06_分类模型评估指标-metricas_clasificacion.ipynb) | 分类模型的评估指标与混淆矩阵。 |
| [`07_文本分类示例-clasificacion_textos_ejemplo.ipynb`](07_文本分类示例-clasificacion_textos_ejemplo.ipynb) | 使用 Bag of Words 和四种经典分类器对保险咨询文本进行分类。 |
| [`08_文本分类推理-inferencia_modelo_clasificacion_textos.ipynb`](08_文本分类推理-inferencia_modelo_clasificacion_textos.ipynb) | 使用 Notebook 07 导出的向量化器和模型进行推理。 |
| [`09_文本分类练习-actividad_practica_clasificacion_textos.ipynb`](09_文本分类练习-actividad_practica_clasificacion_textos.ipynb) | 电信客服消息分类练习。 |
| [`10_LSI基础示例-LSI_ejemplo_basico.ipynb`](10_LSI基础示例-LSI_ejemplo_basico.ipynb) | 使用 Gensim 在体育语料上演示潜在语义索引（LSI）。 |
| [`11_LDA基础示例-LDA_ejemplo_basico.ipynb`](11_LDA基础示例-LDA_ejemplo_basico.ipynb) | 使用 Gensim 在同一体育语料上演示潜在狄利克雷分配（LDA）。 |
| [`12_新闻主题建模示例-LDA_Topic_Modeling_ejemplo_noticias.ipynb`](12_新闻主题建模示例-LDA_Topic_Modeling_ejemplo_noticias.ipynb) | 对英文新闻进行 LDA 主题建模，并根据主题一致性选择主题数量。 |
| [`13_预训练句向量示例-Ejemplo_embeddings_preentrenados.ipynb`](13_预训练句向量示例-Ejemplo_embeddings_preentrenados.ipynb) | 使用多语言 Universal Sentence Encoder（USE）生成 512 维文本 embeddings。 |
| [`14_使用预训练嵌入进行语义搜索-busqueda_semantica_embeddings.ipynb`](14_使用预训练嵌入进行语义搜索-busqueda_semantica_embeddings.ipynb) | 使用 USE 和余弦相似度在中文体育语料中进行语义搜索。 |
| [`15_多层感知机文本分类-MLP_BoW_clasificacion_textos.ipynb`](15_多层感知机文本分类-MLP_BoW_clasificacion_textos.ipynb) | 使用多层感知机（MLP）和 Bag of Words 对保险咨询文本进行分类。 |
| [`16_预训练嵌入文本分类-MLP_Embeddings_clasificacion_textos.ipynb`](16_预训练嵌入文本分类-MLP_Embeddings_clasificacion_textos.ipynb) | 使用多层感知机（MLP）和 USE 预训练 embeddings 对同一批保险咨询文本进行分类。 |

### 语料

| 文件 | 用途 |
|---|---|
| [`保险文本分类数据集-dataset_seguros_clasificacion_textos.csv`](corpus/保险文本分类数据集-dataset_seguros_clasificacion_textos.csv) | 用于 Notebook 07、08、15 和 16 的分类与推理。 |
| [`电信客服WhatsApp数据集-dataset_whatsapp_helpdesk_telco.csv`](corpus/电信客服WhatsApp数据集-dataset_whatsapp_helpdesk_telco.csv) | 用于 Notebook 09 的练习。 |
| [`newsgroups.json`](corpus/newsgroups.json) | 用于 Notebook 12 的主题建模。 |
| [`电影评论数据集-reviews_filmaffinity.csv`](corpus/电影评论数据集-reviews_filmaffinity.csv) | 用于文本分类练习的补充语料。 |

## 克隆仓库

在要保存项目的目录中打开终端，运行以下命令：

```powershell
git clone https://github.com/RicardoMoya/MUIA_PLNA-zh-CN.git
cd MUIA_PLNA-zh-CN
```

进入项目目录后，继续配置运行环境。

## 配置运行环境

使用 Python 3.11 和 [uv](https://github.com/astral-sh/uv)。请在仓库根目录运行以下命令，以便 Jupyter 正确解析相对路径。

**Windows (PowerShell)**

```powershell
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

**Linux**

```bash
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 1. 下载 spaCy 模型

激活虚拟环境后，运行以下命令：

```bash
python -m spacy download zh_core_web_sm
python -m spacy download en_core_web_sm
python -m spacy download es_core_web_sm
```

### 2. 注册 Jupyter 内核

```bash
python -m ipykernel install --user --name muia-plna-zh --display-name "Python (MUIA PLNA)"
```

### 3. 启动 Jupyter Notebook

```bash
python -m jupyter notebook
```


