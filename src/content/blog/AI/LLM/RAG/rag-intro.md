---
title: "RAG 入门：检索增强生成"
date: 2024-02-05
tags: ["AI", "LLM", "RAG"]
description: "什么是 RAG？为什么需要它？本文介绍 RAG 的基本原理和典型应用场景。"
---

RAG（Retrieval-Augmented Generation，检索增强生成）是目前最实用的 LLM 应用架构之一。它解决了一个核心问题：**模型的知识是固定的，但现实世界的信息是动态的**。

## 为什么需要 RAG

纯粹的 LLM 存在几个限制：

- **知识截止日期**：模型训练数据有时间限制，不了解最新信息
- **私有数据盲区**：模型不知道你公司内部的文档、数据库
- **幻觉问题**：模型可能自信地给出错误答案

RAG 通过在推理时动态检索相关文档来弥补这些不足。

## RAG 的基本流程

```
用户提问
    ↓
将问题转为向量（Embedding）
    ↓
在向量数据库中检索相似文档
    ↓
将检索到的文档 + 原始问题组合成 Prompt
    ↓
发送给 LLM 生成最终回答
```

用伪代码表示：

```python
def rag_query(question: str) -> str:
    # 1. 将问题转为向量
    query_embedding = embed(question)

    # 2. 检索相关文档
    relevant_docs = vector_db.search(query_embedding, top_k=3)

    # 3. 构建增强后的 Prompt
    context = "\n\n".join(relevant_docs)
    prompt = f"""
    根据以下参考资料回答问题：

    {context}

    问题：{question}
    """

    # 4. 调用 LLM
    return llm.generate(prompt)
```

## 核心组件

### 向量数据库

存储文档的向量表示，支持相似度搜索。常见选择：

| 工具 | 特点 |
|------|------|
| Chroma | 轻量，适合本地开发 |
| Pinecone | 云托管，易于扩展 |
| Weaviate | 开源，功能丰富 |
| pgvector | 基于 PostgreSQL，无需额外服务 |

### Embedding 模型

将文本转为稠密向量。常用：

- `text-embedding-ada-002`（OpenAI）
- `bge-large-zh`（中文效果好）
- `nomic-embed-text`（本地运行）

### 文档分块（Chunking）

长文档需要切分成适当大小的块。常见策略：

- **固定长度**：按字符数切分，简单但可能截断语义
- **按段落**：保留语义完整性
- **递归字符切分**：LangChain 默认策略，较为实用

## 提升 RAG 效果的技巧

1. **优化 chunk 大小**：通常 512-1024 token 是较好的起点
2. **添加元数据**：在每个 chunk 中附加来源、章节等信息
3. **混合检索**：结合向量检索和关键词检索（BM25）
4. **重排序（Reranking）**：用更精确的模型对初步检索结果重新排序

## 简单实践

用 LangChain + Chroma 快速搭建一个本地 RAG：

```python
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings

# 加载文档
loader = TextLoader("my_docs.txt")
docs = loader.load()

# 切分
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# 存入向量库
db = Chroma.from_documents(chunks, OpenAIEmbeddings())

# 检索
results = db.similarity_search("你的问题", k=3)
```

RAG 是构建知识库问答、文档助手、企业搜索等应用的基础架构，值得深入学习。
