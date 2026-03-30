---
title: "Prompt Engineering 基础"
date: 2024-01-15
tags: ["AI", "LLM", "Prompt Engineering"]
description: "介绍 Prompt Engineering 的基本概念、核心原则和入门技巧。"
---

Prompt Engineering 是指设计和优化输入给大语言模型（LLM）的提示词，以获得更准确、更有用的输出。随着 GPT-4、Claude 等模型的普及，这项技能变得越来越重要。

## 什么是 Prompt

Prompt 就是你发送给模型的输入文本。它可以是一个问题、一段指令、一个示例，或者它们的组合。模型根据 prompt 生成对应的输出。

一个简单的例子：

```
请将以下英文翻译成中文：
"The quick brown fox jumps over the lazy dog."
```

## 核心原则

### 1. 清晰明确

模糊的 prompt 会导致模糊的输出。尽量把你想要的结果描述清楚。

**差的写法：**
```
写一篇文章
```

**好的写法：**
```
写一篇 500 字左右的技术博客文章，介绍什么是 Transformer 架构，
面向有 Python 基础但没有深度学习经验的读者。
```

### 2. 提供上下文

给模型足够的背景信息，让它理解你的需求场景。

```
我是一名后端工程师，正在学习 React。
请用类比的方式解释 React 中的 useState hook，
把它比作我熟悉的后端概念。
```

### 3. 指定输出格式

如果你需要特定格式的输出，明确说明。

```
列出 5 个 Python 异步编程的最佳实践。
请用 Markdown 列表格式输出，每条附带一句话解释。
```

## 基本 Prompt 类型

| 类型 | 描述 | 适用场景 |
|------|------|----------|
| Zero-shot | 直接提问，不给示例 | 简单任务、通用问题 |
| Few-shot | 给出 1-3 个示例再提问 | 需要特定格式或风格 |
| Chain-of-thought | 要求模型逐步推理 | 数学题、逻辑推理 |
| Role prompting | 给模型分配角色 | 专业领域问答 |

## 一个实用技巧：角色设定

给模型分配一个具体的角色，往往能显著提升输出质量：

```
你是一位有 10 年经验的 Python 高级工程师，
擅长代码审查和性能优化。
请审查以下代码并指出潜在问题：

def get_users(db):
    users = []
    for id in range(1, 1000):
        user = db.query(f"SELECT * FROM users WHERE id={id}")
        users.append(user)
    return users
```

## 总结

Prompt Engineering 的本质是**和模型有效沟通**。核心要点：

- 清晰描述目标
- 提供必要上下文
- 指定期望格式
- 迭代改进

下一篇文章将介绍更进阶的 prompt 模式。
