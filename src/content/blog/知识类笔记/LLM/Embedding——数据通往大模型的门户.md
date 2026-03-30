
---
title: "Embedding：数据通往大模型的门户"
description: "从 one-hot、Word2Vec 到语义空间，梳理 Embedding 作为数据进入大模型的重要入口。"
date: 2026-03-30
tags: ["AI", "LLM", "Embedding"]
---


### Embedding 是什么？
形象的来说，是计算机数据（文本，图像，音频）通往大模型的门户。

Embedding 就是将** 离散的符号映射成高维数学空间里的连续的数学向量**。 便于机器计算相似性和做下游任务。  针对原本的one-hot编码，就是一个降维的过程。在功能上，我们还希望这个数学向量还能表示语义信息。

所以 Embedding 最核心的目标就是：**让语义上相近的对象，在向量空间里也相近。 这个是在设计时希望的原则。**

word2vec 是 Embedding领域最早的一个革命性的产品（Google）。

Word2Vec 在设计之初，就是奔着“把意思相近的词拉到一起”这个目标去的。 它的理论基石是语言学中著名的**分布式假设（Distributional Hypothesis）**：“一个词的含义由它的上下文决定”。

+ **训练机制（以 Skip-gram 为例）：** Word2Vec 的目标函数（Loss Function）被明确设定为：**给定一个中心词，去最大化预测它周围上下文词的概率。**
+ **数学实现：** 两个向量的点积（内积）越大，代表它们越相似。为了降低 Loss，神经网络在反向传播时，会强行把那些**经常出现在相同上下文中的词**（比如“苹果”和“香蕉”都经常出现在“吃”的后面），在多维空间里的坐标推得越来越近。

然后偶然发现， 词向量之间能够进行“加减法算数运算（线性类比）”  且能与真实世界的语义信息进行对应。

$ \vec{v}_{\text{King}} - \vec{v}_{\text{Man}} + \vec{v}_{\text{Woman}} \approx \vec{v}_{\text{Queen}} $  (国王 - 男人 + 女人 = 女王）

所以我认为 Embedding 有两个目标或者作用：

+ 降维，增加信息的利用率，提高信息熵
+ 表示语义信息。



### Embedding 是如何训练出来的
> 语义信息是通过上下文表示的
>

这句话就是 **分布式语义（Distributional Semantics）**是自然语言处理（NLP）和语言学中的一个核心理论框架。它的核心思想可以用英国语言学家 J.R. Firth 在 1957 年提出的一句名言来概括：

> _"You shall know a word by the company it keeps." （通过一个词的上下文，你就能认识这个词。）_
>

简单来说，**分布式语义假设：如果两个词经常出现在相似的上下文中，那么它们在语义上也是相似的。**

** 分布式语义并不是一种具体的算法，而是一种认识论。它告诉计算机：不要去纠结一个词在人类世界里的绝对定义，去统计它在海量数据中的分布规律，规律本身即是语义。  **

****

 训练词向量，本质上是在设计一个任务，让模型为了完成这个任务，不得不学出有用的词表示。  

我觉得这个也是整个深度学习的原则，设定好功能或者目标，然后根据这个结构的功能或者目标设置一个任务（自监督，监督，无监督）然后通过反向传播和梯度下降法，模型就能实现我们想要的功能。



训练Embedding，给它一个**语言任务**，比如：

+  根据上下文预测中心词  
+  根据一个词预测它附近的词 

让模型从上下文统计规律里，提炼出词与词之间的语义关系。  



### Embedding主要分成 两类：
+ 静态的 浅层表示学习 (Word2Vec / GloVe  ） 它们通过预测上下文（CBOW/Skip-gram ) 强迫模型学习到蕴含丰富语义的词向量。  
+  上下文动态表示 (Transformers / BERT / GPT)   传统的 Word2Vec 中，一个词只有一个固定的向量（例如“苹果”既是水果也是公司）。而现代大模型将分布式语义推向了极致：词的表示不再是静态的，而是根据它**当前所处的整句话（完整的上下文分布）**动态计算出来的（Contextualized Embeddings）但是这个动态依赖了Attention。  



#### Word2Vec  （Word to vector）
有两种架构：

##### 1. CBOW (Continuous Bag-of-Words)：用周围猜中间  “连续词套模型”
+ **核心思想：** 给定一个词的上下文（周围的词），预测这个目标词。
+ **生活类比：** 类似于做英语考试中的“完形填空”。例如：`The cat sits on the [?]`，模型需要根据 `The`, `cat`, `sits`, `on`, `the` 来预测 `mat`。
+ **工作机制：** 1. 输入上下文词的 One-hot 向量。 2. 将这些向量乘以权重矩阵，映射到隐藏层。在隐藏层中，上下文的词向量会被**求和或取平均**（这就是为什么叫 Bag-of-Words，因为它丢失了词序信息）。 3. 隐藏层的输出再经过另一个权重矩阵，使用 Softmax 预测词表中每一个词是目标词的概率。
+ **特点：** 训练速度快，对高频词的表示学习得更好。因为上下文被平均了，它相当于对数据进行了一定程度的平滑处理。

##### 2. Skip-gram：用中间猜周围
+ **核心思想：** 给定一个目标词，预测它周围可能出现的上下文词。
+ **生活类比：** 给出一个词 `cat`，让你联想它周围经常出现什么词（比如 `The`, `sits`, `on`, `mat`）。
+ **工作机制：**
    1. 输入中心词的 One-hot 向量。
    2. 映射到隐藏层（提取该词的 Embedding）。
    3. 在输出层，模型需要同时预测窗口内多个位置的词。
+ **特点：** 训练速度相对较慢（因为一个词要预测多个词），但**对低频词（生僻词）的效果更好**。因为它在训练时没有做平均化处理，每一个词法搭配的细节都被保留了下来。在实际的自然语言处理任务中，Skip-gram 通常能学到更精细的语义。

CBOW 用上下文预测中心词，会把上下文词向量做平均，因此训练更快、更平滑，通常对高频词表现较好。Skip-gram 用中心词预测上下文词，会为每个上下文词单独建模，因此训练更慢，但通常对低频词和细粒度语义关系学习得更好。  



我们用 skip-gram + 负采样 讲解一下 Word2Vec 的整个流程：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random

# 1. 准备微型真实语料与词表 (仅作流程展示)
corpus = [
    "the cat sits on the mat",
    "the dog barks at the mailman",
    "the cat and the dog are pets"
]
words = " ".join(corpus).split()
vocab = list(set(words))
word2idx = {w: i for i, w in enumerate(vocab)}
idx2word = {i: w for i, w in enumerate(vocab)}
VOCAB_SIZE = len(vocab)
EMBED_DIM = 10 # 词向量维度

# 2. 构建真实模型的架构
class SkipGramNegativeSampling(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super(SkipGramNegativeSampling, self).__init__()
        # 核心：Word2Vec 其实包含两套权重矩阵
        # in_embed: 词作为“中心词”时的向量表示
        self.in_embed = nn.Embedding(vocab_size, embed_dim)
        # out_embed: 词作为“上下文词”或“负样本词”时的向量表示
        self.out_embed = nn.Embedding(vocab_size, embed_dim)
        
        # 初始化权重 (通常用均匀分布或正态分布)
        self.in_embed.weight.data.uniform_(-1, 1)
        self.out_embed.weight.data.uniform_(-1, 1)

    def forward(self, center_words, pos_words, neg_words):
        """
        center_words: 中心词的 ID, shape: [batch_size]
        pos_words: 真实的上下文词 ID (正样本), shape: [batch_size]
        neg_words: 随机采样的词 ID (负样本), shape: [batch_size, K]
        """
        # 提取相应的词向量
        v_center = self.in_embed(center_words) # [batch_size, embed_dim]
        u_pos = self.out_embed(pos_words)      # [batch_size, embed_dim]
        u_neg = self.out_embed(neg_words)      # [batch_size, K, embed_dim]

        # --- 第一部分：处理正样本 (拉近距离) ---
        # 计算中心词和正样本的内积: v_center^T * u_pos
        pos_dot = torch.sum(v_center * u_pos, dim=1) # [batch_size]
        # 目标是最大化内积，即最大化 log(sigmoid(pos_dot))
        # PyTorch 中通常最小化 Loss，所以加负号：-log(sigmoid(x))
        pos_loss = -F.logsigmoid(pos_dot) 

        # --- 第二部分：处理负样本 (推远距离) ---
        # 计算中心词和 K 个负样本的内积: v_center^T * u_neg
        # 使用 bmm (batch matrix multiplication) 或增加维度进行广播
        v_center_expanded = v_center.unsqueeze(2) # [batch_size, embed_dim, 1]
        neg_dot = torch.bmm(u_neg, v_center_expanded).squeeze(2) # [batch_size, K]
        
        # 目标是最小化负样本的内积，即最大化 log(sigmoid(-neg_dot))
        # 同样加负号转化为 Loss
        neg_loss = -F.logsigmoid(-neg_dot).sum(dim=1) # 对 K 个负样本的 loss 求和

        # 总损失
        total_loss = (pos_loss + neg_loss).mean()
        return total_loss

# 3. 构造训练数据 (中心词, 正样本, 负样本)
# 假设我们有一个 batch 的数据，K = 3 (每个正样本对应 3 个负样本)
batch_center = torch.tensor([word2idx["cat"], word2idx["dog"]])
batch_pos = torch.tensor([word2idx["sits"], word2idx["barks"]])

# 随机抽取负样本 (这里为了演示直接硬编码，实际中会根据词频分布抽样)
K = 3
batch_neg = torch.tensor([
    [word2idx["mat"], word2idx["mailman"], word2idx["are"]], # cat 对应的负样本
    [word2idx["cat"], word2idx["sits"], word2idx["pets"]]    # dog 对应的负样本
])

# 4. 实例化模型并进行一次前向传播与反向传播
model = SkipGramNegativeSampling(VOCAB_SIZE, EMBED_DIM)
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 训练一步
model.train()
optimizer.zero_grad()

# 将数据喂给模型
loss = model(batch_center, batch_pos, batch_neg)

# 反向传播，更新词向量权重！
loss.backward()
optimizer.step()

print(f"当前 Batch 的负采样 Loss: {loss.item():.4f}")
print(f"更新后 'cat' 的词向量 (前 5 维): {model.in_embed(torch.tensor(word2idx['cat']))[:5].detach().numpy()}")
```





#### FastText
FastText 是 Facebook AI Research (FAIR) 在 2016 年推出的一个开源库。  Word2Vec 的进化版

#####  一、 进化版词向量：引入“子词”（Subword）信息  
解决了Word2Vec 的两个问题：

+ **形态学信息丢失：** 英语（以及德语、俄语等）有丰富的前缀和后缀，Word2Vec 完全学不到 `"ing"` 或 `"tion"` 蕴含的语法规律。
+ **OOV 问题（Out-of-Vocabulary，未登录词）：** 如果测试集里出现了一个训练集里完全没有的生僻词，Word2Vec ，无法给它分配向量。

 FastText 是 Subword（子词）思想的先驱，而现代 Tokenizer 则是将这种思想系统化、算法化，并确立为大模型标准基建的最终形态。  

#####  二、 文本分类器：极致的快与准  
它的分类器架构极其简单，**几乎和 Word2Vec 的 CBOW 架构一模一样**：

1. 把一段文本中所有词的词向量提取出来。
2. 对这些词向量求平均（Average Pooling），得到代表整句话的句子向量。
3. 直接接一个线性分类器（Softmax）输出类别概率。

优化

+ **N-gram 特征（弥补词序丢失）：** 因为“求平均”会丢失词汇的先后顺序（“我不吃”和“吃不我”就没区别了）。FastText 把词级别的 N-gram（比如“我_不”、“不_吃”）也当作单独的特征加入进去，并通过**特征哈希（Feature Hashing）**技术，在极小的内存开销下，保留了局部的语序信息。
+ **层次 Softmax (Hierarchical Softmax)：** 如果你要做几十万个类别的分类（比如给百科词条分类），传统的 Softmax 会慢死。FastText 在输出层构建了一棵霍夫曼树（Huffman Tree），将寻找最大概率类别的复杂度从 $ O(N) $ 暴降到了 $ O(\log N) $。









## 理论成果
+  一份你自己整理的 Embedding 知识树 
+  每类模型的对比总结 
+  常见面试题答案 

## 代码成果
+  Word2Vec/FastText 实验 notebook 
+  Sentence embedding 相似度项目 
+  FAISS 检索项目 
+  RAG 问答项目 
+  一个 embedding 微调项目
