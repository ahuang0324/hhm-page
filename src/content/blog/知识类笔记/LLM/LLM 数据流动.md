---
title: "LLM 数据流动"
description: "从客户端请求、分词、向量化到 Transformer 推理与流式返回，梳理一次完整的大模型调用链。"
date: 2026-03-30
tags: ["AI", "LLM", "系统"]
cover: "/blog-images/llm/llm-data-flow/01.png"
---

<!-- 这是一张图片，ocr 内容为： -->
![](/blog-images/llm/llm-data-flow/01.png)



当我们在使用如chatgpt，gemini等大模型的时候，我们看到的是每一个“聊天”，而系统内部其实是一条很完整的调用链。 实际上，在你按下回车的这几百毫秒里，你的这句“你好”正在经历一场横跨网络协议、文本解析、高维空间映射和海量矩阵运算的“奇幻漂流”。  

如果用一句话概括，大致可以分成这几步：

**客户端请求封装（json） → 服务端上下文拼接（转换成特定的格式） → 分词 → 向量化（Embedding） → 模型推理（Transformer） → 采样解码 → 流式返回（SSE）**

### 1. 客户端封装 (Client-Side Encapsulation)
当你在网页（如我的界面）或终端输入文本并点击发送时，你的“纯文本”首先会被打包成一个结构化的数据包（通常是 JSON 格式）。

+ **变换：**`纯文本`$ \rightarrow $`JSON 载荷`
+ **内容：** 这个数据包里不仅有你当前说的话，还会附带一些元数据，比如当前对话的 ID、你选择的模型版本，以及一些是否有工具调用等参数。

而且封装成 JSON，既是为了方便网络传输，也是为了方便系统之间约定统一的数据结构。  

```json
{
  "model": "qwen2.5-math-1.5b",  // 指定使用哪个模型
  "messages": [
    {"role": "user", "content": "你好"} // 你的真实输入
  ],
  "temperature": 0.7,            // 决定 AI 的创造力/随机性
  "max_tokens": 1024,            // 限制 AI 最多回答多少字
  "stream": true                 // 告诉服务器：请像打字机一样一段段把字推给我
}
```

### 2. 服务端预处理与模板化 (Context Assembly & Templating)
数据包通过网络到达 AI 的服务器后，后端系统开始为你“铺垫”上下文。

+ **追加历史：** 数据库会提取我们之前的聊天记录，并把你刚刚说的话接在最后。
+ **注入人设：** 系统会悄悄在最前面插入一段“系统提示词”（System Prompt），比如“你是一个有用的助手，请用中文回答”。
+ **套用模板：** 这就是我们上一轮聊到的内容！后端会使用 Jinja2 等模板引擎（Chat Template），把所有这些信息拼接成一长串带有特定标记（如 `<|im_start|>`）的巨型字符串。
+ **变换：**`JSON 数据`$ \rightarrow $`格式化后的长字符串`

为什么要用模板化？

每个大模型都有各自的模板，方便让大模型知道不同信息之间的边界。而且模型训练时一般采用的是相同类型的模板。

```python
# 实际的 qwen模型的模板
qwen_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Math-1.5B")
print(qwen_tokenizer.chat_template)


{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0]['role'] == 'system' %}
        {{- messages[0]['content'] }}
    {%- else %}
        {{- 'Please reason step by step, and put your final answer within \\boxed{}.' }}
    {%- endif %}
    {{- "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
{%- else %}
    {%- if messages[0]['role'] == 'system' %}
        {{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}
    {%- else %}
        {{- '<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) or (message.role == "assistant" and not message.tool_calls) %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {{- '<|im_start|>' + message.role }}
...
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}

Output is truncated. View as a scrollable element or open in a text editor. Adjust cell output settings...

```

```python
# 通过apply_chat_template方法可以把一个对话历史转变成带有特殊token的输入格式
# 这里的tokenize=False表示不进行分词，add_generation_prompt=False表示不添加生成提示
# 可以从生成示例中观察到实际用户的输入内容是如何组织的
text = "hello world"
print(qwen_tokenizer.apply_chat_template([{"role": "user", "content": text}, {"role": "assistant", "content": "hi!"}], tokenize=False, add_generation_prompt=False))


<|im_start|>system
Please reason step by step, and put your final answer within \boxed{}.<|im_end|>
<|im_start|>user
hello world<|im_end|>
<|im_start|>assistant
hi!<|im_end|>
```

### 3. 分词器切割 (Tokenization)
这是极其关键的一步。大模型是个“数学大脑”，它根本不认识人类的字母或汉字，它只认识数字。这个其实不是针对大模型的，就是一种对于方便大模型理解自然语言的编码方式， Tokenizer 只是一个基于统计规则的“查字典机器”，将出现频率高的词，设置为一个Token，如“吉林大学”。，它切词时不考虑上下文语境。真正理解上下文、生成高维语义向量的是后面的 Encoder（或 Decoder）网络。 

+ 服务器会使用**分词器（Tokenizer）**把那串长长的字符串切碎。有时是一个词被切成一个 Token，有时是一个字，有时甚至是一个词根。
+ 切碎后，分词器会查一本“巨型字典”，把每一个切片转换成一个对应的整数 ID。
+ **变换：**`字符串`$ \rightarrow $`一维整数数组 (Token IDs)`（例如：`[151644, 872, 198, 104133...]`）

**代表算法：** BPE (如 GPT 使用)、WordPiece (如 BERT 使用)。  

在NLP 领域也有一个类似的概念或者工具：jieba

+ `**jieba**`** (传统 NLP 时代)：追求“人类语义边界”。** 它依赖人工词典和语法规则，力求切分出符合人类阅读习惯的词组（如 `["清华大学"]`）。适合用于关键词提取、TF-IDF 等传统任务。
+ **Tokenizer (大模型时代)：追求“机器计算效率与信息压缩”。** 它完全没有语法概念，纯靠海量数据中的“高频字符共现”概率来切分。为了控制词表大小，它随时可能切出毫无人类逻辑的碎片（如把 `jumping` 切成 `["jump", "##ing"]`），但这是喂给大语言模型最高效的方式。



不理解语义信息： “apple” 和“苹果”经过分词后，就会映射成两个完全不同的数。

 靠它后面的 Encoder（编码器）和 Embedding（词向量层）   经过成百上千亿次的调整（梯度下降），模型内部的神经网络会强行把 `apple` 的向量和 `苹果` 的向量，在它的高维数学空间里**拉得非常近**。  

### 4. 向量化映射 (Embedding)
进入模型的最底层后，这些离散的整数 ID 会被映射到连续向量空间。 这样模型后面的线性代数运算才能进行。  同时呢

+ 每一个 Token ID 都会变成一个包含几千个浮点数的**向量（Vector）**。在这个高维空间里，含义相近的词（比如“苹果”和“橘子”）它们对应的向量距离会靠得很近。
+ **变换：**`一维整数数组`$ \rightarrow $`高维浮点数矩阵`



Embedding一个经典的例子就是** Word2Vec **（Word to Vector，顾名思义就是“把词变成向量”）是 Google 在 2013 年提出的一种极其巧妙的浅层神经网络算法。 它的唯一目的，就是为词表里的每一个词，计算出一个**固定长度的浮点数稠密向量**（Word Embedding，词嵌入）。  

Word2Vec 的核心思想基于语言学中一个非常著名的假设：**“一个词的含义由它的上下文决定”**（Distributional Hypothesis）。

为了让机器学到这一点，研究人员设计了两种“猜词游戏”让极其简单的神经网络去玩：

+ **CBOW (Continuous Bag-of-Words) 模型：** 给你周围的词，让你猜中间的词。比如给出“我”、“今天”、“吃”、“一个”、“___”，让模型猜出中间是“苹果”。
+ **Skip-gram 模型：** 给你中间的词，让你猜周围的词。比如给出“苹果”，让模型猜出它周围大概率会出现“吃”、“红”、“甜”等词。

在海量文本上玩了几十亿次这个游戏后，模型内部用来“猜词”的那些权重参数，就被固化成了每个词的专属向量（GPS 坐标）。因为“苹果”和“香蕉”周围经常出现的词差不多（比如“吃”、“买”、“水果”），所以在那个 300 维的空间里，代表“苹果”的向量和代表“香蕉”的向量距离就会非常非常近。



当 Google 把训练好的 Word2Vec 向量发布后，人们发现它竟然能在数学上做**加减法来推导语义关系**！

最经典的例子就是：

$ \vec{King} - \vec{Man} + \vec{Woman} \approx \vec{Queen} $（国王 - 男人 + 女人 = 女王）

$ \vec{Paris} - \vec{France} + \vec{Italy} \approx \vec{Rome} $（巴黎 - 法国 + 意大利 = 罗马）

这证明了它不仅学到了词的意思，还学到了词与词之间的性别、首都等极其复杂的逻辑映射关系。



虽然 Word2Vec 是革命性的，但它有一个致命的缺点：**它是静态的（Static）**。

+ **Word2Vec 时代：** 无论“苹果”是出现在“我吃了一个苹果”中，还是出现在“我买了一部苹果手机”中，Word2Vec 给出的向量**永远是同一个**。它无法解决一词多义的问题。
+ **BERT/GPT 时代：** 就是为了解决这个问题而诞生的。它们生成的向量是**动态的（Contextual）**。在 Transformer 的自注意力机制加持下，模型会先看一眼整个句子，然后再决定当前语境下的“苹果”该输出什么向量。这也是为什么现在的模型比 Word2Vec 聪明得多。

```python
# ==========================================
# 2. 真实语义向量化与聚类 (Embedding & Clustering)
# ==========================================
print("正在加载 Embedding 模型并进行向量化...")
# 使用轻量且多语言支持较好的预训练模型
embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
# 将文本转化为稠密向量 (Dense Vectors)
corpus_embeddings = embedder.encode(user_requests)

```

### 5. 模型推理 (Transformer Forward Pass)
此时，数据正式进入了模型的“神经网络（Transformer 架构）”。这是计算量最大、最消耗算力的一步。

+ **注意力机制（Attention）：** 矩阵在一层层神经网络中穿梭，模型会计算词与词之间的关联度。比如在“苹果公司发布了新手机”中，模型会知道“苹果”在这里关联的是“公司”和“手机”，而不是“水果”。
+ 经过几十上百层的复杂矩阵乘法，模型最终会在最后一层输出一个巨大的概率分布表。
+ **变换：**`输入矩阵`$ \rightarrow $`词表中每个词作为下一个词的概率分布`（Logits）



### 6. 采样与解码 (Sampling & Decoding)
现在，模型预测出了词表中几万个词接在后面的概率（比如：接“是”的概率 80%，接“好”的概率 10%...）。系统需要决定到底挑哪一个。

+ 根据预设的参数（如 Temperature 决定创造性，Top-P 决定词汇范围），系统会通过算法从高概率的候选词中“抽取”出一个最终的 Token ID。
+ **变换：**`概率分布`$ \rightarrow $`单个预测出的 Token ID`

### 7. 逆分词与流式返回 (De-tokenization & Streaming)
这只是生成了**一个**词！

+ 系统会立刻把这个预测出的 Token ID 丢回给分词器，翻译成人类能看懂的汉字或字母。
+ **流式输出：** 服务器不会等整段话说完才发给你，而是预测出一个字，就顺着网线推送到你的屏幕上，这就是为什么你看到 AI 打字是一蹦一蹦的（打字机效果）。
+ **循环往复：** 刚预测出的这个词，会被加入到第 2 步的历史记录中，然后**重新走一遍步骤 2 到步骤 7**，去预测下一个词，直到模型预测出一个特殊的 `<|im_end|>`（结束标记）为止。

但真实的使用场景中，不一定会再回到第二步进行循环。而是可以用KV缓存进行优化。



<details class="lake-collapse"><summary id="u3b44286d"><span class="ne-text">KV缓存</span></summary><p id="ue961c1e4" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">如果你在跑大模型时遇到过 </span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">CUDA Out of Memory</span></code><span class="ne-text" style="color: rgb(31, 31, 31)">（显存溢出），有一半的概率不是因为模型本身的参数太大了，而是因为 </span><strong><span class="ne-text" style="color: rgb(31, 31, 31)">KV Cache</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 把显存给彻底撑爆了。</span></p><p id="u7c1a9060" class="ne-p"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">KV Cache（键值缓存）</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 是大语言模型在</span><strong><span class="ne-text" style="color: rgb(31, 31, 31)">推理生成（Inference）</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)">阶段，为了“用空间换时间”，而引入的一项极其关键的加速技术。</span></p><p id="ubf3d4625" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">为了让你从底层逻辑上彻底弄懂它，我们得先复习一下大模型是怎么“说话”的，以及 Transformer 最核心的自注意力机制（Self-Attention）。</span></p><h3 id="eec11d74"><span class="ne-text" style="color: rgb(31, 31, 31)">1. 痛点：“像金鱼一样”的自回归生成</span></h3><p id="u2433ec8d" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">大语言模型（如 GPT、LLaMA）都是</span><strong><span class="ne-text" style="color: rgb(31, 31, 31)">自回归（Auto-regressive）</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)">模型。意思是，它们只能一个词一个词地往外蹦。每次预测下一个词时，都必须把之前所有的词重新看一遍。</span></p><p id="u1aecf2b2" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">假设你想让模型续写：“我 爱 吃 __”</span></p><ul class="ne-ul"><li id="u040d67dc" data-lake-index-type="0"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">没有 KV Cache 的“笨办法”：</span></strong></li></ul><ul class="ne-list-wrap"><ul ne-level="1" class="ne-ul"><li id="u25274ac8" data-lake-index-type="0"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">第 1 步：</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 输入 </span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[我]</span></code><span id="uf4fo" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/33b44e34aa35b8c4ecd0606453ee68e9.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)"> 经过几百个矩阵乘法 </span><span id="lSSNV" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/33b44e34aa35b8c4ecd0606453ee68e9.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)"> 输出 </span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[爱]</span></code><span class="ne-text" style="color: rgb(31, 31, 31)">。</span></li><li id="uc68a5cce" data-lake-index-type="0"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">第 2 步：</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 输入 </span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[我, 爱]</span></code><span id="UOZkE" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/33b44e34aa35b8c4ecd0606453ee68e9.svg"></span><strong><span class="ne-text" style="color: rgb(31, 31, 31)">重新计算</span></strong><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[我]</span></code><span class="ne-text" style="color: rgb(31, 31, 31)"> 的特征，计算 </span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[爱]</span></code><span class="ne-text" style="color: rgb(31, 31, 31)"> 的特征 </span><span id="ucIdv" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/33b44e34aa35b8c4ecd0606453ee68e9.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)"> 输出 </span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[吃]</span></code><span class="ne-text" style="color: rgb(31, 31, 31)">。</span></li><li id="uce2d5662" data-lake-index-type="0"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">第 3 步：</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 输入 </span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[我, 爱, 吃]</span></code><span id="utRSo" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/33b44e34aa35b8c4ecd0606453ee68e9.svg"></span><strong><span class="ne-text" style="color: rgb(31, 31, 31)">重新计算</span></strong><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[我]</span></code><span class="ne-text" style="color: rgb(31, 31, 31)">、</span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[爱]</span></code><span class="ne-text" style="color: rgb(31, 31, 31)"> 的特征，计算 </span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[吃]</span></code><span class="ne-text" style="color: rgb(31, 31, 31)"> 的特征 </span><span id="zzAJD" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/33b44e34aa35b8c4ecd0606453ee68e9.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)"> 输出 </span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[苹]</span></code><span class="ne-text" style="color: rgb(31, 31, 31)">。</span></li></ul></ul><p id="u7f7eade2" class="ne-p"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">你发现问题了吗？</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 当文本很长（比如几万字的论文）时，为了生成下一个字，模型竟然要把前面几万个字的特征</span><strong><span class="ne-text" style="color: rgb(31, 31, 31)">全部重新算一遍</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)">！这会浪费海量的算力（FLOPS），导致生成速度慢如蜗牛。</span></p><h3 id="96248734"><span class="ne-text" style="color: rgb(31, 31, 31)">2. 解法：KV Cache 的空间换时间魔法</span></h3><p id="u7969b750" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">这时候，聪明的工程师回头看了一眼 Transformer 的核心数学公式——自注意力机制（Self-Attention）：</span></p><p id="u3957c711" class="ne-p" style="text-indent: 2em; margin-left: 10em"><span id="sf2gC" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/1b0eb84a50ccbea0e4a34e49e118e026.svg"></span></p><p id="u91475508" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">在这里，每个输入的 Token 都会被投影成三个向量：</span></p><ul class="ne-ul"><li id="u1c03df20" data-lake-index-type="0"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">Q (Query / 查询)：</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 我现在在找什么信息？</span></li><li id="ua1a47e61" data-lake-index-type="0"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">K (Key / 键)：</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 我包含了什么信息？（像图书馆的书签）</span></li><li id="u48d8261a" data-lake-index-type="0"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">V (Value / 值)：</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 我的具体内容是什么？（像图书馆里的书）</span></li></ul><p id="u4a656c9f" class="ne-p"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">核心洞察来了：</span></strong></p><p id="u61f6b37e" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">在自回归生成中，历史 Token 的 </span><span id="TvyOk" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/38a3f4d664b7a723d138f9d57be0c783.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)"> 和 </span><span id="bnMFf" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/9f493997c33913987175caf4a4849955.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)"> 是</span><strong><span class="ne-text" style="color: rgb(31, 31, 31)">绝对不会改变的</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)">！</span></p><p id="ub03a27e0" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">在刚才的例子里，无论后面生成了什么词，前面那个 </span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[我]</span></code><span class="ne-text" style="color: rgb(31, 31, 31)"> 字的 </span><span id="gyi7m" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/38a3f4d664b7a723d138f9d57be0c783.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)"> 和 </span><span id="rYcH9" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/9f493997c33913987175caf4a4849955.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)"> 向量永远是固定的。</span></p><p id="u28d00565" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">所以，KV Cache 的做法是：</span></p><p id="u0af5a7a9" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">每次算完一个新词的 </span><span class="ne-text" style="color: rgb(31, 31, 31)">$K$</span><span class="ne-text" style="color: rgb(31, 31, 31)"> 和 </span><span class="ne-text" style="color: rgb(31, 31, 31)">$V$</span><span class="ne-text" style="color: rgb(31, 31, 31)"> 后，</span><strong><span class="ne-text" style="color: rgb(31, 31, 31)">不要丢掉，直接把它们缓存在 GPU 的显存里！</span></strong></p><ul class="ne-ul"><li id="u51291515" data-lake-index-type="0"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">有 KV Cache 的“聪明办法”：</span></strong></li></ul><ul class="ne-list-wrap"><ul ne-level="1" class="ne-ul"><li id="u0224b9e3" data-lake-index-type="0"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">第 3 步（生成“苹”）：</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 输入其实只有最新的那个词 </span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[吃]</span></code><span class="ne-text" style="color: rgb(31, 31, 31)">。模型只计算 </span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[吃]</span></code><span class="ne-text" style="color: rgb(31, 31, 31)"> 的 </span><span id="KriIe" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/48613cc0ea765864baba0334c07dc45f.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)">。</span></li><li id="u3c210d8d" data-lake-index-type="0"><span class="ne-text" style="color: rgb(31, 31, 31)">然后，拿着 </span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[吃]</span></code><span class="ne-text" style="color: rgb(31, 31, 31)"> 的 </span><span id="AxcX7" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/4ef7132d0df72d9e3db76f6391960a3d.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)">，去和</span><strong><span class="ne-text" style="color: rgb(31, 31, 31)">显存里缓存好的</span></strong><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">[我, 爱]</span></code><span class="ne-text" style="color: rgb(31, 31, 31)"> 的 </span><span id="Jt7n3" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/38a3f4d664b7a723d138f9d57be0c783.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)"> 进行点积匹配，再乘以缓存好的 </span><span id="i7DuD" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/9f493997c33913987175caf4a4849955.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)">。</span></li><li id="u5e018b52" data-lake-index-type="0"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">结果：</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 计算量瞬间从 </span><span id="GJw40" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/44987cdf24dd308d34c4c7af30ad5b0b.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)"> 骤降到了 </span><span id="Nfzbe" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/8c51f5913186f8ac629f1d5838940f33.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)">。不需要重新计算历史特征，只做一次简单的矩阵向量乘法，出词速度飙升！</span></li></ul></ul><h3 id="6a9fa57d"><span class="ne-text" style="color: rgb(31, 31, 31)">3. 代价：吞噬显存的“隐形怪兽”</span></h3><p id="ud15fe5f1" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">天下没有免费的午餐。省下了算力，代价就是极度消耗显存容量和显存带宽。</span></p><p id="ub85f06d5" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">模型在硬盘上的 Checkpoint 大小是固定的（静态权重），但 </span><strong><span class="ne-text" style="color: rgb(31, 31, 31)">KV Cache 是动态生长的</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)">。你输入的上下文（Context Length）越长，生成的回复越长，GPU 里堆积的 </span><span id="jJuJk" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/38a3f4d664b7a723d138f9d57be0c783.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)"> 和 </span><span id="TgNdg" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/9f493997c33913987175caf4a4849955.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)"> 矩阵就越多。</span></p><p id="uf719fd1f" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">我们可以简单算一笔账。对于一个标准的 7B 大模型，以 </span><code class="ne-code"><span class="ne-text" style="color: rgb(68, 71, 70)">fp16</span></code><span class="ne-text" style="color: rgb(31, 31, 31)">（半精度）运行：</span></p><p id="u791f3963" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">每生成/输入一个 Token，它在所有层中产生的 KV Cache 大约需要占用 </span><strong><span class="ne-text" style="color: rgb(31, 31, 31)">几百 KB 到 1 MB</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 的显存。</span></p><ul class="ne-ul"><li id="u7ac96642" data-lake-index-type="0"><span class="ne-text" style="color: rgb(31, 31, 31)">如果你给模型塞入了一篇 10 万字（100k Tokens）的长文本。</span></li><li id="uf1147012" data-lake-index-type="0"><span class="ne-text" style="color: rgb(31, 31, 31)">即使模型本身的权重只占 14 GB 显存，但为了装下这 10 万个词的 KV Cache，可能需要额外吃掉 </span><strong><span class="ne-text" style="color: rgb(31, 31, 31)">几十 GB 甚至上百 GB 的显存</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)">！</span></li><li id="ua7e500f7" data-lake-index-type="0"><span class="ne-text" style="color: rgb(31, 31, 31)">这就是为什么跑长文本模型时，普通的家用显卡（如 RTX 4090 的 24G 显存）哪怕装得下模型权重，也会瞬间被 KV Cache 撑爆，直接报 OOM 错误。</span></li></ul><h3 id="4f28ad90"><span class="ne-text" style="color: rgb(31, 31, 31)">4. 工业界的极限拉扯：如何拯救 KV Cache？</span></h3><p id="u364110ab" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">因为 KV Cache 成了大模型落地的最大瓶颈，目前 AI 架构师们（尤其是做推理优化的工程师）发明了许多黑科技来对付它：</span></p><ol class="ne-ol"><li id="u866c0164" data-lake-index-type="0"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">GQA (Grouped-Query Attention) / MQA (Multi-Query Attention)：</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 从模型架构底层开刀。比如 LLaMA-3 和 ChatGLM 就使用了这种技术，让多个 </span><span id="Yl9O5" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/4ef7132d0df72d9e3db76f6391960a3d.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)"> 共享同一组 </span><span id="qDlMB" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/38a3f4d664b7a723d138f9d57be0c783.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)"> 和 </span><span id="Awz6x" class="ne-math" style="color: rgb(31, 31, 31)"><img src="https://cdn.nlark.com/yuque/__latex/9f493997c33913987175caf4a4849955.svg"></span><span class="ne-text" style="color: rgb(31, 31, 31)">。这能在几乎不掉逻辑能力的前提下，直接把 KV Cache 的显存占用</span><strong><span class="ne-text" style="color: rgb(31, 31, 31)">砍掉 80%</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 以上。</span></li><li id="u0056d672" data-lake-index-type="0"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">PagedAttention (vLLM 框架的核心)：</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 借用了操作系统的“虚拟内存分页”思想。以前 KV Cache 必须在显存里找一块连续的空间，导致严重的内存碎片。PagedAttention 将显存切分成一个个小区块（Pages），动态按需分配，极大地提升了并发吞吐量。</span></li><li id="u0a1b276b" data-lake-index-type="0"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">KV Cache 压缩与量化：</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)"> 把原本占 16 bits 的浮点数缓存，强行压缩成 8 bits 甚至 4 bits（比如 KV Cache INT8 量化），精度稍有下降，但容量翻倍。</span></li></ol><p id="u7ef1e801" class="ne-p"><strong><span class="ne-text" style="color: rgb(31, 31, 31)">总结一下：</span></strong></p><p id="u8821bd9d" class="ne-p"><span class="ne-text" style="color: rgb(31, 31, 31)">KV Cache 就像是大模型在做阅读理解时，旁边放的一本</span><strong><span class="ne-text" style="color: rgb(31, 31, 31)">“草稿本”</span></strong><span class="ne-text" style="color: rgb(31, 31, 31)">。不记草稿（无 Cache），每次都要从头默读一遍全文，脑子会烧掉（算力过载）；记草稿（有 Cache），阅读速度极快，但如果文章太长，你的桌子（显存）就堆不下这些草稿纸了。</span></p></details>
