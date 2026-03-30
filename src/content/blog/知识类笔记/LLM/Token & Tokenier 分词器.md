---
title: "Token 与 Tokenizer 分词器"
description: "从 BPE、UTF-8 与 BBPE 出发，理解 Token 与 Tokenizer 在大模型中的作用和边界。"
date: 2026-03-30
tags: ["AI", "LLM", "Tokenizer"]
---

目前主流的并非基于语法的分词（像早期的结巴分词），而是基于统计学的数据压缩算法（如 **BPE** - Byte Pair Encoding）。它通过统计语料库中字符组合的出现频率，把常出现的组合合并成一个 Token。比如把 "unbelievable" 切成 "un", "believ", "able"。  

模型是个“数学大脑”，它根本不认识人类的字母或汉字，它只认识数字。这个其实不是针对大模型的，就是一种对于方便大模型理解自然语言的编码方式， Tokenizer 只是一个基于统计规则的“查字典机器”，将出现频率高的词，设置为一个Token，如“吉林大学”。，它切词时不考虑上下文语境。真正理解上下文、生成高维语义向量的是后面的 Encoder（或 Decoder）网络。 

+ 服务器会使用**分词器（Tokenizer）**把那串长长的字符串切碎。有时是一个词被切成一个 Token，有时是一个字，有时甚至是一个词根。
+ 切碎后，分词器会查一本“巨型字典”，把每一个切片转换成一个对应的整数 ID。
+ **变换：**`字符串`$ \rightarrow $`一维整数数组 (Token IDs)`（例如：`[151644, 872, 198, 104133...]`）



#### 问题1： Tokenier 和 UTF-8 这种编码规则有什么关系呢？
UTF-8 是给“传统计算机”看的，而 Tokenizer 是给“人工智能”看的。它们是上下游的关系。现在的先进模型（如 GPT-4、Qwen），其 Tokenizer 的底层基石就是 UTF-8 编码。  

大语言模型的神经网络也是不认识文字的，甚至它嫌逐个看“字节”太慢了。Tokenizer 就像是一个“打包员”，负责把 UTF-8 生成的这些散碎的字节，打包成更有意义的**词块（Tokens）**，然后再转成数字 ID 喂给神经网络。  

**关键桥梁：BBPE (基于字节的 BPE 算法)**

以前的老模型（比如早期的 Word2Vec 甚至部分 BERT）是基于**“字符”（Character）**来分词的。但这有个致命缺陷：人类的语言、生僻字、新造词和 Emoji 太多了，如果遇到词表里没有的字，模型就会把它变成 `[UNK]`（Unknown，未知字符），变成个文盲。

为了解决这个问题，OpenAI 在 GPT-2 时引入了一个革命性的技术，并在 GPT-4、LLaMA、Qwen 中发扬光大：**Byte-Level BPE (BBPE)**。

**BBPE 的核心思想是：我不再看“字”了，我直接去看底层那 256 个 UTF-8“字节”。** 因为无论什么奇怪的语言或符号，在 UTF-8 编码下，翻来覆去都跳不出 `0` 到 `255` 这 256 个基本字节。这意味着，**模型永远不会遇到 [UNK] 未知字符**。如果它不认识一个词，大不了就把它彻底打散，还原成最原始的 UTF-8 字节来处理。





#### 实际使用体验：
```python
import tiktoken
from transformers import AutoTokenizer

def demonstrate_tokenizer():
    # 获取 GPT-4 使用的 tokenizer 模型 (cl100k_base)
    tokenizer = tiktoken.get_encoding("cl100k_base")

    words_to_test = ["apple", "苹果"]

    print("=== Tokenizer 测试结果 ===\n")
    
    for word in words_to_test:
        # 将文本编码为 token 序列
        token_ids = tokenizer.encode(word)
        
        # 将 token IDs 解码回文本，以便我们看到它是如何被切分的
        token_strings = [tokenizer.decode([token_id]) for token_id in token_ids]
        
        print(f"原始文本: '{word}'")
        print(f"Token IDs (数字表示): {token_ids}")
        print(f"Token 切片 (文本表示): {token_strings}")
        print(f"Token 总数: {len(token_ids)}")
        print("-" * 30)




def demonstrate_hf_tokenizer():
    # 使用 Hugging Face 的 AutoTokenizer 加载多语言 BERT 的分词器
    # 第一次运行会自动下载分词器文件（很小，几兆左右）
    model_name = "bert-base-multilingual-cased"
    print(f"正在加载 {model_name} 的分词器...\n")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    words_to_test = ["apple", "苹果"]

    print("=== Transformers 分词测试结果 ===\n")
    
    for word in words_to_test:
        # 获取 token IDs
        # add_special_tokens=True 是默认的，BERT 会自动加上 [CLS] 和 [SEP] 标记
        token_ids = tokenizer.encode(word, add_special_tokens=True)
        
        # 将 token IDs 转回 token 字符串 (使用 convert_ids_to_tokens 可以看到原貌)
        tokens = tokenizer.convert_ids_to_tokens(token_ids)
        
        print(f"原始文本: '{word}'")
        print(f"Token IDs: {token_ids}")
        print(f"Token 序列: {tokens}")
        print(f"实际有意义的 Token 切片: {tokenizer.tokenize(word)}")
        print("-" * 40)


def demonstrate_qwen_tokenizer():
    # 我们以目前非常流行的 Qwen2.5 为例
    # 注意：第一次运行会从 Hugging Face 下载分词器文件
    model_name = "Qwen/Qwen2.5-7B-Instruct"
    print(f"正在加载 {model_name} 的分词器...\n")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    words_to_test = ["apple", "苹果"]

    print("=== Qwen 分词测试结果 ===\n")
    
    for word in words_to_test:
        # add_special_tokens=False 可以去掉句首/句尾的特殊控制符，只看词本身
        token_ids = tokenizer.encode(word, add_special_tokens=False)
        
        # 将每个 token ID 还原成文本
        token_strings = [tokenizer.decode([tid]) for tid in token_ids]
        
        print(f"原始文本: '{word}'")
        print(f"Token IDs: {token_ids}")
        print(f"Token 切片: {token_strings}")
        print(f"Token 总数: {len(token_ids)}")
        print("-" * 40)

    

if __name__ == "__main__":
    demonstrate_hf_tokenizer()
    demonstrate_tokenizer()
    demonstrate_qwen_tokenizer()
```

```python
正在加载 bert-base-multilingual-cased 的分词器...

=== Transformers 分词测试结果 ===

原始文本: 'apple'
Token IDs: [101, 72894, 10284, 102]
Token 序列: ['[CLS]', 'app', '##le', '[SEP]']
实际有意义的 Token 切片: ['app', '##le']
----------------------------------------
原始文本: '苹果'
Token IDs: [101, 6719, 4522, 102]
Token 序列: ['[CLS]', '苹', '果', '[SEP]']
实际有意义的 Token 切片: ['苹', '果']
----------------------------------------

=== Tokenizer 测试结果 ===

原始文本: 'apple'
Token IDs (数字表示): [23182]
Token 切片 (文本表示): ['apple']
Token 总数: 1
------------------------------
原始文本: '苹果'
Token IDs (数字表示): [51043, 117, 28873]
Token 切片 (文本表示): ['�', '�', '果']
Token 总数: 3
------------------------------
正在加载 Qwen/Qwen2.5-7B-Instruct 的分词器...

config.json: 100%|███████████████████████████████████████████████████████████████████| 663/663 [00:00<00:00, 2.79MB/s]
tokenizer_config.json: 7.30kB [00:00, 20.2MB/s]
vocab.json: 2.78MB [00:00, 5.33MB/s]
merges.txt: 1.67MB [00:00, 14.3MB/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
tokenizer.json: 7.03MB [00:00, 17.6MB/s]


=== Qwen 分词测试结果 ===

原始文本: 'apple'
Token IDs: [22377]
Token 切片: ['apple']
Token 总数: 1
----------------------------------------
原始文本: '苹果'
Token IDs: [104167]
Token 切片: ['苹果']
Token 总数: 1
----------------------------------------
```



#### 结果解析：


##### Transformers (多语言 BERT) 的结果
+ **对于 "apple" (**`**['app', '##le']**`**)：** 你可能会惊讶，为什么一个这么简单的英文单词被切成了两半？这是因为你使用的是 `multilingual`（多语言）版本的 BERT。为了在有限的词表大小（通常是几万）内容纳 100 多种语言，它不得不做出妥协。它并没有把 "apple" 当作一个完整的词收录，而是拆成了词根 "app" 和后缀 "##le"。`##` 的意思是“我是前面那个词的延续，拼接时不要加空格”。
+ **对于 "苹果" (**`**['苹', '果']**`**)：** 和我们之前预测的一样，BERT 对中文的默认处理方式非常简单粗暴——**逐字切分**。它直接把词语打散成了单字。此外，你还能看到它自动在句首和句尾加上了 `[CLS]` 和 `[SEP]`，这是 BERT 模型的“出厂设置”，用于告诉模型句子的边界。

1. `[CLS]`：句子的“课代表” (Classification)

+ **全称：** Classification（分类）
+ **位置：** 永远强行被放在输入文本的**最开头**。
+ **作用：** 它是整句话的“全局信息浓缩点”。在 BERT 模型内部经过一层层复杂的计算后，`[CLS]` 这个标记所对应的输出向量，会吸收整句话的上下文语义。
+ **应用场景：** 如果你要让模型做文本分类（比如判断一句话是积极还是消极、是不是垃圾邮件），你通常不需要看句子中每个词的输出，只需要把 `[CLS]` 这个“课代表”的最终状态提取出来，直接交给下游的分类器就可以了。

2. `[SEP]`：句子的“边界线” (Separator)

+ **全称：** Separator（分隔符）
+ **位置：** 通常放在一句话的末尾，或者两句话的中间。
+ **作用：** 告诉模型“这句话到此结束了”。
+ **应用场景：** BERT 在预训练时有一个非常核心的任务叫做“下一句预测（Next Sentence Prediction）”——给模型两句话，让它猜这两句话是不是紧挨着的。这时候 `[SEP]` 就成了至关重要的桥梁。
    - _例如，输入两句话给模型，它的结构会是这样：_`[CLS] 今天天气真好 [SEP] 我们去郊游吧 [SEP]` 模型通过寻找 `[SEP]`，就能清晰地知道上下文的边界在哪里。

##### Tokenizer (GPT-4 的 tiktoken) 的结果
+ **对于 "apple" (**`**['apple']**`**)：** 作为以英文为主导的 GPT 模型，"apple" 这个词在其训练语料中出现的频率极高，因此它在词表中拥有专属的 VIP 席位（Token ID: 23182），被完美地识别为 **1 个 Token**。
+ **对于 "苹果" (**`**['', '', '果']**`**)：** 这是最有趣的部分！为什么出现了乱码 `？ 在 UTF-8 编码中，一个汉字（比如“苹”）通常由 3 个字节组成。GPT-4 的 BPE 分词器如果在词表中找不到完整的“苹”字，它就会**退化到按字节（Byte）进行切分**。 在这里，它把“苹”字切成了两半（比如前两个字节合并为一个 Token 51043，最后一个字节是一个 Token 117）。当你在代码中尝试把这单个残缺的 Token 强行转换回文本时，因为字节不完整，Python 无法识别，就显示成了代表未知字符的 `。只有把这两个 Token 拼在一起喂给模型，模型才能还原出“苹”字。这不仅降低了效率（一个词占了 3 个 Token），还增加了模型的计算成本。

##### Qwen 分词器：
针对中文和 apple 都是使用了一个token。 效果最好。

+ **超高压缩率（效率革命）**：在 GPT-4 里处理“苹果”需要计算 3 个 Token 的注意力机制，在 Qwen 里只需要计算 1 个。这意味着，同样的中文文章喂给 Qwen，消耗的 Token 数量远少于外文模型。
+ **附带的好处**：更少的 Token 意味着**生成速度更快**（模型吐字如飞）、**API 成本更低**（按 Token 计费时更省钱），以及**上下文窗口能塞进更多的中文内容**。





#### 配置文件
Hugging face Transformers 库 使用分词器时下载的

+ `**tokenizer_config.json**`** (分词器总管)** 这是分词器的**宏观配置文件**。里面记录了比如：它使用的是什么类（如 `GPT2Tokenizer`），特殊的控制字符是什么（比如 `[UNK]` 代表未知词，`[BOS]` 代表句子开头），以及在分词前是否需要把所有字母变成小写等宏观规则。
+ `**vocab.json**`** (词表 / 字典)** 这是分词器的**核心字典**。它就是一个巨大的键值对列表，记录了所有的 Token 以及它们对应的数字 ID。 _例如里面会写着：_`_{"apple": 20968, "##le": 345, "苹": 567}_`
+ `**merges.txt**`** (合并规则 / 拼图说明书)** 这是 **BPE (Byte-Pair Encoding)** 算法特有的文件，可以说是**词根拼图的说明书**。在处理生僻词时，模型会根据这个文件，把单独的字母或字节一步步合并成更大的子词。 _例如里面会写着：第一步先合并 _`_a_`_ 和 _`_p_`_ 变成 _`_ap_`_，第二步把 _`_ap_`_ 和 _`_p_`_ 合并成 _`_app_`_。_
+ `**tokenizer.json**`** (终极加速版整合包)** 你会发现这个文件最大（7.03MB）。其实，Hugging Face 为了让分词速度极速提升，用 Rust 语言重写了一套底层引擎（叫做 Fast Tokenizer）。**这个 **`**.json**`** 文件把前面的字典 (**`**vocab.json**`**)、合并规则 (**`**merges.txt**`**) 和配置全部打包在了一起，并转换成了 Rust 引擎能看懂的格式。** 只要有这个文件，现代的分词器主要就是靠它在高速运转，前面的单独文件更多是为了向后兼容老版本代码。
+ `**config.json**`** (模型配置)** 这个其实是**大语言模型本身**的配置文件（比如模型有多少层、注意力头有多少个），分词器有时候会附带下载它，以便确认自己服务的是哪个版本的模型。
