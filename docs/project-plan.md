# 个人主页项目方案（审核版）

> 版本：v1.1  
> 更新时间：2026-03-30  
> 状态：待审核确认后开始编码

---

## 一、技术选型

| 技术 | 选择 | 说明 |
|------|------|------|
| 框架 | **Astro v6.x**（最新版） | 静态优先，内容型网站最佳选择 |
| 样式 | **Tailwind CSS v3** | 工具类 CSS，便于精细控制留白与排版 |
| 内容管理 | **Astro Content Collections** | 内置类型安全、schema 校验 |
| 文章格式 | **Markdown + MDX** | Markdown 写普通文章，MDX 可嵌入组件 |
| 代码高亮 | **Shiki**（Astro 内置） | 支持主题定制，输出 SSG 友好的静态 HTML |
| 部署 | **Vercel 静态部署** | 纯静态站，无需 `@astrojs/vercel` adapter |
| TypeScript | 是 | 用于 `buildFileTree.ts` 工具函数和类型定义 |

### 关于 Vercel 部署方式的说明

本项目为纯静态站（`output: 'static'`），不使用服务端渲染或 Edge Functions。  
Vercel 对 Astro 静态站有原生支持，**无需安装 `@astrojs/vercel`**，只需：

1. 将代码 push 到 GitHub
2. 在 Vercel 导入该 repo
3. Vercel 自动识别 Astro，零配置构建

---

## 二、项目目录结构

```
my-page/
├── public/
│   ├── favicon.svg
│   └── fonts/                        # 可选：自托管字体
├── src/
│   ├── content/
│   │   ├── config.ts                 # Content Collections schema 定义
│   │   └── blog/                     # 所有博客文章（文件夹即分类）
│   │       ├── AI/
│   │       │   ├── LLM/
│   │       │   │   ├── Prompt Engineering/
│   │       │   │   │   ├── prompt-basics.md
│   │       │   │   │   └── prompt-patterns.md
│   │       │   │   └── RAG/
│   │       │   │       └── rag-intro.md
│   │       │   └── CV/
│   │       │       └── image-segmentation.md
│   │       ├── Life/
│   │       │   └── work-notes.md
│   │       └── Projects/
│   │           └── ai-shopping-guide.md
│   ├── components/
│   │   ├── Nav.astro                 # 顶部导航栏
│   │   ├── Footer.astro              # 页脚
│   │   ├── FileTree.astro            # 文件树入口组件（接收树数据 + 当前路径）
│   │   ├── FileTreeNode.astro        # 递归节点组件（文件夹 / 文章）
│   │   └── TOC.astro                 # 文章目录（Table of Contents）
│   ├── layouts/
│   │   ├── BaseLayout.astro          # 基础布局（Nav + Footer + meta）
│   │   └── PostLayout.astro          # 文章详情布局（TOC + 面包屑 + 正文）
│   ├── pages/
│   │   ├── index.astro               # 首页
│   │   ├── about.astro               # About 页
│   │   └── blog/
│   │       ├── index.astro           # Blog 主页（文件树）
│   │       └── [...slug].astro       # 文章详情页（动态路由）
│   └── utils/
│       └── buildFileTree.ts          # 将 slug 路径解析为嵌套树结构
├── astro.config.mjs
├── tailwind.config.mjs
├── tsconfig.json
└── package.json
```

---

## 三、内容组织方案

### 选择：文件系统目录结构（方案一）

**理由：**
- 新增文章只需在 `src/content/blog/` 下创建对应路径的 `.md` 文件
- 目录层级天然即为分类层级，无需额外配置
- Astro Content Collections 的 `id` 字段即为完整相对路径（如 `AI/LLM/RAG/rag-intro.md`），可直接解析
- 无需维护任何 JSON/YAML 配置文件来管理分类

### Frontmatter 规范

每篇文章只需填写以下字段：

```yaml
---
title: "文章标题"
date: 2024-01-15
tags: ["AI", "LLM", "Prompt"]
description: "一句话简介，用于列表预览和 SEO meta"
---
```

`date` 用 `YYYY-MM-DD` 格式，`tags` 为字符串数组，其余字段 Content Collections schema 会做类型校验。

### 新增文章流程（上线后日常操作）

```
# 示例：在 AI/LLM/Prompt Engineering/ 下新增一篇文章
1. 在 src/content/blog/AI/LLM/Prompt Engineering/ 目录下
   新建文件 advanced-prompting.md
2. 填写 frontmatter（title, date, tags, description）
3. 写正文（标准 Markdown）
4. 保存 → 文件树自动更新，无需其他配置
```

---

## 四、文件树实现方案

### 数据流

```
Content Collections
  所有文章 .id 字段（如 "AI/LLM/RAG/rag-intro.md"）
        ↓
buildFileTree.ts
  解析路径，构建嵌套 TreeNode 对象
        ↓
FileTree.astro
  接收 treeData + currentSlug 两个 props
        ↓
FileTreeNode.astro（递归）
  渲染每个节点（文件夹 / 文章）
```

### TreeNode 数据结构

```typescript
type TreeNode = {
  name: string;           // 显示名称（最后一段路径）
  type: 'folder' | 'file';
  path: string;           // 完整路径（用于链接和高亮匹配）
  children?: TreeNode[];  // 仅 folder 有
  slug?: string;          // 仅 file 有（用于生成文章链接）
};
```

### 文件夹展开/折叠方案

使用 HTML 原生 `<details>` / `<summary>` 元素：

- **SSR 友好**：无需 JS 即可运行，完全静态
- **当前路径自动展开**：在 Astro 服务端渲染时，判断当前 `currentSlug` 是否包含该文件夹路径，若包含则为 `<details>` 添加 `open` 属性
- **当前文章高亮**：对比 `currentSlug` 与节点 `slug`，匹配则添加高亮 class
- **Blog 首页 + 文章页共用同一套 `FileTree` 组件**：Blog 首页传入空 `currentSlug`，文章页传入当前文章 slug

---

## 五、页面设计方案

### 1. 首页 `/`

**布局：** 单列居中，最大宽度 `max-w-2xl`，充分留白

**内容区块（从上到下）：**
1. **Nav**（极简，仅导航链接，无背景色块）
2. **Hero 区**：名字（大号）+ 一句话介绍（中等灰色）+ 社交链接图标
3. **最近文章**：标题"Recent Writing"+ 最新 5 篇文章列表（日期 + 标题，无卡片）
4. **Footer**：极简，版权 + 少量链接

**设计要点：** 不做 Hero Banner，不用大幅插图，像一张干净的名片。

---

### 2. About 页 `/about`

**布局：** 单列居中，`max-w-2xl`，Markdown prose 排版

**内容：**
- 个人照片（可选，圆形小头像）
- 正文：自我介绍、技能清单、经历时间线
- 内容直接写在 `.astro` 文件中（无需 MD 文件，方便直接编辑）

---

### 3. Blog 页 `/blog`

**布局：** 居中，`max-w-3xl`，主区域为文件树

**内容：**
- 页面标题"Notes"或"Writing"（克制，不要大 Banner）
- 文件树主体：树状目录，全部文章按目录嵌套展示
- 文件夹可展开/折叠，初始状态全部展开（Blog 首页无当前文章，无需自动定位）
- 点击文章进入详情页

---

### 4. 文章详情页 `/blog/[...slug]`

**布局：** 居中，正文 `max-w-2xl`，可选右侧 TOC（宽屏时显示，窄屏隐藏）

**内容区块：**
1. **面包屑导航**：`Home / Blog / AI / LLM / Prompt Engineering / Prompt Basics`（可点击返回各层）
2. **文章标题**（`h1`，大而清晰）
3. **元信息行**：日期 + 标签（小字，灰色）
4. **正文**（Tailwind `prose` 排版，代码块 Shiki 高亮）
5. **右侧/顶部 TOC**（锚点目录，当前位置高亮，宽屏 sticky）

**面包屑生成逻辑：** 从 slug（如 `AI/LLM/Prompt Engineering/prompt-basics`）按 `/` 分割，逐级拼接路径，生成可点击链接。

---

## 六、视觉设计规范

### 配色

| 用途 | 颜色值 |
|------|--------|
| 页面背景 | `#ffffff` / `#fafafa` |
| 正文文字 | `#111827`（gray-900） |
| 次要文字 | `#6b7280`（gray-500） |
| 极次要文字 | `#9ca3af`（gray-400） |
| 边框 / 分隔线 | `#e5e7eb`（gray-200） |
| 链接 / 强调色 | `#2563eb`（blue-600） |
| 链接 hover | `#1d4ed8`（blue-700） |
| 文件树当前项背景 | `#eff6ff`（blue-50） |
| 文件树当前项文字 | `#1d4ed8`（blue-700） |
| 代码块背景 | `#f8fafc`（slate-50） |

### 字体栈

```css
/* 正文 */
font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans SC',
             'PingFang SC', sans-serif;

/* 代码 */
font-family: 'JetBrains Mono', 'Fira Code', 'Cascadia Code',
             'Menlo', 'Monaco', monospace;
```

### 关键尺寸

| 项目 | 值 |
|------|-----|
| 正文阅读宽度 | `max-w-2xl`（672px） |
| Blog 页宽度 | `max-w-3xl`（768px） |
| 页面水平 padding | `px-6`（手机）/ `px-8`（桌面） |
| Nav 高度 | `h-14` |
| 文件树缩进 | 每层 `pl-4`（16px） |
| 正文行高 | `leading-7`（1.75） |
| 代码块圆角 | `rounded-md` |
| 组件最大圆角 | `rounded-lg` |

### 文件树节点样式

```
文件夹节点：
  [▶/▼ 折叠图标] [📁 轻量图标] 文件夹名
  hover: 背景 gray-50，text 略深

文章节点：
  [     缩进     ] [📄 轻量图标] 文章标题
  hover: 背景 gray-50
  当前文章: 背景 blue-50，文字 blue-700，左侧 2px blue 竖线
```

### 禁用风格清单

- ❌ 大幅渐变背景
- ❌ 发光/霓虹效果
- ❌ 玻璃拟态（`backdrop-blur` 大量使用）
- ❌ 弹跳/缩放动画
- ❌ 高饱和大色块
- ❌ 卡片瀑布流
- ❌ 营销式大按钮 CTA
- ❌ VS Code 工业风文件树

---

## 七、组件清单与职责

| 组件 | 职责 |
|------|------|
| `Nav.astro` | 顶部导航：Logo/名字 + 页面链接，无背景，细底边框 |
| `Footer.astro` | 页脚：版权 + 少量链接，极简 |
| `BaseLayout.astro` | 包裹 Nav + slot + Footer，注入 meta/head |
| `PostLayout.astro` | 继承 BaseLayout，增加面包屑 + TOC 布局 |
| `FileTree.astro` | 接收 `treeData` + `currentSlug`，渲染根节点列表 |
| `FileTreeNode.astro` | 递归节点：文件夹用 `<details>`，文章用 `<a>` |
| `TOC.astro` | 从文章 headings 生成锚点目录，当前标题高亮 |

---

## 八、示例文章列表（初始内容）

| 文件路径 | 标题 |
|----------|------|
| `blog/AI/LLM/Prompt Engineering/prompt-basics.md` | Prompt Engineering 基础 |
| `blog/AI/LLM/Prompt Engineering/prompt-patterns.md` | 常用 Prompt 模式 |
| `blog/AI/LLM/RAG/rag-intro.md` | RAG 入门：检索增强生成 |
| `blog/AI/CV/image-segmentation.md` | 图像分割简介 |
| `blog/Life/work-notes.md` | 工作随记 |
| `blog/Projects/ai-shopping-guide.md` | AI 购物助手项目复盘 |

---

## 九、依赖清单（预期 package.json）

```json
{
  "dependencies": {
    "astro": "^6.1.1",
    "@astrojs/mdx": "latest",
    "@astrojs/tailwind": "latest",
    "@astrojs/sitemap": "latest",
    "tailwindcss": "^3.x",
    "@tailwindcss/typography": "latest"
  }
}
```

**无需：**
- `@astrojs/vercel`（纯静态部署不需要）
- 任何客户端状态管理库（React/Vue/Svelte）
- 任何 CMS SDK

---

## 十、本地启动方式

```bash
# 1. 进入项目目录
cd my-page

# 2. 安装依赖
npm install

# 3. 启动开发服务器
npm run dev

# 4. 访问
open http://localhost:4321
```

---

## 十一、部署到 Vercel

```bash
# 方式一：通过 GitHub（推荐）
1. 将项目 push 到 GitHub repo
2. 登录 vercel.com → Import Project → 选择该 repo
3. Framework 选 Astro（Vercel 自动识别）
4. 点击 Deploy，完成

# 方式二：通过 Vercel CLI
npm i -g vercel
vercel --prod
```

`astro.config.mjs` 配置：

```js
import { defineConfig } from 'astro/config';
import tailwind from '@astrojs/tailwind';
import mdx from '@astrojs/mdx';

export default defineConfig({
  output: 'static',       // 纯静态，无需 adapter
  integrations: [
    tailwind(),
    mdx(),
  ],
  markdown: {
    shikiConfig: {
      theme: 'github-light',  // 简洁亮色代码主题
      wrap: false,
    },
  },
});
```

---

## 十二、后续维护指南

### 新增一篇文章

```
src/content/blog/[分类路径]/[文件名].md
```

文件名用小写英文 + 连字符（kebab-case），如 `my-new-article.md`。

### 新增一个分类目录

直接在 `src/content/blog/` 下新建文件夹，放入文章即可。文件树自动更新。

### 修改个人信息

- 首页个人信息：编辑 `src/pages/index.astro`
- About 详细介绍：编辑 `src/pages/about.astro`
- 导航链接：编辑 `src/components/Nav.astro`
- 社交链接：编辑 `src/components/Footer.astro`

### 修改代码高亮主题

在 `astro.config.mjs` 的 `shikiConfig.theme` 修改，可选主题见 [Shiki Themes](https://shiki.style/themes)。

---

## 十三、已确认事项

| 事项 | 决定 |
|------|------|
| 个人信息 | 先用占位符，后续自行替换 |
| 示例文章语言 | 中文 |
| 暗色模式 | 第一版不需要，后续可添加 |
| TOC 位置 | 宽屏放右侧固定栏；窄屏放文章顶部折叠区（`<details>`） |
| Blog 文件树初始状态 | 只展开第一层，子层默认收起 |

---

*方案已确认，开始编码。*
