# Markdown Splitter

一个面向超长 Markdown 的本地章节切分工具，重点服务于 AI 对话导出、跑团记录、长篇叙事草稿等场景。

当前版本的核心目标很明确：

- 快速分章
- 保持原文保真
- 支持真实导出 Markdown 的不规则结构
- 让切分后的章节文件可以继续交给网页端大模型做后续打磨

## 当前功能

### 1. 自适应章节切分

- 识别 Markdown 标题、分隔线、空行密集区
- 识别时间跳转、地点变化、战斗/检定等文本信号
- 识别 AI 对话导出中的轮次边界，例如：
  - `**You:**`
  - `**Gemini:**`
  - `**Assistant:**`
- 章节正文始终来自原文精确子串，不改写、不重排

### 2. 三种模式

- `fast`
  - 纯规则切分
  - 默认推荐模式
  - 速度最快
  - 优先保证章节边界正确，不在对话中间硬切

- `balanced`
  - 轻量 LLM 辅助切点判断
  - 适合对边界质量要求更高时使用

- `deep`
  - 全局摘要 + 滑窗评分 + 章节摘要
  - 最慢，但分析最完整

## 安装

```powershell
python -m pip install -e .
```

如果要启用网页端：

```powershell
python -m pip install -e .[web]
```

如果要跑测试：

```powershell
python -m pip install -e .[dev]
```

## 命令行使用

### 1. 查看解析结果

```powershell
python -m md_splitter analyze your_file.md
```

### 2. 纯规则快速切分

```powershell
python -m md_splitter split your_file.md -o output --mode fast
```

### 3. 轻量 LLM 辅助切分

```powershell
python -m md_splitter split your_file.md -o output --mode balanced
```

### 4. 深度 LLM 分析切分

```powershell
python -m md_splitter split your_file.md -o output --mode deep
```

### 5. 常用参数

```powershell
python -m md_splitter split your_file.md -o output --mode fast --min-chars 6000 --ideal-chars 9000 --max-chars 15000
```

支持的重要参数包括：

- `--mode fast|balanced|deep`
- `--min-chars`
- `--ideal-chars`
- `--max-chars`
- `--encoding auto|utf-8|utf-8-sig|gbk`
- `--self-check / --no-self-check`
- `--auto-fix`
- `--verbose`
- `--debug`

## 本地网页端

启动本地网关：

```powershell
python -m md_splitter serve --port 8765
```

然后访问：

- [http://127.0.0.1:8765/](http://127.0.0.1:8765/)

网页端当前支持：

- 拖拽上传 `.md / .markdown / .txt`
- 浏览本机目录选择文件
- 选择模式：`fast / balanced / deep`
- 调整最小/理想/最大字数
- 输出章节文件到原文件旁边，或回退到 `user_documents/`

## LLM 配置

把真实值写进本地 `.env`，不要提交到仓库。

示例：

```env
MD_SPLITTER_API_BASE_URL=your_url
MD_SPLITTER_API_KEY=your_key
MD_SPLITTER_MODEL=your_model
```

例如你要用某个兼容 OpenAI 的网关模型，可以把 `your_model` 换成实际模型名，例如：

```env
MD_SPLITTER_MODEL=minimax-m2.5
```

README 里始终只保留占位符，不放真实密钥。

## splitter.toml

你也可以用 `splitter.toml` 设默认值：

```toml
mode = "fast"
min_chars = 6000
ideal_chars = 9000
max_chars = 15000
encoding = "auto"
cache_dir = ".md_splitter_cache"
llm_timeout = 60.0
```

优先级顺序：

`CLI 参数 > 环境变量 / .env > splitter.toml > 内置默认值`

## 输出结果

每次切分会生成：

- 多个章节 Markdown 文件
- `chapters_index.json`
- `split_report.md`

报告中会包含：

- 章节统计
- 切分理由
- 自检结果
- 运行元数据
- 原文保真说明

## 缓存与增量复用

当前版本支持两类缓存：

- LLM prompt 级缓存
- 文档前缀缓存

如果第二次导出的 Markdown 完整包含第一次导出的前缀内容，那么工具可以直接复用已有章节，只从新增尾部继续切分。

## 编码支持

支持：

- `utf-8`
- `utf-8-sig`
- `gbk`

默认是自动检测。

## 测试

```powershell
python -m pytest -q
```

## 项目定位

这个项目当前不把“本地成文润色”当作核心目标，而是专注于：

> 快速、稳定地把超长 Markdown 拆成结构合理的章节文件。

更适合作为上游预处理工具，把切分后的章节继续交给网页端主流大模型做后续整理、润色和重写。
