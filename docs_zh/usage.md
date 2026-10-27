## 1. 添加你的 AI 模型

![resources tab](https://raw.githubusercontent.com/Cinnamon/kotaemon/main/docs/images/resources-tab.png)

- 本工具依赖大语言模型（LLM）来完成问答流程中的各项任务，
  所以你需要先让应用能够访问你想用的那些 LLM。
- 至少配一个就能跑起来。但建议把手头能用的 LLM 全部加进来，
  这样在用的过程中可以随时切换。

添加模型的步骤：

1. 打开「模型与资源」页签。
2. 切到「大语言模型」子页签。
3. 切到「添加」子页签。
4. 填写要添加的模型：
   - 起一个名称。
   - 选择供应商（例如 `ChatOpenAI`）。
   - 填写配置参数。
   - （可选）把它设为默认。
5. 点击「添加」按钮完成添加。
6. 再切到「向量化模型」子页签，重复第 3 到 5 步，添加一个向量化模型。

<details markdown>

<summary>（可选）通过 .env 文件配置模型</summary>

你也可以直接在应用目录下的 `.env` 文件里写明连接 LLM 所需的信息。
如果看不到这个文件，自己新建一个即可。

目前支持以下供应商：

### OpenAI

在 `.env` 文件里把 `OPENAI_API_KEY` 设成你的 OpenAI API Key，
就能使用 OpenAI 的模型。还有其他变量可以调整，
按自己的情况改就行；不改的话，默认值对大多数人够用。

```shell
OPENAI_API_BASE=https://api.openai.com/v1
OPENAI_API_KEY=<your OpenAI API key here>
OPENAI_CHAT_MODEL=gpt-3.5-turbo
OPENAI_EMBEDDINGS_MODEL=text-embedding-ada-002
```

> 顺带一提：这套接口是通用的。国内厂商（例如智谱 BigModel、月之暗面等）
> 只要提供 OpenAI 兼容地址，把 `OPENAI_API_BASE` 换成它们的地址、
> `OPENAI_CHAT_MODEL` 换成它们的模型名就能直接用，不需要改代码。

### Azure OpenAI

如果要通过 Azure 平台调用 OpenAI 模型，需要提供 Azure 的访问端点和 API Key。
根据你在 Azure 上的部署方式，可能还要分别填写对话模型和向量化模型的部署名。

```shell
AZURE_OPENAI_ENDPOINT=
AZURE_OPENAI_API_KEY=
OPENAI_API_VERSION=2024-02-15-preview # 你的版本可能不同
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-35-turbo # 改成你的部署名
AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT=text-embedding-ada-002 # 改成你的部署名
```

### 本地模型

优点：

- 隐私。文档在本地存储、本地处理，不出机器。
- 选择多。各种尺寸、各种领域、各种语言的 LLM 任挑。
- 免费。不产生调用费用。

缺点：

- 质量。本地模型参数规模小得多，生成质量不如付费 API。
- 速度。跑在你自己的机器上，处理速度受硬件限制。

#### 查找并下载一个 LLM

可以在 [Hugging Face Hub](https://huggingface.co/models) 上搜索并下载
能在本地运行的 LLM。目前支持的模型格式：

- GGUF

选模型时要挑体积小于设备可用内存的，并且留出大约 2 GB 余量。
举例：机器总共 16 GB 内存、实际可用 12 GB，那就该选最多占用 10 GB 的模型。
模型越大生成质量越好，但耗时也更长。

以下是一些推荐及其显存/内存占用：

- [Qwen1.5-1.8B-Chat-GGUF](https://huggingface.co/Qwen/Qwen1.5-1.8B-Chat-GGUF/resolve/main/qwen1_5-1_8b-chat-q8_0.gguf?download=true)：
  约 2 GB

#### 启用本地模型

要把本地模型加进模型池，只需把 `.env` 文件里的 `LOCAL_MODEL` 变量设成模型文件的路径。

```shell
LOCAL_MODEL=<full path to your model file>
```

模型文件完整路径的获取方式：

- Windows 11：右键点击文件，选择「复制为路径」。
</details>

## 2. 上传你的文档

![file index tab](https://raw.githubusercontent.com/Cinnamon/kotaemon/main/docs/images/file-index-tab.png)

想对自己的文档做问答，得先把文档传进应用。打开「文件集合」页签，
里面有两个区域：

1. 文件上传：
   - 把文件拖到页面上，或从本地磁盘选择，然后点击「上传并索引」。
   - 应用需要一些时间处理文件，处理完成后会给出提示。
2. 文件列表：
   - 这里列出已经上传到应用的所有文件，可以从中删除。

## 3. 与文档对话

![chat tab](https://raw.githubusercontent.com/Cinnamon/kotaemon/main/docs/images/chat-tab.png)

现在回到「对话」页签。对话页分成三个区域：

1. 会话设置面板
   - 在这里可以选择、新建、重命名、删除会话。
     - 没有选中任何会话时，系统会默认自动新建一个。
   - 下方是文件索引，可以选择不予检索、检索全部文件，或者指定检索哪些文件。
     - 选「禁用」：对话时不把任何文件当作上下文。
     - 选「检索全部文件」：对话时所有文件都参与检索。
     - 选「只在指定文件中检索」：会弹出一个下拉框让你挑选参与对话的文件，
       一个都不选的话，等同于不检索任何文件。
2. 对话面板
   - 在这里和机器人聊天。
3. 信息面板

![information panel](https://raw.githubusercontent.com/Cinnamon/kotaemon/develop/docs/images/info-panel-scores.png)

- 检索到的证据和引用等辅助信息显示在这里。
- LLM 回答中直接引用的部分会被高亮标出。
- 回答的可信度分数、各条证据的相关度分数也会展示出来，
  方便快速判断回答质量和检索到的内容好不好。

- 各个分数的含义：
  - **回答可信度**：LLM 给出的对自身回答的置信程度。
  - **相关度分数**：证据与用户问题之间的整体相关度。
  - **向量库分数**：由向量相似度计算得出的相关度
    （若走的是全文检索，则显示 `full-text search`）。
  - **LLM 相关性分数**：由 LLM 判断的相关度
    （它会用专门的提示词来评估问题与证据的匹配程度）。
  - **重排序分数**：来自 Cohere [重排序模型](https://cohere.com/rerank) 的相关度。

一般来说，分数质量是 `LLM 相关性分数` > `重排序分数` > `向量库分数`。
默认情况下，整体相关度分数直接取自 LLM 相关性分数；
证据会先按整体相关度分数排序，再结合是否被引用来决定展示顺序。
