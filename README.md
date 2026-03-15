# 开放词汇目标挖掘

一个基于 Streamlit 的工具,使用 SigLIP 进行图像搜索,使用 Grounding DINO 进行目标定位。

## 功能

- **SigLIP 搜索**: 使用文本查询或上传查询图像搜索图像
- **多区域索引**: 使用全局、2x2 和 3x3 网格区域对图像进行索引
- **Grounding DINO**: 对检测到的目标进行定位并绘制边界框
- **FAISS 索引**: 使用 FAISS 进行快速相似性搜索

### 检索婴儿车
![alt text](./resources/test1.png)

### 检索红绿灯
![alt text](./resources/test2.png)

### 检索限速标志
![alt text](./resources/test3.png)

## 环境设置

### 使用 environment.yml

```bash
# 克隆仓库后,在项目根目录运行:
conda env create -f environment.yml
conda activate open-vocab-object-mining
```

### 手动安装(备选)

```bash
conda create -n open-vocab-object-mining python=3.11
conda activate open-vocab-object-mining

# 核心依赖
pip install torch torchvision
pip install transformers faiss-cpu numpy pillow pandas
pip install streamlit
```

## 图像索引

在使用搜索功能之前,需要使用 SigLIP 模型对图像进行索引。

### 基本用法

```bash
python index_images.py /path/to/your/images
```

### 选项

```bash
python index_images.py /path/to/your/images --output-dir ./index_data
```

- `image_folder`: 包含图像的文件夹路径(必填)
- `--output-dir`, `-o`: 索引输出目录(默认: `./index_data`)

### 索引结构

索引会在输出目录中创建以下文件:
- `index.faiss`: FAISS 索引文件
- `metadata.jsonl`: 带有区域信息的图像元数据

## 运行应用

```bash
streamlit run app.py
```

应用将在浏览器中打开,地址为 `http://localhost:8501`。

### 配置

在侧边栏中,可以调整:
- **配置**
  - 最大结果数
  - 相似度阈值

- **Grounding DINO 设置**
  - 边界框阈值
  - 文本阈值

### 使用方法

1. **文本搜索**: 输入文本查询(例如"一辆红色的车"),点击"运行文本搜索"
2. **图像搜索**: 上传图像,点击"运行图像搜索"

结果以网格形式显示。每个结果显示:
- Grounding DINO 标注的图像(如果检测到目标)
- 原始图像及 SigLIP 分数(备选方案)

## 项目结构

```
.
├── app.py              # Streamlit 网页应用
├── index_images.py     # 图像索引脚本
├── utils.py           # 共享工具函数
└── README.md         # 本文件
```

## 使用模型

- **SigLIP**: `google/siglip-so400m-patch14-384` - 用于图像和文本嵌入
- **Grounding DINO**: `IDEA-Research/grounding-dino-base` - 用于目标检测
