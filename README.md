# VLibrary 智能图书馆推理服务

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.5-green.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-支持-blue.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

VLibrary推理服务是一个基于FastAPI的智能图书馆微服务系统，专门用于处理图书馆相关的计算机视觉和文本处理任务。该服务集成了多种深度学习模型，提供书脊检测、索书号识别、书架定位、文本相似度匹配等核心功能，支持分布式部署和高并发处理。

## 🚀 核心功能

### 📚 图书识别系统
- **书脊检测**：基于YOLO的高精度书脊位置检测，支持多角度和复杂背景
- **索书号识别**：多行索书号OCR识别，支持中英文混合文本
- **书架定位**：智能识别书架在图像中的位置，支持多区域检测
- **重叠区域处理**：基于XFeat特征匹配的图像重叠区域智能处理

### 🔍 文本处理系统
- **文本相似度计算**：基于Faiss向量数据库的高效文本相似度匹配
- **索书号标准化**：智能处理各种格式的索书号，提高匹配准确率
- **书名匹配**：支持模糊匹配和精确匹配的书名识别

### ⚡ 分布式处理
- **异步任务队列**：基于Celery的分布式任务处理
- **并发处理**：支持多图片并行处理，提高处理效率
- **任务监控**：完整的任务状态跟踪和错误处理机制

### 🔧 系统集成
- **RESTful API**：标准化的API接口，易于集成
- **对象存储**：支持MinIO对象存储，处理大规模图像数据
- **缓存系统**：Redis缓存提高响应速度
- **容器化部署**：完整的Docker部署方案

## 🏗️ 技术架构

### 核心技术栈
```
Web框架：FastAPI 0.115.5
图像处理：OpenCV 4.11.0, Pillow 11.0.0
机器学习：YOLO, XFeat, ONNX Runtime
向量检索：Faiss
文本处理：scikit-learn, Levenshtein
任务队列：Celery 5.4.0
数据存储：Redis 5.2.0, MinIO 7.2.12
依赖管理：uv (Python 3.11+)
容器化：Docker, Harbor
```

### 系统架构图
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Web Client    │    │   Robot Client  │    │  Mobile Client  │
└─────────┬───────┘    └─────────┬───────┘    └─────────┬───────┘
          │                      │                      │
          └──────────────────────┼──────────────────────┘
                                 │
                    ┌─────────────▼─────────────┐
                    │      FastAPI Server      │
                    │    (vlibrary_inference)   │
                    └─────────────┬─────────────┘
                                 │
          ┌──────────────────────┼──────────────────────┐
          │                      │                      │
    ┌─────▼─────┐        ┌──────▼──────┐        ┌─────▼─────┐
    │   Redis   │        │   Celery    │        │   MinIO   │
    │  (Cache)  │        │  (Tasks)    │        │ (Storage) │
    └───────────┘        └─────────────┘        └───────────┘
                                 │
                    ┌─────────────▼─────────────┐
                    │      Model Services      │
                    │  ┌─────┐ ┌─────┐ ┌─────┐ │
                    │  │YOLO │ │ OCR │ │Faiss│ │
                    │  └─────┘ └─────┘ └─────┘ │
                    └─────────────────────────────┘
```

## 📁 项目结构

```
vlibrary_inference/
├── app/                          # 应用主目录
│   ├── models/                   # 模型适配器
│   │   ├── BaseModel.py         # 模型基类
│   │   ├── BookSpineModel.py    # 书脊检测模型
│   │   ├── OCRModel.py          # OCR识别模型
│   │   ├── FaissModel.py        # 向量检索模型
│   │   ├── XfeatModel.py        # 特征匹配模型
│   │   ├── ShelfLocYoloModel.py # 书架定位模型
│   │   ├── CallnodetModel.py    # 索书号检测模型
│   │   ├── CallNoLocModel.py    # 索书号定位模型
│   │   ├── TextsimiModel.py     # 文本相似度模型
│   │   └── model_factory.py     # 模型工厂
│   ├── routers/                  # API路由
│   │   ├── inference.py         # 推理接口
│   │   ├── algorithm.py         # 算法接口
│   │   └── algorithm_ocr.py     # OCR算法接口
│   ├── worker/                   # 工作进程
│   │   ├── step_processor.py    # 图像处理步骤
│   │   ├── algorithm_ocr.py     # OCR算法实现
│   │   ├── celery_app.py        # Celery应用配置
│   │   ├── celery_worker.py     # Celery工作进程
│   │   └── test.py              # 测试脚本
│   ├── pojo/                     # 数据对象
│   │   ├── DataPackPO.py        # 数据包对象
│   │   ├── PictureVO.py         # 图片视图对象
│   │   ├── params_from_robot.py # 机器人参数
│   │   └── params_from_baseline.py # 基线参数
│   ├── main.py                   # 应用入口
│   ├── global_var.py            # 全局变量管理
│   ├── server_utils.py          # 服务工具函数
│   ├── model_init.py            # 模型初始化
│   ├── oss_init.py              # 对象存储初始化
│   ├── redis_init.py            # Redis初始化
│   ├── config.yaml              # 生产环境配置
│   └── config-dev.yaml          # 开发环境配置
├── test/                         # 测试目录
│   ├── test_pic/                # 测试图片
│   └── test_pic_res/            # 测试结果
├── build.sh                     # 构建脚本
├── build.info                   # 构建信息
├── Dockerfile                   # Docker构建文件
├── pyproject.toml               # 项目依赖配置
├── requirements.txt             # 依赖列表
├── uv.lock                      # 依赖锁定文件
└── README.md                    # 项目文档
```

## 🛠️ 安装部署

### 系统要求
- **Python**: 3.11+
- **内存**: 建议8GB+
- **存储**: 建议50GB+可用空间
- **GPU**: 可选，支持CUDA加速
- **Docker**: 20.10+（容器化部署）

### 本地开发环境

#### 1. 克隆仓库
```bash
git clone <repository_url>
cd vlibrary_inference
```

#### 2. 安装依赖
使用uv（推荐）：
```bash
# 安装uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 安装项目依赖
uv pip install .
```

或使用pip：
```bash
pip install -r requirements.txt
```

#### 3. 配置环境
```bash
# 复制开发配置文件
cp app/config-dev.yaml app/config.yaml

# 根据实际环境修改配置
vim app/config.yaml
```

#### 4. 启动服务
```bash
# 启动主服务
python -m uvicorn app.main:app --host 0.0.0.0 --port 8083 --reload

# 启动Celery工作进程（另开终端）
celery -A app.worker.celery_app worker --loglevel=info
```

### Docker部署

#### 1. 构建镜像
```bash
# 使用构建脚本（推荐）
./build.sh

# 或手动构建
docker build -t vlibrary-inference:latest .
```

#### 2. 运行容器
```bash
# 单容器运行
docker run -d \
  --name vlibrary-inference \
  -p 8083:8083 \
  -v $(pwd)/app/config.yaml:/vlibrary_inference/app/config.yaml \
  vlibrary-inference:latest

# 使用docker-compose（推荐）
docker-compose up -d
```

#### 3. 验证部署
```bash
# 检查服务状态
curl http://localhost:8083/

# 查看模型列表
curl http://localhost:8083/get_model_list
```

## 🔧 配置说明

### 主配置文件 (config.yaml)

```yaml
# 服务器配置
server:
  port: 8083

# 模型配置
model:
  base_config:
    base_address: "http://model-server:8123/api/v1/models"
    suffix: "/predict"
    timeout: 60
  model_list:
    - OCR              # OCR识别模型
    - BookSpine        # 书脊检测模型
    - Faiss           # 向量检索模型
    - Textsimi        # 文本相似度模型
    - ShelfLocYolo    # 书架定位模型
    - CallNoLoc       # 索书号定位模型
    - Xfeat           # 特征匹配模型
    - Callnodet       # 索书号检测模型

# 对象存储配置
oss:
  name: minio
  accessKey: your_access_key
  secretKey: your_secret_key
  bucketName: vlibrary
  endpoint: minio-server:9000
  fileExt: png,jpg,jpeg,pdf

# Redis配置
redis:
  host: redis-server
  port: 6379
  database: 0

# 全局变量配置
global_var:
  robot_pic:
    width: 3840
    height: 2160
    rotationAngleRange: 30
    level_1_cut: 2160
    level_2_cut: 2160
    level_3_cut: 2160
    level_4_cut: 2160
    level_5_cut: 2160
    level_6_cut: 2160
  baseline:
    address: 'http://baseline-server:8080'
    feature_url: '/feature/get'
    upload_result_url: '/robot/upload_robot_decode_result'
    select_uid_url: '/feature/getByCallno?callno='
```

## 📖 API文档

### 核心接口

#### 1. 健康检查
```http
GET /
```
**响应示例：**
```json
{
  "Hello": "World"
}
```

#### 2. 获取模型列表
```http
GET /get_model_list
```
**响应示例：**
```json
[
  "OCR",
  "BookSpine", 
  "Faiss",
  "Textsimi",
  "ShelfLocYolo",
  "CallNoLoc",
  "Xfeat",
  "Callnodet"
]
```

#### 3. 图书识别推理
```http
POST /inference/infer_from_file_ocr
```
**请求体：**
```json
{
  "uniqueId": "task-12345",
  "shelfCode": "A001",
  "layer": 1,
  "pictureVOs": [
    {
      "url": "path/to/image1.jpg",
      "layerorder": 1
    },
    {
      "url": "path/to/image2.jpg", 
      "layerorder": 2
    }
  ]
}
```

**响应示例：**
```json
{
  "code": 200,
  "message": "success",
  "params": {...},
  "result": [
    "book_uid_1",
    "book_uid_2",
    "book_uid_3"
  ]
}
```

#### 4. 文本相似度测试
```http
POST /test_faiss
```
**请求体：**
```json
{
  "text": "计算机科学导论",
  "type": "callno"
}
```

### 模型测试接口

系统提供了丰富的模型测试接口，方便开发和调试：

- `GET /test_ocr` - OCR模型测试
- `GET /test_shelf_loc` - 书架定位测试
- `GET /test_book_spine` - 书脊检测测试
- `GET /test_xfeat` - 特征匹配测试
- `GET /test_callnodet` - 索书号检测测试

## 🧪 测试指南

### 单元测试

项目提供了完整的测试套件，位于 `app/worker/test.py`：

```bash
# 运行所有测试
python -m app.worker.test

# 运行特定测试
python -c "from app.worker.test import test_shelf_loc_infer; test_shelf_loc_infer()"
```

### 测试功能说明

1. **书架位置推理测试** (`test_shelf_loc_infer`)
   - 测试书架在图像中的位置检测
   - 支持多区域识别验证
   - 生成可视化结果

2. **重叠区域推理测试** (`test_overlap_area_infer`)
   - 测试相邻图片的重叠区域计算
   - 验证特征匹配准确性
   - 角度检测验证

3. **书脊检测测试** (`test_book_spine_infer`)
   - 测试书脊位置检测精度
   - 多角度检测验证
   - 重叠区域处理测试

4. **OCR识别测试** (`test_ocr_spine_infer`)
   - 测试文字识别准确率
   - 多行文本处理验证
   - 中英文混合识别测试

### 测试数据

测试图片存放在 `test/test_pic/` 目录下，按以下结构组织：
```
test/test_pic/
├── shelf_pic/           # 书架图片
│   ├── A001/           # 书架编号
│   │   ├── 1/          # 层数
│   │   │   ├── image1.jpg
│   │   │   └── image2.jpg
│   │   └── 2/
│   └── A002/
└── single_books/        # 单本书测试图片
```

## 🔍 核心算法详解

### 1. 书架位置推理算法

**算法流程：**
```python
def shelf_loc_infer(cv_image_list, shelfCode, layer, isShow=False, taskid="test"):
    """
    图书所在区域推理
    
    Args:
        cv_image_list: 图片列表
        shelfCode: 书架编码  
        layer: 层数
        isShow: 是否保存可视化结果
        taskid: 任务ID
        
    Returns:
        shelfLocInfer_area_dict: 图书所在区域字典
    """
```

**特殊处理逻辑：**
- 多个检测结果时的智能选择策略
- 首张图片选择最后一个结果（避免边缘效应）
- 末张图片选择第一个结果
- 中间图片合并首尾结果

### 2. 重叠区域处理算法

**基于XFeat特征匹配：**
```python
def overlap_area_infer(cv_image_list, shelfCode, layer, isShow=False, taskid="test"):
    """
    重叠区域推理
    
    核心技术：
    - XFeat深度特征提取
    - RANSAC几何验证
    - 角度约束（75°-105°）
    - 变换矩阵计算
    """
```

**角度验证机制：**
- 有效角度范围：75° - 105°
- 确保重叠区域的几何一致性
- 过滤无效匹配结果

### 3. 书脊检测与OCR流程

**多步骤处理流程：**
```
图像输入 → 书架定位 → 重叠区域计算 → 唯一区域提取 → 
书脊检测 → 书脊裁剪 → OCR识别 → 文本匹配 → 结果输出
```

**OCR优化策略：**
- 智能图像旋转（逆时针90°）
- 自适应尺寸调整
- 多行文本聚类分析
- 左右区域智能选择

### 4. 文本相似度匹配

**基于Faiss的向量检索：**
```python
# 支持两种匹配类型
{
    "text": "目标文本",
    "type": "callno"    # 索书号匹配
    # 或
    "type": "bookname"  # 书名匹配
}
```

**匹配策略：**
- 向量化文本表示
- 余弦相似度计算
- 多候选结果排序
- 阈值过滤机制

## 🚀 性能优化

### 1. 并发处理优化

**异步任务处理：**
```python
# 支持多图片并行处理
taskList = []
for pictureVO in paramsFromRobot.pictureVOs:
    cv_image = oss_init.oss.get_picture_from_oss(pictureVO.url)
    taskList.append(asyncio.create_task(parallel_decode(cv_image)))

done, pending = await asyncio.wait(taskList, timeout=None)
```

**Celery分布式任务：**
- 支持多worker并行处理
- 任务状态实时跟踪
- 失败重试机制
- 结果缓存优化

### 2. 内存优化策略

**图像处理优化：**
- 智能图像尺寸调整
- 及时释放中间结果
- 批量处理减少内存碎片
- 大图像分块处理

**模型加载优化：**
- 延迟加载机制
- 模型实例复用
- 内存池管理
- GPU内存优化

### 3. 缓存策略

**Redis缓存应用：**
- 模型推理结果缓存
- 图像特征缓存
- 文本相似度缓存
- 配置信息缓存

## 🔒 安全与监控

### 1. 安全措施

**输入验证：**
- 图像格式验证
- 文件大小限制
- 路径遍历防护
- SQL注入防护

**访问控制：**
- API密钥认证
- IP白名单机制
- 请求频率限制
- 敏感信息脱敏

### 2. 日志系统

**多级别日志：**
```python
import logging

logger = logging.getLogger("uvicorn")
logger.debug("调试信息")
logger.info("处理信息") 
logger.warning("警告信息")
logger.error("错误信息")
```

**日志内容：**
- 请求响应日志
- 模型推理日志
- 错误异常日志
- 性能监控日志

### 3. 监控指标

**系统监控：**
- CPU/内存使用率
- 磁盘I/O性能
- 网络带宽使用
- 容器资源监控

**业务监控：**
- API响应时间
- 模型推理耗时
- 任务成功率
- 错误率统计

## 🔧 故障排除

### 常见问题及解决方案

#### 1. 模型加载失败
```bash
# 检查模型服务状态
curl http://model-server:8123/health

# 检查网络连接
ping model-server

# 查看详细错误日志
docker logs vlibrary-inference
```

#### 2. Redis连接失败
```bash
# 检查Redis服务
redis-cli -h redis-server -p 6379 ping

# 检查配置文件
cat app/config.yaml | grep redis
```

#### 3. MinIO存储问题
```bash
# 检查MinIO服务
curl http://minio-server:9000/minio/health/live

# 验证访问密钥
mc config host add myminio http://minio-server:9000 ACCESS_KEY SECRET_KEY
```

#### 4. Celery任务异常
```bash
# 查看Celery工作进程状态
celery -A app.worker.celery_app inspect active

# 清理失败任务
celery -A app.worker.celery_app purge
```

### 性能调优建议

#### 1. 硬件优化
- **CPU**: 推荐8核心以上，支持AVX指令集
- **内存**: 建议16GB+，用于图像缓存
- **存储**: SSD存储，提高I/O性能
- **GPU**: 可选NVIDIA GPU，支持CUDA加速

#### 2. 软件优化
- **Python**: 使用Python 3.11+，性能提升显著
- **OpenCV**: 编译时启用优化选项
- **NumPy**: 使用Intel MKL优化版本
- **Docker**: 调整容器资源限制

#### 3. 网络优化
- **负载均衡**: 使用Nginx进行负载均衡
- **CDN**: 静态资源使用CDN加速
- **压缩**: 启用gzip压缩减少传输
- **连接池**: 配置数据库连接池

## 🤝 开发指南

### 添加新模型

#### 1. 创建模型类
```python
# app/models/NewModel.py
from app.models.BaseModel import BaseModel

class NewModel(BaseModel):
    def init(self):
        """初始化模型"""
        pass
    
    def preprocess(self, raw_data):
        """数据预处理"""
        return processed_data
    
    def postprocess(self, model_output):
        """结果后处理"""
        return final_result
```

#### 2. 注册模型
```yaml
# config.yaml
model:
  model_list:
    - NewModel  # 添加新模型
```

#### 3. 添加测试接口
```python
# app/main.py
@app.get("/test_new_model")
def test_new_model():
    model = models.get_model("NewModel")
    result = model(test_data)
    return result
```

### 添加新API接口

#### 1. 创建路由文件
```python
# app/routers/new_router.py
from fastapi import APIRouter

router = APIRouter(
    prefix="/new_api",
    tags=["new_api"]
)

@router.post("/endpoint")
async def new_endpoint(data: dict):
    # 处理逻辑
    return {"result": "success"}
```

#### 2. 注册路由
```python
# app/main.py
from app.routers import new_router

app.include_router(new_router.router)
```

### 代码规范

#### 1. Python代码风格
- 遵循PEP 8规范
- 使用类型提示
- 编写详细的docstring
- 适当的错误处理

#### 2. 提交规范
```bash
# 提交格式
git commit -m "feat: 添加新的书脊检测算法"
git commit -m "fix: 修复OCR识别精度问题"
git commit -m "docs: 更新API文档"
```

#### 3. 测试要求
- 新功能必须包含单元测试
- 测试覆盖率不低于80%
- 集成测试验证端到端功能

## 📊 版本历史

### v1.2.0 (2024-12-XX)
- ✨ 新增XFeat特征匹配算法
- 🚀 优化书脊检测精度
- 🐛 修复重叠区域计算bug
- 📝 完善API文档

### v1.1.0 (2024-11-XX)
- ✨ 新增Celery异步任务处理
- 🚀 支持多图片并行处理
- 🔧 优化内存使用
- 🐛 修复配置文件加载问题

### v1.0.0 (2024-10-XX)
- 🎉 首个正式版本发布
- ✨ 完整的书脊检测和OCR功能
- 🚀 支持Docker部署
- 📝 完整的项目文档

## 🤝 贡献指南

### 如何贡献

1. **Fork项目**
   ```bash
   git clone https://github.com/your-username/vlibrary_inference.git
   ```

2. **创建特性分支**
   ```bash
   git checkout -b feature/new-feature
   ```

3. **提交更改**
   ```bash
   git commit -m "feat: 添加新功能"
   ```

4. **推送分支**
   ```bash
   git push origin feature/new-feature
   ```

5. **创建Pull Request**

### 贡献类型

- 🐛 **Bug修复**: 修复现有功能的问题
- ✨ **新功能**: 添加新的功能特性
- 🚀 **性能优化**: 提升系统性能
- 📝 **文档改进**: 完善项目文档
- 🧪 **测试增强**: 增加或改进测试用例
- 🔧 **工具改进**: 改进开发工具和流程

### 代码审查标准

- 代码符合项目规范
- 包含适当的测试用例
- 文档更新完整
- 性能影响评估
- 安全性检查

## 📞 技术支持

### 联系方式
- **邮箱**: tao.song@sh-rfid.com
- **项目地址**: [GitHub Repository]
- **问题反馈**: [GitHub Issues]

### 技术交流
- 定期技术分享会
- 代码审查会议
- 架构设计讨论
- 性能优化研讨

### 文档资源
- [API接口文档](docs/api.md)
- [部署指南](docs/deployment.md)
- [开发手册](docs/development.md)
- [故障排除](docs/troubleshooting.md)

## 📄 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 🙏 致谢

感谢以下开源项目和技术社区的支持：

- [FastAPI](https://fastapi.tiangolo.com/) - 现代化的Python Web框架
- [OpenCV](https://opencv.org/) - 计算机视觉库
- [Celery](https://docs.celeryproject.org/) - 分布式任务队列
- [Redis](https://redis.io/) - 内存数据库
- [MinIO](https://min.io/) - 对象存储服务
- [Docker](https://www.docker.com/) - 容器化平台

---

**VLibrary推理服务** - 让图书馆管理更智能 🚀

