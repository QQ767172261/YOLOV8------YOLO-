![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3fe10a0838cb4af5be010015de68a30f.png)
1![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c53ce7c68eee4ab984b1f0d79c5969d2.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/54bf45a93b674974aa1e679d0e511a9c.png)
# Hard Hat Universe 数据集总结表
|项目|详情|
| ---- | ---- |
|**数据集类别**|6类：head（头部）、helmet（头盔）、person（人）、hi-viz helmet（高亮头盔）、hi-viz vest（高光背心）、random（随机）|
|**数据数量**|图像：7036张；数据集版本：15个；模型：3个；总浏览：29k次，下载：1.1k次|
|**数据格式**|，支持导出为适配各类模型的格式，可进行预处理与增强|
|**应用领域**|1. 工地/工厂安全生产监测，识别工人是否规范佩戴安全帽、穿着反光衣<br>2. 安防监控，人员与头部目标检测<br>3. 计算机视觉目标检测模型教学与实践练习|

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/86f26f0056dc4837ab9ebcd891a65883.png)
1![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/137fe6c5f3a54ca4b7bc32f45a965a7e.png)
1![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1cc156812d7c494d80220a57cc24df2e.png)
下面给出基于 **YOLOv8** 训练该安全帽数据集的完整代码，可直接运行。

# 1. 训练代码（Python + YOLOv8）
```python
# 安装依赖
import os
import subprocess
subprocess.run(["pip", "install", "ultralytics"], check=True)

from ultralytics import YOLO

# 1. 加载预训练模型
model = YOLO("yolov8s.pt")

# 2. 开始训练
# data.yaml 需自己根据数据集路径配置
results = model.train(
    data="hardhat.yaml",    # 数据集配置文件
    epochs=100,             # 训练轮数
    imgsz=640,              # 输入尺寸
    batch=16,               # 批次大小
    patience=15,            # 早停
    save=True,              # 保存最佳模型
    device=0                # 使用GPU，无GPU则设为cpu
)

# 3. 评估模型
metrics = model.val()

# 4. 推理示例
model.predict(
    source="test_image.jpg",
    save=True,
    conf=0.25
)
```

# 2. 配套配置文件 hardhat.yaml
```yaml
# 数据集路径（按实际修改）
path: ./hard-hat-dataset
train: images/train
val: images/val
test: images/test

# 类别（与网页一致）
nc: 6
names:
  0: head
  1: helmet
  2: person
  3: hi-viz helmet
  4: hi-viz vest
  5: random
```

# 3. 数据集结构（标准YOLO格式）
```
hard-hat-dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```


