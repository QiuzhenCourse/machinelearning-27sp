# 第 01 章　阅读材料与图形出处

## 主教材 MLR

Jeremy Watt, Reza Borhani, Aggelos K. Katsaggelos. *Machine Learning Refined: Foundations, Algorithms, and Applications*, 2nd ed., Cambridge University Press, 2020. Chapter 1, pp. 1–18. 以纸书印刷页为准。图文件 mN.png 对应图 1.N，由本地第二版 PDF 高分辨率渲染、裁去图外正文和图注，保持图内标记及比例。图 1.7、1.10 用遮片按原面板顺序揭示。第 1 章本地资料目录只有正文 PDF，无独立作者课件或数值数据表。

| 讲义页 | 教材位置 | 内容与原图 |
|---|---|---|
| 3 | §1.1，第 1 页 | 机器学习定义与应用 |
| 4–9 | §1.2，第 1–4 页 | 图 1.1（2）、1.2（3）、1.3（4），猫狗照片、特征和训练 |
| 10–13、28 | §1.2，第 5–6 页 | 图 1.4（5）、1.5、1.6（6），验证与流程。图 1.1、1.4 照片见原书文献 [1] |
| 14–17 | §1.3、§1.3.1，第 6–11 页 | 第 16 页图 1.10（11）分类，第 17 页图 1.7（7）回归 |
| 18–20 | 例 1.1–1.4，第 8–10 页 | 图 1.8（8）学生贷款数据据原书文献 [2]。图 1.9（9）双对数标度关系。票房预测见原书文献 [3,4] |
| 21 | 例 1.5，第 11–12 页 | 图 1.11（12）人脸滑动窗口 |
| 22 | 讲义例 1.6，原书例 1.7 | 图 1.12（13），ADHD 研究见原书文献 [9] |
| 23 | 讲义例 1.7，原书例 1.10 | 图 1.13（14），手写数字识别 |
| 24 | 更多示例 | 原书例 1.6、1.8、1.9，见第 11–14 页 |
| 25–27 | §1.3.2，第 14–16 页 | 图 1.14（15）、1.15（16），投影与簇结构 |
| 38–41 | §1.4–1.5，第 16–18 页 | 图 1.16（17）、1.17（18），参数空间示意及总结 |

## 补充教材 DLWP

François Chollet, Matthew Watson. *Deep Learning with Python*, 3rd ed., Manning, 2025. [Chapter 5 · Fundamentals of machine learning](https://deeplearningwithpython.io/chapters/chapter05_fundamentals-of-ml/)。图文件 dN.png 为对应网页的 PNG 原图。第 12 页补充[训练、验证与测试](https://deeplearningwithpython.io/chapters/chapter05_fundamentals-of-ml/#training-validation-and-test-sets)。第 34 页概述打乱训练标签的实验，不引入其代码。

| 讲义页 | 图号与原图链接 | 讲解范围 |
|---|---|---|
| 29 | [图 5.1](https://deeplearningwithpython.io/chapters/chapter05_fundamentals-of-ml/#figure-5-1) | 训练与验证损失 |
| 30 | [图 5.2](https://deeplearningwithpython.io/chapters/chapter05_fundamentals-of-ml/#figure-5-2) | 异常数字 |
| 30 | [图 5.3](https://deeplearningwithpython.io/chapters/chapter05_fundamentals-of-ml/#figure-5-3) | 错标数字 |
| 31 | [图 5.4](https://deeplearningwithpython.io/chapters/chapter05_fundamentals-of-ml/#figure-5-4) | 离群点 |
| 32 | [图 5.5](https://deeplearningwithpython.io/chapters/chapter05_fundamentals-of-ml/#figure-5-5) | 歧义区域 |
| 33 | [图 5.6](https://deeplearningwithpython.io/chapters/chapter05_fundamentals-of-ml/#figure-5-6) | 随机噪声与零值 |
| 35 | [图 5.11](https://deeplearningwithpython.io/chapters/chapter05_fundamentals-of-ml/#figure-5-11) | 数据覆盖 |
| 36 | [图 5.17](https://deeplearningwithpython.io/chapters/chapter05_fundamentals-of-ml/#figure-5-17) | 读钟的特征工程 |
| 37 | [图 5.20](https://deeplearningwithpython.io/chapters/chapter05_fundamentals-of-ml/#figure-5-20) | 影评分类中的L2惩罚 |

## 课程自制内容与使用范围

- 封面、学习流程、数据划分、任务对照、随机配对、参数曲线与小结均为自绘 SVG。第 34 页为数字示意，不是 MNIST 原始文件。第 18 页用图上读数估计端点变化量，第 19 页由幂律推得 16 倍手算。班车、类别比例和投影手算均为课堂例题。
- 第 9 页的二维坐标按图 1.2 与 1.5 估读、归一化并微调以区分相邻标记。分类线由实验参数生成。原书只给出了图示。第 29 页分段预测、第 39 页三点回归为自拟实验，独立于并列的原图。可在随附 Notebook 和 figures.js 中检查全部数值。
- 文字为课程中文讲解。教材插图及原图内第三方素材的权利归原权利人。Manning 在[章末](https://deeplearningwithpython.io/chapters/chapter05_fundamentals-of-ml/#copyright)保留全部权利。
- remark.js 遵循 MIT 许可，MathJax 遵循 Apache License 2.0，许可原文随课程网站与生成网页保存。工具依赖 Python 3、Pandoc、Node.js、Playwright、Chrome 和 pypdf。学生直接打开离线页面无需安装构建工具。
