# report-pics 配图说明

本目录只存放 `report.md` 中引用的**结果类**图表（训练曲线、混淆矩阵、PR/F1 曲线、逐类指标、改进对比），均由实验产物脚本生成（`tools/make_report_figs.py`），不是示意图；数据样例、标注截图、检测网格等过程性图片不放入报告。

| 文件 | 内容 |
| --- | --- |
| fig07_train_curves.jpg | baseline(320) 与改进(480) 的训练损失、验证 mAP 曲线 |
| fig08_results.jpg | Ultralytics 自动生成的 results.png（完整训练过程） |
| fig09_confusion_matrix.jpg | 验证集混淆矩阵（纵轴预测、横轴真实） |
| fig10_pr_curve.jpg | Precision-Recall 曲线 |
| fig11_f1_curve.jpg | F1-置信度曲线 |
| fig14_improve_compare.jpg | 改进前后核心指标对比 |
| fig15_per_class.jpg | 逐类 P / R / mAP50 |

复现：`python tools/make_report_figs.py`（依赖 `runs/` 下的训练与评价产物）。
