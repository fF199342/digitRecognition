# report-pics 配图说明

本目录存放 `report.md` 中引用的全部配图，均由实验产物脚本生成（`tools/make_report_figs.py`），不是示意图。

| 文件 | 内容 |
| --- | --- |
| fig01_dataset_stats.jpg | 数据集规模、划分与 6 类实例分布 |
| fig02_labels_samples.jpg | 测试集标注样例（真实图片 + GT 框 + 类别） |
| fig03_label_fix.jpg | 冲突标记 / 类别偏移标签修复前后对比 |
| fig04_label_content.jpg | YOLO 标签文件内容与 5 列格式校验 |
| fig06_train_batch.jpg | 训练 batch 与数据增强效果（mosaic / 缩放 / 翻转） |
| fig07_train_curves.jpg | baseline(320) 与改进(480) 的训练损失、验证 mAP 曲线 |
| fig08_results.jpg | Ultralytics 自动生成的 results.png（完整训练过程） |
| fig09_confusion_matrix.jpg | 验证集混淆矩阵（纵轴预测、横轴真实） |
| fig10_pr_curve.jpg | Precision-Recall 曲线 |
| fig11_f1_curve.jpg | F1-置信度曲线 |
| fig12_detect_grid.jpg | 测试集检测结果可视化（置信度过滤后） |
| fig13_error_cases.jpg | 典型定位偏差/错分案例 |
| fig14_improve_compare.jpg | 改进前后核心指标对比 |
| fig15_per_class.jpg | 逐类 P / R / mAP50 |
| fig16_val_labels.jpg | 验证集标注真值 |
| fig17_val_pred.jpg | 验证集预测结果（与 fig16 同批图对照） |

复现：`python tools/make_report_figs.py`（依赖 `runs/` 下的训练与评价产物）。
