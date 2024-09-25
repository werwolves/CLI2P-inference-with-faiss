## 自研的图文相似度模型
🔥 直接运行predict.py即可 完成 CLI2P 的直观体验  
🚀 使用faiss完成相似图文的快速搜索， 运行main.py即可体验!!!  
🔔 权重文件位于：/usr/weights/CLI2P （121服务器）
<!-- ⚙️ ❌ -->
###  🔥 TODO-LIST  
- ✅ 将图文数据转换为特征向量数据 ---- 已完成  
- ✅ 在该工程中引入faiss向量搜索库 --- 已完成
- ⚙️ 需要一定量的测试，证明其可用性 --- faiss.METRIC_L2 与 torch.sum((preds_x1-preds_x2)**2, dim=1) 计算误差在可控范围内
- ✅ 在测试分支上增加了测试图像搜索准确率的方法
- - step1：按照一定的个数准备测试数据(参考utils/gen_testdatasets.ipynb注释)
- - step2：运行 utils/gen_testdatasets.ipynb
- - step3：python predict_acc.py 查看控制台即可获取， 图文搜索的准确率

