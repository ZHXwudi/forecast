# AIDC 电力负荷 / 电价预测工作台

这是一个面向 AIDC、储能和电力交易场景的 Streamlit 应用。它可以读取本目录内的 `CSV/XLSX` 文件，也支持页面上传数据，自动识别时间列和预测目标列，完成清洗、特征工程、回测、预测和结果下载。

## 快速运行

```powershell
streamlit run app.py
```

当前目录自带的 `price_input_foreign.csv` 是小时级电价数据，应用会默认识别 `日期+时间` 为时间轴、`电价` 为预测目标。后续换成负荷数据时，只要有时间列和数值目标列即可。

## 模型

- 季节基线：昨日/上周同小时。
- 岭回归：日历周期、滞后项、滚动均值和波动率。
- KNN 相似日：寻找历史形态相近时段。
- MLP 神经网络：纯 NumPy 两层神经网络，避免依赖 PyTorch/TensorFlow。
- 验证集加权集成：按验证集 MAE 自动加权，并输出 P10-P90 经验预测区间。

## AIDC 与储能的关系

AIDC 的用电特征是高功率、高可靠性、集中接入和快速波动。储能在这里不只是备用电源，而是分成芯片/服务器缓冲、机架级储能、UPS、电池储能电站、园区能源管理和电力市场交易优化几层。预测模型负责给储能调度提供前置输入：未来负荷、未来电价、峰值风险、低价充电窗口和高价放电窗口。

## 参考资料

- IEA, Energy and AI: https://www.iea.org/reports/energy-and-ai/executive-summary
- Grid Integration of AI Data Centers, arXiv 2603.00415: https://arxiv.org/abs/2603.00415
- Deep Learning for Electricity Price Forecasting, arXiv 2602.10071: https://arxiv.org/abs/2602.10071
- Temporal Fusion Transformer, arXiv 1912.09363: https://arxiv.org/abs/1912.09363
- PatchTST, arXiv 2211.14730: https://arxiv.org/abs/2211.14730
- Distributional Neural Networks for EPF, arXiv 2207.02832: https://arxiv.org/abs/2207.02832
