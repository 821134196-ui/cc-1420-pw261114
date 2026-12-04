# 多模型推理代理：版本化公共预处理 + 进程内/落盘两种共享路径

多个模型对同一批请求做推理时，共享一份**公共预处理**结果，再各自执行**增量变换**。
本项目用真实小模型（scikit-learn）与**可变冷启时长**，对照两条共享路径对等待与
内存的影响，并逐请求核对两条路径的结果一致性。

## 需求与对应实现

| 需求 | 实现 | 验证 |
|---|---|---|
| 公共预处理被多模型共享，各自再做增量变换 | `preprocess.py` 产出版本化共享向量；`model_core.py` 两个模型各自接 StandardScaler+LogReg / Tfidf+ComplementNB | 训练准确率 + parity |
| 模型冷启中，已就绪的公共数据不能因**另一个模型取消**而失效 | `memory_cache.py`：取消=退订，共享计算不可取消（orphan completion）；`disk_cache.py`：取消=放弃等锁，绝不删文件 | `bench/scenario_cancel.py` |
| 更新预处理规则后，旧结果不能交给新版 | 缓存键含规则版本+内容哈希；落盘按版本分目录；产物头三重校验，伪造/陈旧产物隔离到 `.stale/`；模型工件按训练规则版本门控 | `bench/scenario_upgrade.py` |
| 真实小模型 + 可变冷启 | sklearn 真实分类器；冷启延迟固定种子在 1.2–2.8s 均匀抽样，两条路径同序列 | `worker.sample_cold_starts` |
| 进程内共享 vs 落盘共享的等待/内存对照 | 条件变量单飞 vs `flock` 单飞+pickle；RSS/PSS/私有内存三路口径 | `bench/benchmark.py` |
| 逐请求对照两条路径结果 | 同序同状态，预测标签与概率逐字节相等 | `parity.json` + 单元测试 |

## 目录结构

```
inference_proxy/
  config.py          路径、特征维度、冷启区间等配置
  preprocess.py      版本化公共预处理（v1/v2 真实规则差异、缓存键、产物头）
  cache_base.py      缓存结果类型与统计口径
  memory_cache.py    进程内共享：单飞 Future + 订阅者引用计数
  disk_cache.py      落盘共享：版本目录 + flock 双检锁 + 原子 rename + 头校验
  model_core.py      两个真实 sklearn 模型的训练/加载/增量变换/预测
  worker.py          独立子进程 worker（可变冷启、管道协议）
  proxy.py           两个对称后端：InProcessBackend / SubprocessBackend
  memory.py          /proc 内存采样（RSS/PSS/私有页）
  data.py            20newsgroups（离线时回退确定性合成语料）
bench/               训练、基准、两个正确性场景、报告生成入口
tests/               17 个 pytest 用例（含真实跨进程 flock 单飞）
results/             基准产物、场景结论、report.html 仪表盘、REPORT.md
```

## 运行方式

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1) 训练两个真实模型（工件写入 models/）
.venv/bin/python -I bench/train_models.py

# 2) 单元测试
.venv/bin/python -I -m pytest tests/ -q

# 3) 两个正确性场景（取消隔离 / 规则升级隔离）
.venv/bin/python -I bench/scenario_cancel.py
.venv/bin/python -I bench/scenario_upgrade.py

# 4) 主基准（fork，50% 预取）；可选：--mp-context spawn、--prefetch-frac 0.0
.venv/bin/python -I bench/benchmark.py --n-per-model 24 --prefetch-frac 0.5

# 5) 汇总报告（results/report.html 与 results/REPORT.md）
.venv/bin/python -I bench/make_report.py
```

所有入口都用 `python -I` 运行，且数据/缓存目录与代码目录隔离；落盘缓存默认在
`/tmp/infproxy_diskcache`（原生文件系统，避免 9p 下文件锁变慢）。

## 关键结论（48 请求/路径，冷启 1.22s/1.85s，50% 预取）

- **结果等价**：两条路径 48 条请求的预测标签与概率完全一致，0 条不一致。
- **等待**：进程内缓存等待累计 ~0.004s（条件变量）；落盘 ~0.52s（flock 单飞 +
  pickle I/O），高约两个数量级；无预取压力下差异进一步放大。
- **内存**：进程内只有一份进程私有内存；多进程 RSS 合计因共享页重复计数而偏大，
  需用 PSS 公平比较；落盘路径把共享向量放到磁盘，进程私有内存显著更低，
  代价是 I/O 与锁等待。
- **冷启**：fork 实际就绪≈可变 sleep；spawn 额外承担约 4s 真实 import 初始化。
- **正确性**：取消不毁公共数据（orphan completion/产物保留均有断言）；
  v1→v2 升级后旧键不可见、旧产物被头校验拒绝、严格模式下旧模型拒绝启动。

## 设计要点

- **取消语义**：取消只影响"调用方是否继续等"，共享计算的生命周期与订阅者解耦。
- **版本身份**：`版本号 + 规则内容哈希 + 输入哈希` 组成缓存键；内容哈希可捕获
  "忘升版本号却改了规则"的事故。
- **原子落盘**：临时文件 + `fsync` + `os.replace` + 目录 fsync，崩溃只留下
  "没有文件"或"完整文件"两种状态，不存在半写产物。
- **公平对照**：两条路径同请求、同提交节奏、同冷启序列、同模型工件。
