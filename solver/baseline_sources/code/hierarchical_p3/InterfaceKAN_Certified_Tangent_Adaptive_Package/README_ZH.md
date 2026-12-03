# InterfaceKAN 切线应力证书及自适应计算研究包
本包包含新18材料（每种几何6个）、原始网络种子115–117的实验；不重新训练，不改变原始16D在线投影。P2校正是独立附加计算分支。所有最终对照使用32分段、两次细化P2参考和共同密集界面带取点。

## 复现
Python 3，numpy、scipy、pandas、torch、shapely（>=2.1）、threadpoolctl；单线程CPU。解压后进入本目录，执行 `python certified_dense_audit.py` 和 `python equilibrated_flux_audit.py`。前者生成逐案例数据及证书，后者计算平衡通量上界的数值积分。已有CSV保留实际运行结果。`summarize_results.py` 可复算方法和几何均值及分层配对bootstrap；随机重采样的区间可能有轻微差异。原始归档代码与模型在 unpacked 中。辅助脚本路径改为相对包目录。

## 结果与范围
- certified_results_dense/results.csv: 378行；certificates.csv: 54行；materials.csv: 18行。
- flux_audit/flux_results.csv: 54行（seed115，三个场）。连续误差上界公式严格成立于所列假设及精确积分；数值积分未做区间认证。
- 初始两个失败日志保留在 logs；最终采用曲边单元行列式数值最小值检查、曲边逆映射及包含性检查，两个双夹杂初始网格改16分段。最终结果不混用失败运行数据。
- CPU包含构网、相关网络和投影、标记、校正、记录的探测点计算，不含参考求解及密集验证；同网格探测映射缓存影响计时。没有等CPU优势。误差证书仅控制同一离散空间的代数误差，局部误差捕获不等于网格离散误差收缩。
- 英文增补稿是独立的研究补充，并非已整合的可投稿全文。未改动原稿作者。
