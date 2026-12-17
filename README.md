# 球场概率实验室（英超）
旧的随机森林、模型文件和实时取数脚本已从当前代码移除。`uvicorn api:app --host 0.0.0.0 --port 10000` 保持可用。
原入口展示新版私有网页链接，保留 `POST /predict/teams`；新增三项概率、预期进球及数据截止日。win/draw/loss 以主队为参考。
新 API 从动态攻防模型估出的快照系数计算比分，不使用赔率、首发、xG 或实时赛程。快照数据截止 2026-12-14，来源 [Football-Data](https://football-data.co.uk/englandm.php)，只提交球队汇总状态，不提交逐场数据。
网页端支持历史日期与热图。旧实现仍可通过版本历史恢复。
