"""Production compatibility layer for the new score model."""
import json
import math
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
MODEL = json.loads((ROOT / "data" / "model_snapshot.json").read_text(encoding="utf-8"))
TEAMS = MODEL["teams"]
URL = "https://football-match-lab.justbrownie7.chatgpt.site"
app = FastAPI(title="球场概率实验室")

ALIASES = {}
for team in TEAMS:
    ALIASES[team.casefold()] = team
    ALIASES[(team + " FC").casefold()] = team
for team, labels in {
    "Arsenal": "阿森纳", "Man United": "曼联|红魔|曼彻斯特联|Manchester United|Manchester United FC",
    "Man City": "曼城|蓝月亮|Manchester City|Manchester City FC", "Liverpool": "利物浦|红军|利物鸟",
    "Chelsea": "切尔西|蓝军|车路士", "Tottenham": "热刺|托特纳姆热刺|Tottenham Hotspur",
    "Newcastle": "纽卡斯尔|纽卡斯尔联|Newcastle United", "Everton": "埃弗顿", "Leeds": "利兹联",
    "Nott'm Forest": "诺丁汉森林|Nottingham Forest", "Coventry": "考文垂", "Hull": "赫尔城",
    "Brighton": "布莱顿", "Aston Villa": "阿斯顿维拉", "Sunderland": "桑德兰",
    "Wolves": "狼队", "West Ham": "西汉姆联", "Fulham": "富勒姆",
    "Bournemouth": "伯恩茅斯", "Brentford": "布伦特福德", "Crystal Palace": "水晶宫",
    "Ipswich": "伊普斯维奇", "Leicester": "莱斯特城",
}.items():
    if team in TEAMS:
        ALIASES.update({label.casefold(): team for label in labels.split("|")})


class MatchRequest(BaseModel):
    home_team: str = Field(min_length=1, max_length=80)
    away_team: str = Field(min_length=1, max_length=80)
    neutral: bool = False


def resolve(name):
    team = ALIASES.get(name.strip().casefold())
    if team is None:
        raise HTTPException(422, "无法识别球队；本版只覆盖快照中的英超球队。")
    return team


def probs(rate):
    result = [math.exp(-rate)]
    for i in range(1, 35):
        result.append(result[-1] * rate / i)
    return result


@app.get("/", response_class=HTMLResponse)
def home():
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>球场概率实验室</title>
<body style="max-width:680px;margin:64px auto;padding:0 22px;font:18px system-ui;color:#102221;background:#eef4ef">
<h1>球场概率实验室</h1><p>旧随机森林已停用。新版使用截至 {MODEL['date']} 的英超赛果，网页仅对所有者开放。</p>
<p><a href="{URL}">打开新版可视化</a> · <a href="/docs">API 文档</a></p></body></html>"""


@app.get("/health")
def health():
    return {"status": "ok", "model": "dynamic-poisson-v1", "snapshot": MODEL["date"]}


@app.post("/predict/teams")
def predict(match: MatchRequest):
    h, a = resolve(match.home_team), resolve(match.away_team)
    if h == a:
        raise HTTPException(422, "主队和客队不能相同。")
    H, A = TEAMS[h], TEAMS[a]
    calc = lambda v: min(6.0, max(.12, math.exp(v)))
    x = calc(MODEL["base"] + (0 if match.neutral else MODEL["home"]) + H["a"] - A["d"])
    y = calc(MODEL["base"] + A["a"] - H["d"])
    p, q = probs(x), probs(y)
    labels = ["win", "draw", "loss"]
    w = dict.fromkeys(labels, 0.0)
    best = (-1.0, 0, 0)
    for i, u in enumerate(p):
        for j, v in enumerate(q):
            z = u * v
            w["win" if i > j else "draw" if i == j else "loss"] += z
            if z > best[0]:
                best = (z, i, j)
    total = sum(w.values())
    return {
        "prediction": max(w, key=w.get), "probabilities": {k: v / total for k, v in w.items()},
        "expected_goals": {"home": x, "away": y},
        "most_likely_score": {"home": best[1], "away": best[2], "probability": best[0] / total},
        "snapshot": MODEL["date"],
        "features": {"home_team": h, "away_team": a, "home_avg_goals": H["home_avg_goals"],
                     "away_avg_goals": A["away_avg_goals"], "home_win_rate": H["home_win_rate"]},
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
