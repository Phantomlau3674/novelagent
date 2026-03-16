import asyncio
from src.config import load_config
from src.skills_core import session

FEEDBACK = """把这一章扩到3200到3600字，不要改主线事件顺序。重点补强四处：
1）舞台前半段再增加2到3个具体反应镜头：投资人、技术同事、老陈想上台又被挡回去，让主角不是单独演讲；
2）乌鲁克演示段增加更具体的系统崩溃链条，但不能写成长篇理论，必须始终穿插身体恶化和台下反应；
3）倒台和急救前后补厚，写清老陈冲上台、有人喊120、现场一瞬失控，让死亡更有现场感；
4）进入光脉后到评估厅前，再补300到600字过渡，强调被拖拽、信息洪流、三分钟适应期的压迫感。
保持现在这种短句、硬感、外部事件密度。不要回到旧版那种大段观光和抽象比喻。结尾仍落在欢迎来到录用司。"""

async def main():
    load_config("config/settings.yaml")
    await session.init("wenming_zhilun_001")
    print("session ready", flush=True)
    try:
        result = await asyncio.wait_for(session.revise_chapter(1, FEEDBACK), timeout=240)
        print("done", flush=True)
        print(f"success={result.success}", flush=True)
        print(f"error={result.error}", flush=True)
        print(f"len={len(result.content or '')}", flush=True)
    except Exception as exc:
        print(type(exc).__name__, exc, flush=True)
        raise

asyncio.run(main())
