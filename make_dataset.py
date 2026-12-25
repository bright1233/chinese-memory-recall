"""Generate a larger fictional Chinese memory dataset deterministically.

360 memories (20 fact types x 6 values x 3 people), 100 paraphrased
queries. A query asks about a fact value ("谁对花生过敏"); any of the
3 memories carrying that fact is an acceptable answer, so metrics use
the best rank among acceptable answers. All people/events fictional.
"""
import json
import random

random.seed(42)

NAMES = ["小明", "小红", "阿强", "小丽", "老王", "小张", "小芳", "阿杰", "小梅", "大刘",
         "小周", "小吴", "阿珍", "小陈", "小林", "老李", "小赵", "阿敏", "小孙", "小钱",
         "阿豪", "小雪", "老张", "小何", "阿斌", "小燕", "小马", "阿萍", "小郭", "老周",
         "小冯", "阿涛", "小董", "小梁", "阿霞", "小宋", "老吴", "小郑", "阿凯", "小魏",
         "小蒋", "阿兰", "小沈", "老郑", "小韩", "阿峰", "小唐", "小曹", "阿娟", "小邓",
         "老何", "小袁", "阿磊", "小邹", "小金", "阿武", "小夏", "老冯", "小陆", "阿梅"]

FACTS = [
    ("{n}喜欢{v}，每周都要去两三次", "谁喜欢{v}", ["打篮球", "踢足球", "打羽毛球", "游泳", "爬山", "骑行"]),
    ("{n}对{v}过敏，碰都不能碰", "谁对{v}过敏", ["花生", "海鲜", "芒果", "牛奶", "鸡蛋", "花粉"]),
    ("{n}养了一只{v}，特别黏人", "谁养了{v}", ["橘猫", "柯基", "布偶猫", "金毛", "仓鼠", "鹦鹉"]),
    ("{n}在{v}工作，已经干了五年", "谁在{v}上班", ["银行", "医院", "学校", "互联网公司", "设计院", "出版社"]),
    ("{n}的家乡在{v}，每年春节都回去", "谁的老家在{v}", ["湖南", "四川", "福建", "东北", "山西", "云南"]),
    ("{n}每天早上{v}，雷打不动", "谁早上{v}", ["跑步五公里", "打太极", "喝一杯温水", "背单词", "做瑜伽", "遛狗"]),
    ("{n}不吃{v}，点菜的时候总要提醒", "谁不吃{v}", ["香菜", "辣椒", "葱花", "肥肉", "内脏", "生姜"]),
    ("{n}正在准备{v}，每天复习到很晚", "谁在备考{v}", ["司法考试", "研究生考试", "教师资格证", "注册会计师", "公务员考试", "雅思"]),
    ("{n}的车是{v}色的，去年刚买的", "谁的车是{v}色", ["白", "黑", "银灰", "深蓝", "红", "墨绿"]),
    ("{n}喜欢喝{v}，不加糖", "谁爱喝{v}", ["冰美式", "绿茶", "柠檬水", "豆浆", "乌龙茶", "黑咖啡"]),
    ("{n}的孩子今年上{v}年级", "谁的孩子上{v}年级", ["一", "二", "三", "四", "五", "六"]),
    ("{n}每周{v}晚上去上课", "谁{v}晚上有课", ["周一", "周二", "周三", "周四", "周五", "周日"]),
    ("{n}的生日是{v}月", "谁{v}月过生日", ["一", "三", "五", "七", "九", "十一"]),
    ("{n}喜欢看{v}电影，最爱反复刷", "谁喜欢{v}片", ["科幻", "悬疑", "喜剧", "纪录", "武侠", "动画"]),
    ("{n}在学{v}，准备考级", "谁在学{v}", ["钢琴", "日语", "书法", "绘画", "舞蹈", "编程"]),
    ("{n}的血压偏高，每天吃{v}", "谁要吃{v}", ["降压药", "降糖药", "钙片", "维生素", "中药", "鱼油"]),
    ("{n}开了一家{v}店，生意不错", "谁开{v}店", ["牛肉面", "面包", "花", "奶茶", "书", "咖啡"]),
    ("{n}的近视度数是{v}度", "谁近视{v}度", ["三百", "四百", "五百", "六百", "七百", "八百"]),
    ("{n}喜欢收集{v}，家里摆了一柜子", "谁收藏{v}", ["邮票", "手办", "球鞋", "黑胶唱片", "茶壶", "模型"]),
    ("{n}年轻时当过{v}，干了好几年", "谁当过{v}", ["兵", "知青", "运动员", "记者", "导游", "厨师"]),
]

entries = []  # (text, fact_type, value)
for ti, (tmpl, qt, values) in enumerate(FACTS):
    for v in values:
        for name in random.sample(NAMES, 3):
            entries.append((tmpl.format(n=name, v=v), ti, v))
random.shuffle(entries)
memories = [e[0] for e in entries]

queries = []
combos = [(ti, v) for ti, (_, _, values) in enumerate(FACTS) for v in values]
for ti, v in random.sample(combos, 100):
    acceptable = [i for i, e in enumerate(entries) if e[1] == ti and e[2] == v]
    queries.append({"q": FACTS[ti][1].format(v=v), "acceptable": acceptable})

json.dump({"memories": memories, "queries": queries},
          open("dataset_large.json", "w"), ensure_ascii=False, indent=1)
print(len(memories), "memories,", len(queries), "queries")
