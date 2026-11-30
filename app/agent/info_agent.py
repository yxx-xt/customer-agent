from typing import Any
from app.rag.retriever import rag_retriever

IDENTITY_PATTERNS = [
    "你是什么",
    "你是谁",
    "你叫什么",
    "介绍一下",
    "自我介绍",
    "你能做什么",
    "能干嘛",
    "有什么功能",
    "你是干嘛的",
    "你是机器人",
    "你是ai",
]


class InfoRetrievalAgent:
    """专门负责回答『我是谁 / 平台是什么 / 能提供什么咨询』的信息检索子 Agent"""

    @staticmethod
    def is_identity_query(question: str) -> bool:
        q = question.lower().strip().rstrip("？?！!。.～~")
        return any(pat in q for pat in IDENTITY_PATTERNS)

    def answer(self, question: str, llm: Any = None) -> dict[str, Any]:
        hits = rag_retriever.retrieve("星云智仓 CloudERP 产品简介 核心功能 适用客户", k=2)
        sources = [
            {
                "chunk_id": h.get("chunk_id"),
                "type": h.get("type"),
                "score": round(float(h.get("score", 0.0)), 4),
                "source": h.get("source"),
                "snippet": h.get("text", "")[:120],
            }
            for h in hits
        ]

        reply = (
            "我是**星云智仓 CloudERP 智能客服助手**。\n\n"
            "星云智仓 CloudERP 是一款面向电商卖家与全渠道零售商的云端订单管理（OMS）与仓储物流协同（WMS）系统，"
            "支持多平台抓单、智能审单、电子面单打印、多仓库存同步及财务对账。\n\n"
            "我可以帮您查询以下内容：\n"
            "- **版本与售价**：试用版、基础版、专业版、企业版的报价与计费周期\n"
            "- **额度与超额**：月度处理订单额度、20% 大促免费缓冲及阶梯超额计费\n"
            "- **增购与升级**：店铺、实体仓、员工账号增购包及订单加油包\n"
            "- **店铺、权限与数据**：店铺绑定/解绑规则、子账号权限及到期数据保留期\n"
            "- **退款与发票**：首购 7 天无忧退款规则、数电普票/专票与红字冲销\n\n"
            "您可以直接告诉我您想了解哪一项！"
        )

        return {
            "reply": reply,
            "rewritten_question": None,
            "sources": sources,
        }


info_agent = InfoRetrievalAgent()