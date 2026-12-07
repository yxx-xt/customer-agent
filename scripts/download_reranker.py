from FlagEmbedding import FlagReranker

# 加载本地模型，use_fp16 节省显存
reranker = FlagReranker(
    r"F:\AI\customer_agent\models\reranker",
    use_fp16=True
)

# 测试样例：查询 + 候选段落
query = "怎么修改订单收货地址？"
passages = [
    "订单支付完成后，在发货前可以在订单详情页修改收货地址。",
    "本店支持7天无理由退换货，收到货不满意可以申请退款。",
    "优惠券需要在有效期内使用，一单只能用一张。"
]

print("===== 重排打分结果 =====")
for idx, p in enumerate(passages):
    # 返回列表，取第一个元素
    score = reranker.compute_score([query, p])
    score_val = score[0]
    print(f"段落{idx+1} 分数：{score_val:.4f} | 内容：{p}")
