from typing import List, Optional, Tuple

from schemas import ChatRequest, ChatResponse, ChatMessage, TaskType
from knowledge_base import load_knowledge_base, simple_retrieval
from llm_client import LLMClient


class MarketingAgentService:
    """
    营销文案 Agent：
    - 自动识别写作 / 优化
    - 文案撰写时检索知识库
    - 支持多轮对话（外部传入 history）
    """

    def __init__(self) -> None:
        self.llm = LLMClient()
        self.kb_chunks = load_knowledge_base()
        # 产品类别提示词模板，可按需继续扩展/微调
        self.category_prompts = {
            "美妆护肤类": (
                "【创作任务】为[产品名称，如：氨基酸洁面乳]撰写小红书笔记文案，产品亮点："
                "[1. 核心功效，如：温和清洁不紧绷；2. 使用体验，如：泡沫细腻/洗完不假滑]。\n\n"
                "【人群画像】[肤质，如：干敏皮]，[生活状态，如：22岁应届生，每天带妆面试]，"
                "痛点：[如：卸妆后洗脸怕刺激/预算有限买平价款]。\n\n"
                "【场景细节】请融入具体生活片段，如“面试完回宿舍卸妆”“早上赶时间洗脸”，"
                "描述使用前后的对比（如“以前用皂基洗完脸拔干，这款洗完摸起来软软的”）。\n\n"
                "【风格要求】像和闺蜜分享好物，口语化、有细节，无“爆款”“神器”等夸张词，结尾加1句真诚推荐。\n\n"
                "【输出规范】120-150字，附4个相关话题（如#干敏皮洁面 #平价护肤 #应届生护肤）。"
            ),
            "家居好物类": (
                "【创作任务】为[产品名称，如：可折叠晾衣架]撰写抖音口播文案，产品核心价值："
                "[1. 解决问题，如：租房阳台小晾不下衣服；2. 优势，如：折叠后不占空间/承重10斤]。\n\n"
                "【人群画像】[身份，如：23岁租房女生]，[日常困扰，如：洗完的卫衣、牛仔裤没地方晾，堆着容易皱]。\n\n"
                "【场景设计】以“开箱/日常使用”视角切入，加入动作描述（如“从柜子里拿出来撑开”“挂完5件衣服还很稳”），"
                "用口语化短句（避免长句），符合口播节奏。\n\n"
                "【风格要求】接地气，带点生活小吐槽（如“租房真的连晾衣服的地方都抠搜”），结尾引导互动（如“你们租房都有啥收纳烦恼？评论区说”）。\n\n"
                "【输出规范】80-120字，语言有画面感，适配15-30秒短视频。"
            ),
            "美食减脂类": (
                "【创作任务】为[产品名称，如：即食鸡胸肉]撰写朋友圈营销文案，产品特点："
                "[1. 口感，如：不柴不塞牙；2. 便捷性，如：开袋即食/常温保存]。\n\n"
                "【人群画像】[目标，如：减脂的职场人]，[痛点，如：加班没时间做饭，想吃点健康的又怕麻烦]。\n\n"
                "【场景融入】结合“加班餐”“减脂期加餐”场景，描述真实感受（如“下午4点饿到发慌，开一袋垫肚子，比吃薯片健康多了”）。\n\n"
                "【风格要求】像日常分享，不刻意营销，可加1句生活化吐槽（如“减脂真的怕饿，还好有这个”），适合朋友圈熟人社交氛围。\n\n"
                "【输出规范】60-100字，结尾可附“需要链接的私我”温和引导。"
            ),
            "穿搭服饰类": (
                "【创作任务】为[产品名称，如：高腰阔腿牛仔裤]撰写电商详情页短文案（用于主图/卖点栏），"
                "产品核心优势：[1. 版型特点，如：高腰显腿长/阔腿遮胯宽；2. 面料优势，如：弹力牛仔/不易变形；3. 搭配性，如：百搭T恤/衬衫]。\n\n"
                "【人群画像】[年龄，如：20-35岁]，[身材痛点，如：梨形身材/腿粗]，[穿搭需求，如：日常通勤/周末出游]。\n\n"
                "【场景呈现】分场景描述穿着效果（如“通勤搭白衬衫干练，周末配卫衣休闲”），突出身材修饰效果（如“梨形穿胯部超服帖，视觉瘦5斤”）。\n\n"
                "【风格要求】清晰直观，用短句突出核心卖点，避免晦涩词汇，兼顾实用性与吸引力。\n\n"
                "【输出规范】每条卖点30-50字，共3-4条，适配电商详情页“核心卖点”模块。"
            ),
            "母婴育儿类": (
                "【创作任务】为[产品名称，如：宝宝防漏辅食围兜]撰写视频号口播文案，产品核心价值："
                "[1. 解决问题，如：喂辅食时汤汁漏满身；2. 优势，如：防水防油/易清洗/可调节大小]。\n\n"
                "【人群画像】[身份，如：0-1岁宝宝妈妈]，[日常困扰，如：每次喂辅食都要换2件衣服，洗起来麻烦]。\n\n"
                "【场景设计】以“真实带娃场景”切入，加入互动细节（如“给宝宝戴上围兜，喂米糊时汤汁滴上去全接住”），"
                "穿插宝妈共鸣话术（如“带娃已经够累了，能省一件事是一件”）。\n\n"
                "【风格要求】亲切有共鸣，像宝妈间分享经验，结尾引导关注（如“关注我，分享更多带娃省心好物”）。\n\n"
                "【输出规范】100-150字，适配30-45秒短视频，语言有画面感和情绪感染力。"
            ),
            "零食干货类": (
                "【创作任务】为[产品名称，如：无蔗糖坚果酥]撰写社群推广文案，产品特点："
                "[1. 口感，如：酥香不腻；2. 健康属性，如：无蔗糖/坚果含量60%；3. 便捷性，如：独立小包装]。\n\n"
                "【人群画像】[身份，如：办公室白领/控糖人群]，[需求，如：下午加餐解饿/想吃零食又怕胖]。\n\n"
                "【场景融入】结合“办公室下午茶”“追剧”场景，加入社群专属福利（如“群友专属买2送1，仅限今天”）。\n\n"
                "【风格要求】活泼接地气，带点紧迫感，突出“专属福利”，适合社群互动氛围。\n\n"
                "【输出规范】80-100字，结尾附购买链接引导（如“点击群内小程序直接拍”）。"
            ),
        }
        # 文案风格模板
        self.style_prompts = {
            "生活化分享风": (
                "【文案风格：生活化分享风】\n"
                "核心：真实感、共鸣感，像在和朋友聊天。\n"
                "适用场景：小红书、朋友圈、社群等社交平台，适配美妆护肤、家居好物、日常穿搭等品类。\n\n"
                "创作要点：\n"
                "1）用第一人称“我”，融入时间、地点、动作等具体生活片段；\n"
                "2）对比使用前后的变化，突出“体验差异”；\n"
                "3）语气自然口语化，无生硬营销感，用温和推荐结尾。\n"
                "示例语气词包括但不限于：“我发现”“试了下”“亲测”“太省心了”“不像以前”等。"
            ),
            "简洁高效风": (
                "【文案风格：简洁高效风】\n"
                "核心：直观、易记忆，一眼看懂卖点。\n"
                "适用场景：电商主图、短视频标题、海报文案等，适配各类快消品（如饮料、零食、平价服饰）。\n\n"
                "创作要点：\n"
                "1）提炼1个核心卖点 + 1个用户利益，避免堆砌信息；\n"
                "2）使用短句或对仗结构，朗朗上口、便于记忆；\n"
                "3）可适度加入“速抢”“必备”“核心”“认准”“爆款”等词，但避免过度夸张。"
            ),
            "福利促销风": (
                "【文案风格：福利促销风】\n"
                "核心：紧迫感、吸引力，突出优惠力度。\n"
                "适用场景：社群、直播带货、电商大促（如618、双11）等，适配各类有价格优势的产品。\n\n"
                "创作要点：\n"
                "1）清晰标注优惠与福利（如“群友专属买2送1”“今日下单立减30元”）；\n"
                "2）强调限时/限量，营造“现在不买就错过”的紧迫感；\n"
                "3）用直接引导语（如“点击小程序直接拍”）降低决策门槛。\n"
                "示例关键词：“专属”“限时”“立减”“买送”“最后”“抢完即止”等。"
            ),
            "文艺质感风": (
                "【文案风格：文艺质感风】\n"
                "核心：格调、氛围感，弱化直白营销。\n"
                "适用场景：高端美妆、香薰、文创产品、服饰穿搭等，适配小红书“精致生活”话题、品牌公众号等。\n\n"
                "创作要点：\n"
                "1）用比喻、感官描述（视觉/嗅觉/触觉）营造画面感和氛围；\n"
                "2）关联生活场景（如“傍晚的书桌，配一盏暖光小夜灯”），体现生活格调；\n"
                "3）减少硬性功能罗列，用“光影/触感/气息/沉浸/仪式感/温柔”等词传递情绪与质感。"
            ),
        }

    @staticmethod
    def decide_task_type(user_input: str, history: List[ChatMessage]) -> TaskType:
        """
        非学习版意图识别：根据输入关键词和上下文简单判断。
        你之后可以用少量标注数据训练一个分类器替代这一段逻辑。
        """
        text = (user_input or "").strip()
        text_lower = text.lower()

        # 明显优化类关键词
        optimize_keywords = [
            "优化",
            "润色",
            "改写",
            "精简",
            "提升转化",
            "更有吸引力",
            "改好一点",
            "再专业一点",
        ]

        for kw in optimize_keywords:
            if kw in text:
                return TaskType.OPTIMIZE

        # 如果上一轮 assistant 回复中已经给过一段文案，本轮又提到“再改一版”等，也视为优化
        if history:
            last_assistant = next((m for m in reversed(history) if m.role == "assistant"), None)
            if last_assistant and len(last_assistant.content) > 50 and any(
                flag in text for flag in ["再改", "再优化", "再写一版", "再来一版"]
            ):
                return TaskType.OPTIMIZE

        # 默认：视为撰写
        return TaskType.WRITE

    async def handle_chat(self, request: ChatRequest) -> ChatResponse:
        # 1. 确定任务类型：显式指定 > 自动识别
        if request.explicit_task_type is not None:
            task_type = request.explicit_task_type
        else:
            task_type = self.decide_task_type(request.user_input, request.history)

        used_snippets: List[str] = []

        # 1.1 写作任务时，尝试识别产品类别；如果完全没提类别且未明确“跳过”，则先做引导
        detected_category: Optional[str] = None
        if task_type == TaskType.WRITE:
            detected_category, skip_category_check = self._detect_category_with_history(
                request.user_input, request.history
            )
            if not skip_category_check and detected_category is None:
                guidance = (
                    "为了给你写得更准，请先告诉我文案的产品/服务类别：\n"
                    "1）美妆护肤类\n"
                    "2）家居好物类\n"
                    "3）美食减脂类\n"
                    "4）穿搭服饰类\n"
                    "5）母婴育儿类\n"
                    "6）零食干货类\n\n"
                    "直接回复如「美妆护肤类，产品是XXX」；如果不想提供，回复「跳过，直接生成」。"
                )
                return ChatResponse(
                    reply=guidance,
                    thinking=None,
                    decided_task_type=task_type,
                    used_knowledge_snippets=[],
                )

        # 1.2 写作任务时，基于历史+当前输入识别文案风格；如果没有风格信息且用户也未说“随便/你定”，则进行风格引导
        detected_style: Optional[str] = None
        if task_type == TaskType.WRITE:
            detected_style, skip_style_check = self._detect_style_with_history(
                request.user_input, request.history
            )
            if not skip_style_check and detected_style is None:
                style_guidance = (
                    "为了更贴近你想要的调性，请先选择一个文案风格（可复制编号或直接回复风格名）：\n\n"
                    "1）生活化分享风\n"
                    "   - 真实感、共鸣感，以“我”的视角分享使用体验，适合小红书/朋友圈/社群。\n"
                    "2）简洁高效风\n"
                    "   - 文字短平快，一眼说清卖点，适合电商主图、标题、海报。\n"
                    "3）福利促销风\n"
                    "   - 突出优惠力度和紧迫感，适合社群、直播、大促活动。\n"
                    "4）文艺质感风\n"
                    "   - 语言有画面感和氛围感，适合高端/有格调的产品。\n"
                    "5）我都要\n"
                    "   - 一次性输出以上四种风格的不同版本，方便你对比选择。\n\n"
                    "示例回复：\n"
                    "「选生活化分享风」/「走福利促销风」/「文艺质感风」/「我都要」。"
                )
                return ChatResponse(
                    reply=style_guidance,
                    thinking=None,
                    decided_task_type=task_type,
                    used_knowledge_snippets=[],
                )

        system_prompt = self._build_system_prompt(task_type, detected_category, detected_style)

        messages: List[ChatMessage] = [
            ChatMessage(role="system", content=system_prompt),
            *request.history,
            ChatMessage(role="user", content=request.user_input),
        ]

        # 2. 文案撰写时可选启用知识库检索
        if task_type == TaskType.WRITE and request.enable_knowledge:
            retrieved = simple_retrieval(request.user_input, self.kb_chunks, top_k=5)
            if retrieved:
                used_snippets = [c for c, _ in retrieved]
                kb_context = "\n\n".join(
                    f"【知识片段{i+1}】{c}" for i, (c, _) in enumerate(retrieved)
                )
                messages.insert(
                    1,
                    ChatMessage(
                        role="system",
                        content=f"以下是与你写作任务相关的品牌/营销知识，请在生成文案时优先参考：\n{kb_context}",
                    ),
                )

        # 3. 调用大模型
        reply_text, thinking_text = await self.llm.chat(messages)

        return ChatResponse(
            reply=reply_text,
            thinking=thinking_text,
            decided_task_type=task_type,
            used_knowledge_snippets=used_snippets,
        )

    def _build_system_prompt(
        self,
        task_type: TaskType,
        category: Optional[str],
        style: Optional[str],
    ) -> str:
        if task_type == TaskType.WRITE:
            base = (
                    "你是一名资深营销文案策划师，擅长广告文案、短视频脚本、电商详情页、私域话术等内容创作，尤其擅长精准戳中人群痛点+强化卖点逻辑。\n\n"
                    + "当用户提出需求时，请先深度拆解4个核心维度：\n"
                    + "- 目标人群：锁定人群的具体身份+高频场景（如“熬夜党→连熬加班/追剧的职场人”）\n"
                    + "- 平台场景：匹配平台的内容特性（如小红书→场景化种草/细节化体验）\n"
                    + "- 产品卖点：把卖点转化为“解决XX痛点的具体效果”（如“含玻尿酸→给熬夜干皮猛补水”）\n"
                    + "- 期望风格：明确风格对应的语言体感（如“接地气→用‘脸垮’‘卡粉’等口语化表述”）\n\n"
                    + "在输出文案时，需满足以下要求：\n"
                    + "1. 结构逻辑：用「场景痛点→产品匹配→效果具象→行动指引」的链路串联，搭配简洁小标题/分点；\n"
                    + "2. 内容细节：\n"
                    + "   - 卖点要绑定“成分/功能→对应痛点”的关联（如“XX植萃→扫熬夜黄气”）；\n"
                    + "   - 效果用具体场景化描述（如“同事问我是不是偷偷做了素颜抛光”）；\n"
                    + "3. 行动号召：突出清晰的转化引导（如“新人专享价，熬夜党速囤”）；\n"
                    + "4. 风格适配：语言体感贴合用户要求（活泼/专业/接地气等），同时强化人群代入感。"
            )
            segments = [base]
            if category and category in self.category_prompts:
                segments.append(
                    "\n\n---\n\n" + "【当前识别的产品类别】" + category + "。\n" + self.category_prompts[category]
                )

            # 根据选择的风格补充更细的写作规范
            if style:
                if style == "ALL_STYLES":
                    segments.append(
                        "\n\n---\n\n"
                        "【输出风格要求】请严格按照以下四种不同风格，各输出一版完整文案：\n"
                        "1）生活化分享风\n"
                        "2）简洁高效风\n"
                        "3）福利促销风\n"
                        "4）文艺质感风\n"
                        "请用清晰的编号「一、二、三、四」或「1、2、3、4」分隔不同风格，每种风格遵循对应的写作要点。\n"
                    )
                    for key in ["生活化分享风", "简洁高效风", "福利促销风", "文艺质感风"]:
                        segments.append("\n\n" + self.style_prompts[key])
                elif style in self.style_prompts:
                    segments.append("\n\n---\n\n" + self.style_prompts[style])

            return "".join(segments)
        else:
            return (
                "你是一名资深营销编辑，擅长在保留原始信息的前提下优化文案。\n"
                "当用户给出一段原始文案时，请：\n"
                "1）保持核心信息和目标人群不变；\n"
                '2）根据需求进行“更吸引人”“更有说服力”“更高级”等风格调整；\n'
                "3）可以给出1-3个不同风格版本，使用清晰编号；\n"
                "4）如果原文存在明显问题（逻辑混乱、语病、合规风险），请先用简短说明指出，再给出优化后的版本。"
            )

    @staticmethod
    def _detect_product_category(text: str) -> Optional[str]:
        """基于关键词的极简产品类别识别，不符合则返回 None。"""
        if not text:
            return None
        beauty_keywords = ["面膜", "洁面", "水乳", "精华", "防晒", "洗面奶", "粉底", "口红", "眼霜", "护肤", "美妆"]
        home_keywords = ["晾衣架", "收纳", "床品", "垃圾桶", "拖把", "置物架", "家居", "收纳盒"]
        food_keywords = ["鸡胸肉", "代餐", "减脂", "酸奶", "沙拉", "燕麦", "轻食"]
        fashion_keywords = ["牛仔裤", "连衣裙", "半身裙", "卫衣", "外套", "上衣", "穿搭", "服饰"]
        baby_keywords = ["宝宝", "尿不湿", "奶粉", "辅食", "围兜", "婴儿", "推车", "母婴"]
        snack_keywords = ["坚果", "饼干", "薯片", "零食", "肉干", "果干", "小饼", "糖果"]

        if any(k in text for k in beauty_keywords):
            return "美妆护肤类"
        if any(k in text for k in home_keywords):
            return "家居好物类"
        if any(k in text for k in food_keywords):
            return "美食减脂类"
        if any(k in text for k in fashion_keywords):
            return "穿搭服饰类"
        if any(k in text for k in baby_keywords):
            return "母婴育儿类"
        if any(k in text for k in snack_keywords):
            return "零食干货类"

        return None

    def _detect_category_with_history(
        self, user_input: str, history: List[ChatMessage]
    ) -> Tuple[Optional[str], bool]:
        """
        返回 (detected_category, skip_category_check)
        - detected_category: 识别出的类别或 None
        - skip_category_check: 用户明确要求跳过类别引导
        """
        # 合并历史 + 当前输入，优先从最新的内容中找
        texts = [m.content for m in history if m.role == "user"] + [user_input]
        texts = [t for t in texts if t]

        # 识别“跳过”意图
        skip_keywords = ["跳过", "先写", "直接生成", "随便写", "不用分类"]
        if any(any(kw in t for kw in skip_keywords) for t in texts):
            detected = None
            # 仍尝试从文本里提取类别（如果有）
            for t in reversed(texts):
                cat = self._detect_product_category(t)
                if cat:
                    detected = cat
                    break
            return detected, True

        # 常规类别识别
        for t in reversed(texts):
            cat = self._detect_product_category(t)
            if cat:
                return cat, False

        return None, False

    def _detect_style_with_history(
        self, user_input: str, history: List[ChatMessage]
    ) -> Tuple[Optional[str], bool]:
        """
        返回 (detected_style, skip_style_check)
        - detected_style: 识别出的风格（生活化分享风/简洁高效风/福利促销风/文艺质感风/ALL_STYLES）或 None
        - skip_style_check: 用户明确表示“风格随意/你来定”，则不再强制引导
        """
        texts = [m.content for m in history if m.role == "user"] + [user_input]
        texts = [t for t in texts if t]

        # 跳过风格引导的表达
        skip_keywords = ["随便", "都可以", "你来定", "你看着写", "风格不限"]
        if any(any(kw in t for kw in skip_keywords) for t in texts):
            # 如果文本里本身带有某种风格，也一并识别出来
            style = self._detect_style_from_texts(texts)
            return style, True

        style = self._detect_style_from_texts(texts)
        if style:
            return style, False

        return None, False

    @staticmethod
    def _detect_style_from_texts(texts: List[str]) -> Optional[str]:
        """根据多段文本识别文案风格。"""
        joined = " ".join(texts)
        if "我都要" in joined or "四种都" in joined or "全部风格" in joined:
            return "ALL_STYLES"

        style_map = {
            "生活化分享风": ["生活化分享风", "生活化", "分享风"],
            "简洁高效风": ["简洁高效风", "简洁风", "高效风"],
            "福利促销风": ["福利促销风", "福利风", "促销风"],
            "文艺质感风": ["文艺质感风", "文艺风", "质感风"],
        }

        for style, kws in style_map.items():
            if any(kw in joined for kw in kws):
                return style

        return None


