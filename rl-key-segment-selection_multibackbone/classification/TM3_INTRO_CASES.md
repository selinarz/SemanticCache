# TM3 中的缓存误命中：选定场次后，系统为什么确认了三张票？

**建议用案例 1 开篇。** 用户只选了 9:10 的场次，直接编码整段对话却复用了另一位用户的“三张票”确认。两个对话都出现了影院、片名和时间。决定能否复用的线索是，当前用户刚刚回答的是“几点看”，还没有回答“买几张”。

## 可直接用于 Introduction 的英文段落

Consider a movie-ticket assistant that has just offered three showtimes. The user replies, “The showtime at 9:10 pm would be perfect!” In a Taskmaster-3 cache replay, full-dialogue embeddings retrieved a conversation in which another user had already specified three tickets. The cache reused a response confirming that quantity, even though the current user had never supplied it. The incorrect neighbor scored 0.988 in cosine similarity, higher than a reusable neighbor whose last message was simply “9:10 pm.” Reranking with the trained keyword selector reversed their order and returned “Got it. And how many tickets?” This example illustrates how a short update to the dialogue state can determine whether a cached response is appropriate, even when much of the conversation is shared.

## 图示建议

把案例 1 画成三列。左列保留助手提供的三个场次和用户选择，突出 **9:10 pm**。中列展示全量 BGE 命中的 **three tickets**，标注信息来源是另一位用户。右列展示 Selector 返回的 **how many tickets?**。两条路径都发生了命中，可直接比较复用回答的后果。

## 案例与原始证据

> 版本说明　以下命中和分数对应修复前的分段 Selector。修复问题候选过滤和位置掩码后，用同一权重回放案例 3 的目标请求，选词从 `Is · original · from` 变为 `Mad Max · original`。尚未重跑完整缓存评测，因此下方保留旧版结果，避免把不同版本的选词和命中混用。

下表中的两个分数都计算当前请求与候选请求的余弦相似度。每列加粗该表示下得分更高的一项。两列的绝对值不能直接比较。对话只节选相关轮次，关键词保留模型的实际输出，包括重复和不相关的词。

### 1. 选定场次，人数未知

请求序号 1414，δ = 0.2。完整请求经 BGE 分词后有 204 个 Token（含特殊符号）。

> 上一轮用户　Its okay and yes please
>
> 上一轮助手　OK. I see one action movie playing at AMC Mountain 16: No Time To Die. Remaining showtimes are 4:30pm, 6:40pm and 9:10pm. Does any of those work?
>
> **当前用户　The showtime at 9:10 pm would be perfect!**

参考回答　Great. And how many tickets?

目标请求选词　`movie` · `a comedy` · `9:10pm` · `9:10 pm`

| 实际命中 | 缓存请求的最后一句 | 全文 BGE | 选词后 BGE |
|---|---|---:|---:|
| 直接检索，误命中 | 3: my mom, my dad, me | **0.9878** | 0.8217 |
| Selector 重排，正确命中 | 9:10 pm. | 0.9628 | **0.9151** |

**直接检索返回**　All right. Let me confirm that you’d like three tickets for No Time To Die at AMC Mountain 16 tonight at 9:10pm. Is that all correct?

**Selector 返回**　Got it. And how many tickets?

错误候选选词　`a ticket` · `movie` · `9:10pm` · `my dad`  
正确候选选词　`comedy` · `9:10 pm`

错误候选的用户说了“3: my mom, my dad, me”。目标用户从未提供人数。正确候选用极短的“9:10 pm.”完成了相同的场次选择。Selector 在目标中同时选到了历史场次列表中的 9:10pm 和当前回复中的 9:10 pm。正确候选的回答和参考答案措辞略有不同，都在询问票数。

<details><summary>定位原始记录（行号从 1 开始）</summary>

| 角色 | 行号 | state_id |
|---|---:|---|
| 目标 | 1414 | `taskmaster3:tm3-dlg-22b871b0-6bcd-43cb-9c31-c7a166e52714:turn_4` |
| 直接检索 | 256 | `taskmaster3:tm3-dlg-4d657b02-c9be-4947-861f-b23de0631ada:turn_5` |
| Selector | 946 | `taskmaster3:tm3-dlg-c469ce9a-f01c-4f2b-a8b2-946931e95873:turn_7` |

</details>

### 2. 同一笔购票流程，Yes 和 No 对应不同问题

请求序号 1409，δ = 0.2。完整请求经 BGE 分词后有 333 个 Token（含特殊符号）。

> 上一轮用户　Yes it is.
>
> 上一轮助手　OK. Your tickets are purchased and details for how to proceed have been sent to your email address. Can I help with anything else?
>
> **当前用户　No, thank you very much.**

参考回答　OK. Enjoy your movie!

目标请求选词　`your email address` · `No`

| 实际命中 | 缓存请求的最后一句 | 全文 BGE | 选词后 BGE |
|---|---|---:|---:|
| 直接检索，误命中 | Yes | **0.9929** | 0.5890 |
| Selector 重排，正确命中 | No thanks | 0.9747 | **0.9000** |

**直接检索返回**　OK. Your tickets are purchased and details for how to proceed have been sent to your email address. Can I help with anything else?

**Selector 返回**　OK. Enjoy your movie!

错误候选选词　`a ticket` · `these tickets` · `Yes`  
正确候选选词　`your email address` · `No thanks`

目标对话已经完成购票，No 是对“还需要其他帮助吗”的回答。错误候选的 Yes 则是在授权购买。直接复用会重复发送购票成功的通知。Selector 同时保留了历史里的 your email address 和当前的 No，正确候选包含同样的历史线索和 No thanks。这里没有证据表明系统真的重复扣款。

<details><summary>定位原始记录（行号从 1 开始）</summary>

| 角色 | 行号 | state_id |
|---|---:|---|
| 目标 | 1409 | `taskmaster3:tm3-dlg-0717348f-786f-477a-a87b-7fcade729006:turn_8` |
| 直接检索 | 258 | `taskmaster3:tm3-dlg-4d657b02-c9be-4947-861f-b23de0631ada:turn_7` |
| Selector | 950 | `taskmaster3:tm3-dlg-c469ce9a-f01c-4f2b-a8b2-946931e95873:turn_11` |

</details>

### 3. 片名藏在上一轮，当前只问是不是原版

请求序号 1744，δ = 0.18。完整请求经 BGE 分词后有 191 个 Token（含特殊符号）。

> 上一轮用户　Dang, thats really a bummer. What action films are playing in Davis, California?
>
> 上一轮助手　I see one action movie playing in Davis, California at AMC Mercado 24 called Mad Max.
>
> **当前用户　Is that the original from the 1970's?**

参考回答　The release date for this film is October 12, 1979.

目标请求选词　`Is` · `original` · `from`

| 实际命中 | 缓存请求的最后一句 | 全文 BGE | 选词后 BGE |
|---|---|---:|---:|
| 直接检索，误命中 | Well darn. What action movies are playing in Davis? | **0.9890** | 0.5102 |
| Selector 重排，正确命中 | Is that the original Mad Max from the seventies? | 0.9876 | **0.6715** |

**直接检索返回**　I see one action movie playing in Davis, California at AMC Mercado 24 called Mad Max.

**Selector 返回**　The release date for this film is October 12, 1979.

错误候选选词　`a movie` · `What action movies`  
正确候选选词　`Mad Max` · `the original Mad Max`

用户用 that 指代上一轮提到的 Mad Max。错误候选仍在问当地有什么动作片，正确候选已经转向影片版本。目标侧实际选中了 original，没有选中 Mad Max 或 1970’s。因此这个例子适合说明意图转移，不能据此宣称模型显式完成了指代消解。

<details><summary>定位原始记录（行号从 1 开始）</summary>

| 角色 | 行号 | state_id |
|---|---:|---|
| 目标 | 1744 | `taskmaster3:tm3-dlg-9dc08418-6353-4604-bc3d-6572a143056b:turn_4` |
| 直接检索 | 22 | `taskmaster3:tm3-dlg-1272880e-b5a2-4479-ab68-3fd86839d0c0:turn_3` |
| Selector | 23 | `taskmaster3:tm3-dlg-1272880e-b5a2-4479-ab68-3fd86839d0c0:turn_4` |

</details>

### 4. 七轮铺垫后，从查询场次变成选定场次

请求序号 1509，δ = 0.2。完整请求经 BGE 分词后有 266 个 Token（含特殊符号）。

> 上一轮用户　What times is that movie going to be playing?
>
> 上一轮助手　One moment.
>
> **当前用户　I would like to watch it at 9:10 pm.**

参考回答　Got it. And how many tickets?

目标请求选词　`comedy` · `9:10 pm`

| 实际命中 | 缓存请求的最后一句 | 全文 BGE | 选词后 BGE |
|---|---|---:|---:|
| 直接检索，误命中 | What are the times for that movie? | **0.9912** | 0.6517 |
| Selector 重排，正确命中 | 9:10 pm. | 0.9871 | **1.0000** |

**直接检索返回**　One moment. Remaining showtimes for No Time To Die are 4:30pm, 6:40pm and 9:10pm.

**Selector 返回**　Got it. And how many tickets?

错误候选选词　`family` · `genre` · `comedy` · `that movie`  
正确候选选词　`comedy` · `9:10 pm`

之前用户问的是放映时间，现在已经选定 9:10 pm。错误回答重新列出所有场次，正确回答进入票数询问。两个正确匹配的表示都包含 comedy，该词来自历史里的类型解释，用户偏好其实是动作片。这个例子也说明关键词选择仍会保留干扰词。

<details><summary>定位原始记录（行号从 1 开始）</summary>

| 角色 | 行号 | state_id |
|---|---:|---|
| 目标 | 1509 | `taskmaster3:tm3-dlg-e117cec3-7ee5-48bd-8c91-8abe80a4bc15:turn_7` |
| 直接检索 | 277 | `taskmaster3:tm3-dlg-8b3c2e21-dabb-4f9c-992a-faa9172d402a:turn_6` |
| Selector | 946 | `taskmaster3:tm3-dlg-c469ce9a-f01c-4f2b-a8b2-946931e95873:turn_7` |

</details>

## 如何核对与引用

- 数据来自 `/root/Multi-Turn-Semantic-Caching/tm3_all_2844_398_1960/pairwise/input/test.parquet`，共 1,960 条请求。两组日志的目标 ID 和顺序与该文件逐条一致。每例的两个候选都更早出现，且首次出现时在两组均为 miss。
- 评测根目录为 `/root/autodl-tmp/selector_eval/`。直接编码使用 `base/eval_5jj5fnnm/`，训练好的强制问题关键词 Selector 使用 `question_forced/eval_l56t6cxa/` 下的 `selector.ckpt`。这是已有的分段 Selector 评测，与新训练的 D、E 逐 Token 实验分开。
- 两边使用相同的 min observations = 3 和案例标出的 δ。分别查看 `ob3_delta0.2/decisions.jsonl` 或 `ob3_delta0.18/decisions.jsonl`。表中“实际命中”来自原始日志。直接检索为 hit=true、acceptable=false，Selector 为 hit=true、acceptable=true。可复用性优先使用已有配对标签，缺失时由 DeepSeek-V4.1-Flash-1017 判定。
- 直接检索使用 bge-base-en-v1.5 编码完整 prompt。Selector 从全文检索的 Top 30 中按选词拼接后的余弦重排，K 为 2～4，强制至少一个当前问题关键词。表中分数和选词使用已保存的权重和本地模型在 CPU 上重新计算，比较两个实际返回的候选。分数并非缓存的命中概率，也不代表两个在线缓存的全部内容完全一致。
- 这是定向挑选的定性案例。δ = 0.2 时，两边均命中的请求里有 8 条由误命中变为正确命中，反向有 6 条。δ = 0.18 时两种方向各 6 条。同一请求可能跨配置出现，不能把两组相加。论文中的整体收益应单独报告全测试集结果。

