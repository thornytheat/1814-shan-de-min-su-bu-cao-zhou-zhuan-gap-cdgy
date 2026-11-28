# 深度登记 · AI/ML

## 功能模块

| 模块 ID | 职责 | 算法与约束 | 核心实现 | 独立测试 |
| --- | --- | --- | --- | --- |
| M1 | linen_note · 单据规范校验、同版冲突隔离和来源对账 | 布草送洗周转单 | `src/linenround/linen_note/service.py` | `tests/test_linen_note.py` |
| M2 | room_status · 按收件与标签成熟时点分别回放三套时间窗 | 布草送洗周转单 | `src/linenround/room_status/service.py` | `tests/test_room_status.py` |
| M3 | stay_signals · 按工艺派生指标、锁定训练窗口尺度和异常边界 | 布草送洗周转单 | `src/linenround/stay_signals/service.py` | `tests/test_stay_signals.py` |
| M4 | laundry_poisson · 训练主模型、逐单推断并留存可追溯参数 | 布草送洗周转单 | `src/linenround/laundry_poisson/service.py` | `tests/test_laundry_poisson.py` |
| M5 | guest_replay · 使用独立校准与留出窗，报告区间覆盖和历史基线 | 布草送洗周转单 | `src/linenround/guest_replay/service.py` | `tests/test_guest_replay.py` |
| M6 | resort_mix · 按历史分桶和工位构成报告分布变化 | 布草送洗周转单 | `src/linenround/resort_mix/service.py` | `tests/test_resort_mix.py` |
| M7 | linen_transfer · 按多条状态约束和可用容量形成处置单 | 布草送洗周转单 | `src/linenround/linen_transfer/service.py` | `tests/test_linen_transfer.py` |
| M8 | housekeeping_sheet · 原子签发、并发拦截和 CSV 守恒导出 | 布草送洗周转单 | `src/linenround/housekeeping_sheet/service.py` | `tests/test_housekeeping_sheet.py` |

## 陷阱登记

| TRAP | 输入情况 | 设计 | 实现 | 测试锚点 |
| --- | --- | --- | --- | --- |
| TRAP-14 | 同修订版本冲突 | 显式边界验证与可定位回执 | `src/linenround/linen_note/service.py` | `tests/test_linen_note.py::test_revision_collision_quarantines_both` |
| TRAP-19 | 异常证据优先于容量条件 | 显式边界验证与可定位回执 | `src/linenround/linen_transfer/service.py` | `tests/test_linen_transfer.py::test_rule_order_is_explicit_when_failures_overlap` |
| TRAP-23 | 迟到记录只有收件后才可见 | 显式边界验证与可定位回执 | `src/linenround/room_status/service.py` | `tests/test_room_status.py::test_event_and_receipt_must_both_be_visible` |
| TRAP-24 | 分配总量与剩余容量守恒 | 显式边界验证与可定位回执 | `src/linenround/linen_transfer/service.py` | `tests/test_linen_transfer.py::test_default_reservation_reconciles` |
| TRAP-32 | 恒定观测列稳健缩放 | 显式边界验证与可定位回执 | `src/linenround/stay_signals/service.py` | `tests/test_stay_signals.py::test_zero_spread_is_well_defined` |
| TRAP-42 | 未来修订隔离 | 显式边界验证与可定位回执 | `src/linenround/room_status/service.py` | `tests/test_room_status.py::test_future_correction_cannot_reach_training` |
| TRAP-43 | 空正例平均精确率 | 显式边界验证与可定位回执 | `src/linenround/guest_replay/service.py` | `tests/test_guest_replay.py::test_class_prior_never_explodes` |
| TRAP-44 | 分布外警戒转人工 | 显式边界验证与可定位回执 | `src/linenround/stay_signals/service.py` | `tests/test_stay_signals.py::test_ood_can_veto_a_high_point_forecast` |
| TRAP-53 | 逐笔与批量推断一致 | 显式边界验证与可定位回执 | `src/linenround/laundry_poisson/service.py` | `tests/test_laundry_poisson.py::test_batch_and_singleton_agree` |
| TRAP-54 | 上游变化更新预览指纹 | 显式边界验证与可定位回执 | `src/linenround/housekeeping_sheet/service.py` | `tests/test_housekeeping_sheet.py::test_changed_input_rejects_old_preview` |

## 对账与不变量规则

- 布草可调拨套数 = 已预留量 + 剩余量。
- 预览绑定输入数据、建模结果和容量参数。签发凭当前版本比较并返回可回放快照。
- 原始交付数量等于接收笔数和隔离笔数之和。
