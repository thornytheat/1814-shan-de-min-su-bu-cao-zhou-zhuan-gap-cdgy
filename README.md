# 山地民宿布草周转缺口

周转按退房、送回与夜间到店编组。潮湿包不纳入可调拨库存。 工作台面向民宿集群客房主管，处理布草送洗周转单和安排院间调拨。

```sh
docker compose up --build -d
docker compose exec -T app pytest -q
```

工作台 `http://localhost:18213`。按分区筛选，点选记录可展开四项实测、修订链和模型的局部响应。重算容量后导出对账 CSV，签发回执留存在本地数据卷。接口说明位于 `/docs`。

```sh
docker compose exec -T app python -m linenround.cli evidence
docker compose exec -T app python -m linenround.cli compare --capacity 0
docker compose down
```

[使用手册](docs/OPERATIONS.md) · [字段和算法](docs/SPEC.md) · [模块和陷阱](docs/DEPTH.md)
