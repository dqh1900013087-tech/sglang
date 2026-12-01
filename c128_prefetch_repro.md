# 用 curl 检查 C128 重叠预取、节点分裂和缓存淘汰

适用于已启动的 DeepSeek V4 NPU 服务，使用 Unified Radix Cache、HiCache 和 L3 存储。这个问题发生在两个请求的 L3 预取范围部分重叠、较短前缀先挂到树上、较长前缀随后提交时。`/generate` 可以提交请求；预取从哪个树节点开始、按什么顺序完成，由服务端调度。判断某次测试有没有走到这条路径，需要把响应和同一请求的服务端日志对起来。

## 用 curl 回放一条前缀缓存测试请求

在 Linux 终端运行。把 `request.json` 换成你现有压测里**单条** `/generate` 请求的 JSON 文件，保留原来的 `text` 或 `input_ids`，以及使用的缓存命名空间。优先选之前已经写入 L3 的测试前缀。用一句全新的短文本通常只会测到普通推理。

```bash
set -o pipefail
url=http://127.0.0.1:30000
body=./request.json
rid="c128-check-$(date +%s)-$$"
reply=$(mktemp)

python3 - "$body" "$rid" <<'PY' | curl -fsS "$url/generate" \
  -H 'Content-Type: application/json' --data-binary @- -o "$reply"
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    req = json.load(f)
req.update(rid=sys.argv[2], stream=False)
print(json.dumps(req))
PY
```

查看请求 ID 和命中来源。后面查日志时使用这次响应的 `id`。

```bash
python3 - "$reply" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    meta = json.load(f)["meta_info"]
for key in ("id", "prompt_tokens", "cached_tokens", "cached_tokens_details"):
    print(key, meta.get(key))
PY
```

`cached_tokens_details.storage > 0` 表示这次请求实际使用了 L3 回载的 token。单看 `cached_tokens` 会把设备和 host 命中也算进去。若 `storage` 缺失或为 0，单凭响应无法判断预取是否尝试过、随后又被丢弃。

## 从服务端日志判断是否发生重叠

在产生日志的 **prefill 实例**上查找本次请求。将文件名换成实际的 scheduler 日志；若换了终端，将 `rid` 设为上一步响应的 `id`。

```bash
log=/path/to/sglang.log
grep -F "req=$rid " "$log" | grep -F 'HiCache prefetch'
```

看 `HiCache prefetch success` 这一行。以下是字段的读法，数字仅作示例。

| 日志 | 含义 |
|---|---|
| `completed=4096 matched=0 loaded=4096` | 从 L3 读完 4096 个 token，FULL 插入时整段都是新增的。 |
| `completed=4096 matched=2048 loaded=2048` | 读完 4096 个 token，提交时已有 2048 个 token 的 FULL 前缀，只新增后面的 2048 个。这是值得核对 C128 页序的一次部分重叠。 |

**重叠和重复挂页是两个判据。** 上述日志统计的是 FULL token，旧版和修复版都可能打印相同数字。C128 的确证是回载页序：若已有前缀对应 `X`，新增后缀对应 `Y`，旧提交 `bed66fd676` 在已复现的用例里给出了 `[X, X, Y]`，修复版给出了 `[X, Y]`。HTTP 响应不返回 C128 页号，因此一次 HTTP 200、生成文本差异、甚至 L3 命中，都不能单独证明重复挂页。

如果本地包含重叠预取回归用例，可以在[测试文件](test/registered/unit/mem_cache/test_dsv4_hicache_l3.py)中搜索 `test_commit_overlapping_prefetch`。该用例固定了提交顺序，同时检查归还的槽位和回载页序。

## 1. 节点分裂测试

把请求发到同一个测试用 prefill 实例或 DP worker。以下按 Full 页大小 128、C128 每页覆盖 2048 个 token 编写。先准备 A，再发三个不同的 B，分别在第一张页中间、第二张页中间和完整页边界处分叉。用 `input_ids` 控制分叉位置，避免分词结果随文本变化。

在同一个 Bash 终端运行。每个请求有 4224 个输入 token，生成 1 个 token，给末尾保留足够空间匹配完整的 4096 前缀。同一轮共用 `cache_salt`，重新执行时换一轮，避免命中上一次的 B。

```bash
set -euo pipefail
url=${url:-http://127.0.0.1:30000}
run="c128-$(date +%s)-$$"

c128_result() {
  python3 -c '
import json, sys
r = json.load(sys.stdin)
m = r["meta_info"]
if (m.get("finish_reason") or {}).get("type") == "abort":
    sys.exit(str(m["finish_reason"]))
print(m["id"], "cached=", m.get("cached_tokens"), "tiers=", m.get("cached_tokens_details"),
      "output_ids=", r.get("output_ids"))
'
}

# 参数依次为请求标签、与 A 相同的原始 token 数、后缀随机种子。
c128_request() {
  python3 - "$run" "$1" "$2" "$3" <<'PY' | curl -fsS "$url/generate" -H 'Content-Type: application/json' --data-binary @- | c128_result
import json, random, sys
salt, label, shared, seed = sys.argv[1:]
shared = int(shared)
rng = random.Random(int(seed))
ids = [300 + i % 97 for i in range(shared)]
ids += [rng.randrange(1000, 3000) for _ in range(4224 - shared)]
print(json.dumps(dict(input_ids=ids, rid=f"{salt}-{label}", cache_salt=salt,
                      stream=False, sampling_params=dict(temperature=0, max_new_tokens=1))))
PY
}

c128_request A       4224 0
c128_request A-hot   4224 0
c128_request B-1024  1025 1
c128_request B-3072  3073 2
c128_request B-4096  4097 3
c128_request A-again 4224 0
```

每个 B 多共享 1 个原始 token，是为了同时覆盖普通 key 和 EAGLE bigram key。例如 3073 个公共 token 对应 3072 个公共 bigram；普通 key 按 128 对齐后也落在 3072。先看 `A-hot` 能否复用 4096 个 token，再看每个 B **第一次**请求的结果。立即重放 B 会命中 B 自己刚生成的后缀。

| 请求 | 树上的分叉或边界 | 应验证的 C128 行为 |
|---|---|---|
| `B-1024` | 第一张页在 1024 处分叉 | 新父节点没有完整 C128 页。A 的第一页仍属于原来的 2048 节点；B 复用 A 的完整页数是 0。 |
| `B-3072` | 第二张页在 3072 处分叉 | A、B 共享结束在 2048 的第一页。3072 节点没有 C128 页；A 的第二页仍在 A 的 4096 节点。 |
| `B-4096` | 到达已有的 4096 页边界 | A、B 可以复用前两页。若其他组件也命中，综合可复用前缀可到 4096。 |
| `A-again` | 回到 A 自己的分支 | 原分支仍能命中；同一实例、同一采样配置下对照 `A-hot` 的命中来源和输出 token。 |

`cached_tokens` 是请求级统计，SWA 等组件也会影响它。要直接核实页归属，可在测试实例的 [`_split_node`](python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py) 中，等各组件执行完 `redistribute_on_node_split` 后查看 `new_node` 和 `child`。例如 3072 分叉时，检查 **C128** 的 `value`（NPU 页 ID）或 `host_value`（CPU 槽位）：新父节点应为空，原 4096 子节点仍保有分裂前的第二页。4096 处已有节点时直接复用，无须再次分裂。

要专门测 **L3 预取建出的树**，用新一轮 `run`，先只在写入实例发 A、A-hot，等 A 的备份进入 Mooncake。保留同一个 `run`，把 `url` 指向共享同一 L3、配置相同且本地缓存为空的测试实例。先执行 `c128_request A-l3 4224 0`，确认回包的 `storage` 至少覆盖要测的 4096 个 token，再依次执行三个 B。不满足这个前提时，A 可能通过本地计算建树；这一轮只能验证普通分叉。

## 2. evict 测试

沿用上面的函数，在独占测试实例上给 A 制造内存压力，然后用**完全相同的 A**检查从哪一层回载。先确认 A 在 NPU 上热命中。测试 CPU 或 L3 回载时，还需要相应层已有 A 的备份；`write_back` 可能要等设备淘汰才开始备份。如果实例开启了指标，可以同时记录设备淘汰计数。

```bash
round=${ROUND:-1}
count=${PRESSURE_REQUESTS:-16}
c128_request "evict-hot-$round" 4224 0
device_evictions() {
  curl -fsS "$url/metrics" | awk '/^sglang:evicted_tokens_total(\{| )/ {print}'
}
# 已开启 /metrics 时，取消下面两行 device_evictions 的注释，比较同一实例、同一组标签。
# device_evictions
for ((i=1; i<=count; i++)); do
  c128_request "pressure-$round-$i" 0 "$((round * 100000 + i))"
done
# device_evictions
c128_request "evict-replay-$round" 4224 0
```

默认 16 个压力请求，每个 4224 个 token。它们从第一页就与 A 不同。容量较大的实例可能还没有淘汰 A；下一轮设置 `ROUND=2`、调大 `PRESSURE_REQUESTS`，重新执行这段即可。每轮只在压力结束后回放一次，避免中途把 A 重新变热。设备淘汰计数的增量只说明该实例发生过淘汰，具体到 A 要看回放响应。

| A 回放时的 `cached_tokens_details` | 这轮覆盖到的情况 |
|---|---|
| 只有 `device > 0`，命中量与热身相同 | A 的已缓存前缀仍在设备上。这轮还没测到 A 的回载。 |
| `host > 0` | A 至少有一段从 CPU 回载到 NPU。对照热身输出，并检查该次请求是否正常完成。 |
| `storage > 0` | A 至少有一段从 L3 恢复。在独占、持续运行的同一实例上，结合压力前的热命中及预取日志，可以检查本地缓存受压后的 L3 恢复。 |
| 命中为 0 或缺少分层明细 | 这次可能走了重算；不足以确认 C128 槽位回收或 L3 恢复成功。 |

**直接验证 C128 淘汰**可以在仓库根目录运行以下 CPU 单测。第一项检查设备页从节点摘除并进入待释放列表；第二项检查按 C128 槽位数停止、跳过被锁节点，以及先回收无 C128 页的尾节点再回收父节点。HTTP 的命中统计无法给出这些组件级结论。

```bash
python3 -m pytest -q \
  test/registered/unit/mem_cache/test_dsv4_hicache_l2.py::TestC128L2Ownership::test_eviction_hooks_accept_cache_actions \
  test/registered/unit/mem_cache/test_dsv4_hicache_l3.py::TestC128HostEviction
```
