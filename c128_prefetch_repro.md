# 用 curl 检查 C128 重叠预取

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

当前分支的[重叠预取回归用例](test/registered/unit/mem_cache/test_dsv4_hicache_l3.py) `TestC128Storage.test_commit_overlapping_prefetch_releases_only_duplicate_page` 固定了提交顺序，同时检查归还的槽位和回载页序。
