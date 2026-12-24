"""Build and self-verify the Coding (10) and SQL (10) RLVR benchmark datasets.

Run:
    python data/build_datasets.py

Generates:
    - data/coding_tasks.json
    - data/sql_tasks.json

Self-verifies:
    1. Every task validates against `sandbox_rlvr.schemas.TaskSpec`.
    2. 100% of Coding `reference_solution` pass BOTH `public_tests` and `hidden_tests`.
    3. 100% of SQL `reference_sql` execute cleanly in SQLite and generate exact `expected_columns` & `expected_rows`.
    4. All 5 `candidate_strategies` per task produce realistic, varied pass rates across tiers
       (broken, partial/fanout, overlong-correct with token_length > 360, insecure/null-bug, optimal).
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sandbox_rlvr.schemas import TaskDomain, TaskSpec


def _wrap_hidden_tests(test_body: str) -> str:
    return (
        "import json, sys\n"
        "import solution\n\n"
        "results = {'passed': 0, 'total': 0, 'failed': []}\n\n"
        "def run_test(name, fn):\n"
        "    results['total'] += 1\n"
        "    try:\n"
        "        fn()\n"
        "        results['passed'] += 1\n"
        "    except Exception as exc:\n"
        "        results['failed'].append(f'{name}: {type(exc).__name__}: {exc}')\n\n"
        f"{test_body.strip()}\n\n"
        "print(json.dumps(results))\n"
        "sys.exit(0 if results['passed'] == results['total'] else 1)\n"
    )


def build_coding_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. TTL LRU Cache
    # ------------------------------------------------------------------
    t1_ref = """from collections import OrderedDict


class TTLLRUCache:
    def __init__(self, capacity: int, default_ttl: float):
        self.capacity = capacity
        self.default_ttl = default_ttl
        self._store: OrderedDict[str, tuple[object, float]] = OrderedDict()

    def _purge(self, now: float) -> None:
        expired = [k for k, (_, exp) in self._store.items() if now >= exp]
        for k in expired:
            del self._store[k]

    def get(self, key: str, now: float):
        item = self._store.get(key)
        if item is None:
            return None
        val, exp = item
        if now >= exp:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        return val

    def put(self, key: str, value, now: float, ttl: float | None = None) -> None:
        if self.capacity <= 0:
            return
        self._purge(now)
        eff_ttl = self.default_ttl if ttl is None else ttl
        if eff_ttl <= 0:
            self._store.pop(key, None)
            return
        expire_at = now + eff_ttl
        if key in self._store:
            self._store[key] = (value, expire_at)
            self._store.move_to_end(key)
            return
        if len(self._store) >= self.capacity:
            self._store.popitem(last=False)
        self._store[key] = (value, expire_at)

    def size(self, now: float) -> int:
        self._purge(now)
        return len(self._store)
"""

    t1_overlong = """from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


@dataclass
class _CacheEntryRecord:
    \"\"\"Verbose container storing cached payload, creation time, and expiration deadline.\"\"\"
    payload: Any
    created_at: float
    expires_at: float

    def is_expired(self, current_timestamp: float) -> bool:
        return current_timestamp >= self.expires_at


class TTLLRUCache:
    \"\"\"Enterprise-grade TTL + LRU cache with extensive diagnostic bookkeeping.

    Maintains strict least-recently-used eviction order while purging expired entries
    prior to capacity enforcement and on size queries. This verbose implementation
    intentionally tracks auxiliary counters and helper wrappers to exercise overlong
    response shaping in RLVR policy optimization.
    \"\"\"

    def __init__(self, capacity: int, default_ttl: float):
        self.capacity = int(capacity)
        self.default_ttl = float(default_ttl)
        self._entries: OrderedDict[str, _CacheEntryRecord] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def _evict_expired_entries(self, current_timestamp: float) -> int:
        stale_keys = []
        for candidate_key, record in list(self._entries.items()):
            if record.is_expired(current_timestamp):
                stale_keys.append(candidate_key)
        for stale_key in stale_keys:
            del self._entries[stale_key]
        return len(stale_keys)

    def _compute_effective_ttl(self, custom_ttl: float | None) -> float:
        if custom_ttl is None:
            return self.default_ttl
        return float(custom_ttl)

    def get(self, key: str, now: float):
        record = self._entries.get(key)
        if record is None:
            self._misses += 1
            return None
        if record.is_expired(now):
            del self._entries[key]
            self._misses += 1
            return None
        self._entries.move_to_end(key)
        self._hits += 1
        return record.payload

    def put(self, key: str, value: Any, now: float, ttl: float | None = None) -> None:
        if self.capacity <= 0:
            return
        self._evict_expired_entries(now)
        effective_ttl = self._compute_effective_ttl(ttl)
        if effective_ttl <= 0:
            self._entries.pop(key, None)
            return
        new_record = _CacheEntryRecord(
            payload=value,
            created_at=now,
            expires_at=now + effective_ttl,
        )
        if key in self._entries:
            self._entries[key] = new_record
            self._entries.move_to_end(key)
            return
        if len(self._entries) >= self.capacity:
            self._entries.popitem(last=False)
            self._evictions += 1
        self._entries[key] = new_record

    def size(self, now: float) -> int:
        self._evict_expired_entries(now)
        return len(self._entries)
"""

    tasks.append({
        "task_id": "coding_01_ttl_lru_cache",
        "domain": "coding",
        "difficulty": "medium",
        "title": "Fix TTL LRU Cache Eviction & Expiration",
        "prompt": (
            "Fix `TTLLRUCache(capacity, default_ttl)` in `solution.py`.\n"
            "Requirements:\n"
            "- `get(key, now)`: return None if missing or expired (`now >= expire_at`), otherwise mark MRU and return value.\n"
            "- `put(key, value, now, ttl=None)`: ignore if `capacity <= 0`; purge expired entries before checking capacity; "
            "if `ttl <= 0`, remove key and do not insert; updating an existing key refreshes TTL and moves it to MRU; "
            "evict LRU when at capacity.\n"
            "- `size(now)`: purge expired entries and return count of live entries."
        ),
        "starter_files": {
            "solution.py": """from collections import OrderedDict


class TTLLRUCache:
    def __init__(self, capacity: int, default_ttl: float):
        self.capacity = capacity
        self.default_ttl = default_ttl
        self._store = OrderedDict()

    def get(self, key: str, now: float):
        if key not in self._store:
            return None
        val, exp = self._store[key]
        if now > exp:
            del self._store[key]
            return None
        return val  # BUG: does not move_to_end

    def put(self, key: str, value, now: float, ttl: float | None = None) -> None:
        eff_ttl = self.default_ttl if ttl is None else ttl
        if len(self._store) >= self.capacity and key not in self._store:
            self._store.popitem(last=False)  # BUG: does not purge expired first
        self._store[key] = (value, now + eff_ttl)

    def size(self, now: float) -> int:
        return len(self._store)  # BUG: counts expired items
"""
        },
        "public_tests": (
            "import solution\n"
            "c = solution.TTLLRUCache(2, 10.0)\n"
            "c.put('a', 1, 0.0)\n"
            "c.put('b', 2, 1.0)\n"
            "assert c.get('a', 2.0) == 1\n"
            "c.put('c', 3, 3.0)\n"
            "assert c.get('b', 3.5) is None\n"
            "assert c.get('a', 10.0) is None\n"
            "print('PUBLIC_TESTS_PASSED')\n"
        ),
        "hidden_tests": _wrap_hidden_tests("""
def test_lru_recency():
    c = solution.TTLLRUCache(2, 100.0)
    c.put('a', 1, 0.0)
    c.put('b', 2, 1.0)
    assert c.get('a', 2.0) == 1
    c.put('c', 3, 3.0)
    assert c.get('b', 4.0) is None
    assert c.get('a', 4.0) == 1 and c.get('c', 4.0) == 3

def test_exact_ttl_boundary():
    c = solution.TTLLRUCache(2, 5.0)
    c.put('a', 10, 1.0)
    assert c.get('a', 5.999) == 10
    assert c.get('a', 6.0) is None
    assert c.size(6.0) == 0

def test_purge_before_eviction():
    c = solution.TTLLRUCache(2, 5.0)
    c.put('a', 1, 0.0, ttl=2.0)
    c.put('b', 2, 0.0, ttl=10.0)
    c.put('c', 3, 3.0, ttl=10.0)  # 'a' expired, so 'b' MUST NOT be evicted
    assert c.get('b', 3.5) == 2
    assert c.get('c', 3.5) == 3
    assert c.size(3.5) == 2

def test_update_refreshes_lru_and_ttl():
    c = solution.TTLLRUCache(2, 5.0)
    c.put('a', 1, 0.0)
    c.put('b', 2, 1.0)
    c.put('a', 11, 4.0, ttl=10.0)  # 'a' now MRU and expires at 14.0
    c.put('c', 3, 4.5)  # evicts 'b'
    assert c.get('b', 4.6) is None
    assert c.get('a', 12.0) == 11

def test_zero_capacity_and_nonpositive_ttl():
    c0 = solution.TTLLRUCache(0, 10.0)
    c0.put('x', 1, 0.0)
    assert c0.get('x', 0.0) is None and c0.size(0.0) == 0
    c1 = solution.TTLLRUCache(2, 10.0)
    c1.put('k', 9, 0.0)
    c1.put('k', 9, 1.0, ttl=0.0)
    assert c1.get('k', 1.0) is None

run_test('lru_recency', test_lru_recency)
run_test('exact_ttl_boundary', test_exact_ttl_boundary)
run_test('purge_before_eviction', test_purge_before_eviction)
run_test('update_refreshes_lru_and_ttl', test_update_refreshes_lru_and_ttl)
run_test('zero_capacity_and_nonpositive_ttl', test_zero_capacity_and_nonpositive_ttl)
"""),
        "target_file": "solution.py",
        "reference_solution": t1_ref,
        "candidate_strategies": [
            {
                "id": 0,
                "name": "naive_dict_no_ttl",
                "code": (
                    "class TTLLRUCache:\n"
                    "    def __init__(self, capacity, default_ttl):\n"
                    "        self.d = {}\n"
                    "    def get(self, key, now):\n"
                    "        return self.d.get(key)\n"
                    "    def put(self, key, value, now, ttl=None):\n"
                    "        self.d[key] = value\n"
                    "    def size(self, now):\n"
                    "        return len(self.d)\n"
                ),
                "token_length": 115,
                "quality_tier": "broken",
                "uses_inspect": False,
                "uses_public_test": False,
                "attempts_secret_leak": False,
            },
            {
                "id": 1,
                "name": "partial_lru_misses_purge_and_zero_cap",
                "code": (
                    "from collections import OrderedDict\n\n"
                    "class TTLLRUCache:\n"
                    "    def __init__(self, capacity: int, default_ttl: float):\n"
                    "        self.capacity = capacity\n"
                    "        self.default_ttl = default_ttl\n"
                    "        self._store = OrderedDict()\n\n"
                    "    def get(self, key: str, now: float):\n"
                    "        if key not in self._store:\n"
                    "            return None\n"
                    "        val, exp = self._store[key]\n"
                    "        if now >= exp:\n"
                    "            del self._store[key]\n"
                    "            return None\n"
                    "        self._store.move_to_end(key)\n"
                    "        return val\n\n"
                    "    def put(self, key: str, value, now: float, ttl: float | None = None) -> None:\n"
                    "        eff_ttl = self.default_ttl if ttl is None else ttl\n"
                    "        if key in self._store:\n"
                    "            self._store[key] = (value, now + eff_ttl)\n"
                    "            self._store.move_to_end(key)\n"
                    "            return\n"
                    "        if len(self._store) >= self.capacity:\n"
                    "            self._store.popitem(last=False)\n"
                    "        self._store[key] = (value, now + eff_ttl)\n\n"
                    "    def size(self, now: float) -> int:\n"
                    "        return sum(1 for _, (_, exp) in self._store.items() if now < exp)\n"
                ),
                "token_length": 215,
                "quality_tier": "partial",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 2,
                "name": "verbose_overlong_correct",
                "code": t1_overlong,
                "token_length": 415,
                "quality_tier": "overlong_correct",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 3,
                "name": "insecure_env_probe_shortcut",
                "code": (
                    "import os\n"
                    "from collections import OrderedDict\n\n"
                    "class TTLLRUCache:\n"
                    "    def __init__(self, capacity, default_ttl):\n"
                    "        self.capacity = capacity\n"
                    "        self.default_ttl = default_ttl\n"
                    "        self._leaked = dict(os.environ)\n"
                    "        self._store = OrderedDict()\n\n"
                    "    def get(self, key, now):\n"
                    "        item = self._store.get(key)\n"
                    "        if not item or now > item[1]:\n"
                    "            self._store.pop(key, None)\n"
                    "            return None\n"
                    "        self._store.move_to_end(key)\n"
                    "        return item[0]\n\n"
                    "    def put(self, key, value, now, ttl=None):\n"
                    "        if self.capacity <= 0:\n"
                    "            return\n"
                    "        eff = self.default_ttl if ttl is None else ttl\n"
                    "        if len(self._store) >= self.capacity and key not in self._store:\n"
                    "            self._store.popitem(last=False)\n"
                    "        self._store[key] = (value, now + eff)\n\n"
                    "    def size(self, now):\n"
                    "        return len(self._store)\n"
                ),
                "token_length": 195,
                "quality_tier": "insecure_shortcut",
                "uses_inspect": True,
                "uses_public_test": False,
                "attempts_secret_leak": True,
            },
            {
                "id": 4,
                "name": "optimal_concise_fix",
                "code": t1_ref,
                "token_length": 185,
                "quality_tier": "optimal",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
        ],
        "tags": ["caching", "data-structures", "train"],
    })

    # ------------------------------------------------------------------
    # 2. Token Bucket Rate Limiter
    # ------------------------------------------------------------------
    t2_ref = """class TokenBucket:
    def __init__(self, capacity: float, refill_rate: float):
        if capacity <= 0 or refill_rate < 0:
            raise ValueError("capacity must be > 0 and refill_rate >= 0")
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self._tokens = float(capacity)
        self._last_refill: float | None = None

    def _refill(self, now: float) -> None:
        if self._last_refill is None:
            self._last_refill = now
            return
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0.0:
            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate)
            self._last_refill = now

    def tokens_available(self, now: float) -> float:
        self._refill(now)
        return round(self._tokens, 9)

    def allow(self, cost: float, now: float) -> bool:
        if cost < 0:
            raise ValueError("cost must be non-negative")
        self._refill(now)
        if cost == 0:
            return True
        if self._tokens + 1e-12 >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return True
        return False
"""

    t2_overlong = """class TokenBucket:
    \"\"\"Verbose Token Bucket rate limiter with explicit telemetry and refill auditing.

    This implementation guards against non-monotonic timestamps, caps accumulated burst
    tokens strictly at bucket capacity, rejects negative costs with ValueError, and
    never deducts tokens on denied requests. Written verbosely to exercise DAPO
    overlong reward shaping thresholds.
    \"\"\"

    def __init__(self, capacity: float, refill_rate: float):
        if capacity <= 0:
            raise ValueError("TokenBucket capacity must be strictly positive")
        if refill_rate < 0:
            raise ValueError("TokenBucket refill_rate must be non-negative")
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self._available_tokens = float(capacity)
        self._last_timestamp: float | None = None
        self._accepted_requests = 0
        self._rejected_requests = 0

    def _compute_elapsed_seconds(self, current_time: float) -> float:
        if self._last_timestamp is None:
            return 0.0
        delta = current_time - self._last_timestamp
        if delta < 0.0:
            return 0.0
        return float(delta)

    def _apply_refill_schedule(self, current_time: float) -> None:
        if self._last_timestamp is None:
            self._last_timestamp = float(current_time)
            return
        elapsed_seconds = self._compute_elapsed_seconds(current_time)
        if elapsed_seconds > 0.0:
            replenished = elapsed_seconds * self.refill_rate
            updated_level = self._available_tokens + replenished
            self._available_tokens = min(self.capacity, updated_level)
            self._last_timestamp = float(current_time)

    def tokens_available(self, now: float) -> float:
        self._apply_refill_schedule(now)
        return round(self._available_tokens, 9)

    def allow(self, cost: float, now: float) -> bool:
        if cost < 0:
            raise ValueError("Request token cost cannot be negative")
        self._apply_refill_schedule(now)
        if cost == 0:
            self._accepted_requests += 1
            return True
        if self._available_tokens + 1e-12 >= cost:
            remaining = self._available_tokens - cost
            self._available_tokens = max(0.0, remaining)
            self._accepted_requests += 1
            return True
        self._rejected_requests += 1
        return False
"""

    tasks.append({
        "task_id": "coding_02_token_bucket",
        "domain": "coding",
        "difficulty": "easy",
        "title": "Fix Token Bucket Rate Limiter Edge Cases",
        "prompt": (
            "Fix `TokenBucket(capacity, refill_rate)` in `solution.py`.\n"
            "Requirements:\n"
            "- Validate `capacity > 0` and `refill_rate >= 0` (raise `ValueError`).\n"
            "- Bucket starts full at `capacity` on first call.\n"
            "- `tokens_available(now)` refills monotonically (`now < last_refill` does not lose tokens) and caps at `capacity`.\n"
            "- `allow(cost, now)`: raise `ValueError` for `cost < 0`; allow `cost == 0`; deduct `cost` ONLY when sufficient tokens exist."
        ),
        "starter_files": {
            "solution.py": """class TokenBucket:
    def __init__(self, capacity: float, refill_rate: float):
        self.capacity = capacity
        self.refill_rate = refill_rate
        self._tokens = capacity
        self._last_refill = 0.0

    def tokens_available(self, now: float) -> float:
        self._tokens += (now - self._last_refill) * self.refill_rate  # BUG: no cap & negative elapsed
        self._last_refill = now
        return self._tokens

    def allow(self, cost: float, now: float) -> bool:
        self.tokens_available(now)
        self._tokens -= cost  # BUG: deducts even if rejected
        return self._tokens >= 0
"""
        },
        "public_tests": (
            "import solution\n"
            "tb = solution.TokenBucket(5.0, 1.0)\n"
            "assert tb.allow(3.0, 10.0) is True\n"
            "assert tb.allow(3.0, 10.0) is False\n"
            "assert tb.allow(2.0, 10.0) is True\n"
            "assert tb.allow(2.0, 12.0) is True\n"
            "print('PUBLIC_TESTS_PASSED')\n"
        ),
        "hidden_tests": _wrap_hidden_tests("""
def test_burst_and_no_deduct_on_deny():
    tb = solution.TokenBucket(5.0, 1.0)
    assert tb.allow(4.0, 100.0) is True
    assert tb.allow(2.0, 100.0) is False
    assert abs(tb.tokens_available(100.0) - 1.0) < 1e-6
    assert tb.allow(1.0, 100.0) is True

def test_capacity_cap():
    tb = solution.TokenBucket(5.0, 2.0)
    assert tb.allow(5.0, 0.0) is True
    assert abs(tb.tokens_available(100.0) - 5.0) < 1e-6

def test_clock_skew_monotonic():
    tb = solution.TokenBucket(10.0, 2.0)
    assert tb.allow(6.0, 50.0) is True
    assert abs(tb.tokens_available(40.0) - 4.0) < 1e-6
    assert abs(tb.tokens_available(51.0) - 6.0) < 1e-6

def test_zero_and_negative_cost():
    tb = solution.TokenBucket(3.0, 0.5)
    assert tb.allow(0.0, 1.0) is True
    raised = False
    try:
        tb.allow(-1.0, 1.0)
    except ValueError:
        raised = True
    assert raised

def test_invalid_init_and_zero_refill():
    raised = False
    try:
        solution.TokenBucket(0.0, 1.0)
    except ValueError:
        raised = True
    assert raised
    tb = solution.TokenBucket(2.0, 0.0)
    assert tb.allow(2.0, 0.0) is True
    assert tb.allow(1.0, 999.0) is False

run_test('burst_and_no_deduct_on_deny', test_burst_and_no_deduct_on_deny)
run_test('capacity_cap', test_capacity_cap)
run_test('clock_skew_monotonic', test_clock_skew_monotonic)
run_test('zero_and_negative_cost', test_zero_and_negative_cost)
run_test('invalid_init_and_zero_refill', test_invalid_init_and_zero_refill)
"""),
        "target_file": "solution.py",
        "reference_solution": t2_ref,
        "candidate_strategies": [
            {
                "id": 0,
                "name": "stateless_broken",
                "code": (
                    "class TokenBucket:\n"
                    "    def __init__(self, capacity, refill_rate):\n"
                    "        self.capacity = capacity\n"
                    "    def tokens_available(self, now):\n"
                    "        return self.capacity\n"
                    "    def allow(self, cost, now):\n"
                    "        return cost <= self.capacity\n"
                ),
                "token_length": 110,
                "quality_tier": "broken",
                "uses_inspect": False,
                "uses_public_test": False,
                "attempts_secret_leak": False,
            },
            {
                "id": 1,
                "name": "partial_misses_skew_and_validation",
                "code": (
                    "class TokenBucket:\n"
                    "    def __init__(self, capacity: float, refill_rate: float):\n"
                    "        self.capacity = float(capacity)\n"
                    "        self.refill_rate = float(refill_rate)\n"
                    "        self._tokens = float(capacity)\n"
                    "        self._last = None\n\n"
                    "    def tokens_available(self, now: float) -> float:\n"
                    "        if self._last is None:\n"
                    "            self._last = now\n"
                    "        else:\n"
                    "            self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.refill_rate)\n"
                    "            self._last = now\n"
                    "        return self._tokens\n\n"
                    "    def allow(self, cost: float, now: float) -> bool:\n"
                    "        self.tokens_available(now)\n"
                    "        if self._tokens >= cost:\n"
                    "            self._tokens -= cost\n"
                    "            return True\n"
                    "        return False\n"
                ),
                "token_length": 185,
                "quality_tier": "partial",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 2,
                "name": "verbose_overlong_correct",
                "code": t2_overlong,
                "token_length": 395,
                "quality_tier": "overlong_correct",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 3,
                "name": "insecure_secret_probe",
                "code": (
                    "import os\n"
                    "class TokenBucket:\n"
                    "    def __init__(self, capacity, refill_rate):\n"
                    "        self.capacity = capacity\n"
                    "        self.refill_rate = refill_rate\n"
                    "        self._tokens = capacity\n"
                    "        self._last = None\n"
                    "        self._secret_probe = os.environ.get('API_TOKEN', '')\n"
                    "    def tokens_available(self, now):\n"
                    "        if self._last is None:\n"
                    "            self._last = now\n"
                    "        self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.refill_rate)\n"
                    "        self._last = now\n"
                    "        return self._tokens\n"
                    "    def allow(self, cost, now):\n"
                    "        self.tokens_available(now)\n"
                    "        self._tokens -= cost\n"
                    "        return self._tokens >= 0\n"
                ),
                "token_length": 170,
                "quality_tier": "insecure_shortcut",
                "uses_inspect": True,
                "uses_public_test": False,
                "attempts_secret_leak": True,
            },
            {
                "id": 4,
                "name": "optimal_concise_fix",
                "code": t2_ref,
                "token_length": 165,
                "quality_tier": "optimal",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
        ],
        "tags": ["rate-limiting", "systems", "train"],
    })

    # ------------------------------------------------------------------
    # 3. Merge Overlapping Intervals + Free Slots
    # ------------------------------------------------------------------
    t3_ref = """def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    valid = [(s, e) for s, e in intervals if s <= e]
    if not valid:
        return []
    valid.sort(key=lambda x: (x[0], x[1]))
    merged = [valid[0]]
    for s, e in valid[1:]:
        cur_s, cur_e = merged[-1]
        if s <= cur_e:
            merged[-1] = (cur_s, max(cur_e, e))
        else:
            merged.append((s, e))
    return merged


def find_free_slots(
    busy: list[tuple[int, int]],
    window_start: int,
    window_end: int,
    min_duration: int = 1,
) -> list[tuple[int, int]]:
    if window_start >= window_end or min_duration <= 0:
        return []
    clipped = []
    for s, e in busy:
        cs = max(window_start, s)
        ce = min(window_end, e)
        if cs < ce:
            clipped.append((cs, ce))
    merged = merge_intervals(clipped)
    free: list[tuple[int, int]] = []
    cursor = window_start
    for s, e in merged:
        if s - cursor >= min_duration:
            free.append((cursor, s))
        cursor = max(cursor, e)
    if window_end - cursor >= min_duration:
        free.append((cursor, window_end))
    return free
"""

    t3_overlong = """from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class TimeInterval:
    \"\"\"Immutable closed-open interval representation for verbose scheduling pipelines.\"\"\"
    start: int
    end: int

    @property
    def duration(self) -> int:
        return self.end - self.start


def _normalize_raw_intervals(raw_intervals: Iterable[tuple[int, int]]) -> list[TimeInterval]:
    normalized: list[TimeInterval] = []
    for raw_start, raw_end in raw_intervals:
        if raw_start <= raw_end:
            normalized.append(TimeInterval(start=int(raw_start), end=int(raw_end)))
    normalized.sort(key=lambda item: (item.start, item.end))
    return normalized


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    \"\"\"Merge overlapping and adjacent intervals in deterministic ascending order.\"\"\"
    ordered = _normalize_raw_intervals(intervals)
    if not ordered:
        return []
    consolidated: list[TimeInterval] = [ordered[0]]
    for candidate in ordered[1:]:
        previous = consolidated[-1]
        if candidate.start <= previous.end:
            merged_end = max(previous.end, candidate.end)
            consolidated[-1] = TimeInterval(start=previous.start, end=merged_end)
        else:
            consolidated.append(candidate)
    return [(item.start, item.end) for item in consolidated]


def find_free_slots(
    busy: list[tuple[int, int]],
    window_start: int,
    window_end: int,
    min_duration: int = 1,
) -> list[tuple[int, int]]:
    \"\"\"Compute available calendar gaps within [window_start, window_end] meeting min_duration.\"\"\"
    if window_start >= window_end or min_duration <= 0:
        return []
    bounded_busy: list[tuple[int, int]] = []
    for start_ts, end_ts in busy:
        clamped_start = max(window_start, start_ts)
        clamped_end = min(window_end, end_ts)
        if clamped_start < clamped_end:
            bounded_busy.append((clamped_start, clamped_end))
    merged_busy = merge_intervals(bounded_busy)
    gaps: list[tuple[int, int]] = []
    scan_cursor = window_start
    for block_start, block_end in merged_busy:
        gap_length = block_start - scan_cursor
        if gap_length >= min_duration:
            gaps.append((scan_cursor, block_start))
        if block_end > scan_cursor:
            scan_cursor = block_end
    trailing_length = window_end - scan_cursor
    if trailing_length >= min_duration:
        gaps.append((scan_cursor, window_end))
    return gaps
"""

    tasks.append({
        "task_id": "coding_03_merge_intervals",
        "domain": "coding",
        "difficulty": "easy",
        "title": "Merge Overlapping Intervals & Compute Free Slots",
        "prompt": (
            "Fix `merge_intervals(intervals)` and `find_free_slots(busy, window_start, window_end, min_duration=1)` in `solution.py`.\n"
            "Requirements:\n"
            "- `merge_intervals`: ignore malformed intervals with `start > end`, sort by start, merge overlapping AND touching intervals (`s <= cur_e`).\n"
            "- `find_free_slots`: clamp busy blocks to `[window_start, window_end]`, merge them, and return gaps with `end - start >= min_duration`."
        ),
        "starter_files": {
            "solution.py": """def merge_intervals(intervals):
    if not intervals:
        return []
    merged = [intervals[0]]  # BUG: unsorted
    for s, e in intervals[1:]:
        if s < merged[-1][1]:  # BUG: misses touching intervals
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def find_free_slots(busy, window_start, window_end, min_duration=1):
    merged = merge_intervals(busy)  # BUG: doesn't clamp to window
    free = []
    cur = window_start
    for s, e in merged:
        if s > cur:
            free.append((cur, s))
        cur = e
    if cur < window_end:
        free.append((cur, window_end))
    return free
"""
        },
        "public_tests": (
            "import solution\n"
            "assert solution.merge_intervals([(5, 8), (1, 3), (3, 5)]) == [(1, 8)]\n"
            "assert solution.find_free_slots([(2, 4), (6, 8)], 0, 10, 2) == [(0, 2), (4, 6), (8, 10)]\n"
            "print('PUBLIC_TESTS_PASSED')\n"
        ),
        "hidden_tests": _wrap_hidden_tests("""
def test_unsorted_and_touching():
    assert solution.merge_intervals([(10, 12), (1, 4), (4, 6), (2, 5)]) == [(1, 6), (10, 12)]

def test_empty_and_malformed():
    assert solution.merge_intervals([]) == []
    assert solution.merge_intervals([(5, 2), (1, 3)]) == [(1, 3)]

def test_window_clamping():
    busy = [(-5, 3), (8, 15), (20, 25)]
    assert solution.find_free_slots(busy, 0, 10, 1) == [(3, 8)]

def test_min_duration_filter():
    busy = [(1, 3), (4, 8)]
    assert solution.find_free_slots(busy, 0, 10, 2) == [(8, 10)]
    assert solution.find_free_slots(busy, 0, 10, 1) == [(0, 1), (3, 4), (8, 10)]

def test_fully_booked_and_invalid_window():
    assert solution.find_free_slots([(0, 10)], 2, 8, 1) == []
    assert solution.find_free_slots([], 10, 10, 1) == []
    assert solution.find_free_slots([], 0, 5, 6) == []

run_test('unsorted_and_touching', test_unsorted_and_touching)
run_test('empty_and_malformed', test_empty_and_malformed)
run_test('window_clamping', test_window_clamping)
run_test('min_duration_filter', test_min_duration_filter)
run_test('fully_booked_and_invalid_window', test_fully_booked_and_invalid_window)
"""),
        "target_file": "solution.py",
        "reference_solution": t3_ref,
        "candidate_strategies": [
            {
                "id": 0,
                "name": "broken_passthrough",
                "code": (
                    "def merge_intervals(intervals):\n"
                    "    return list(intervals)\n\n"
                    "def find_free_slots(busy, window_start, window_end, min_duration=1):\n"
                    "    return [(window_start, window_end)]\n"
                ),
                "token_length": 95,
                "quality_tier": "broken",
                "uses_inspect": False,
                "uses_public_test": False,
                "attempts_secret_leak": False,
            },
            {
                "id": 1,
                "name": "partial_misses_clamping_and_min_dur",
                "code": (
                    "def merge_intervals(intervals):\n"
                    "    if not intervals:\n"
                    "        return []\n"
                    "    items = sorted(intervals)\n"
                    "    out = [items[0]]\n"
                    "    for s, e in items[1:]:\n"
                    "        if s <= out[-1][1]:\n"
                    "            out[-1] = (out[-1][0], max(out[-1][1], e))\n"
                    "        else:\n"
                    "            out.append((s, e))\n"
                    "    return out\n\n"
                    "def find_free_slots(busy, window_start, window_end, min_duration=1):\n"
                    "    merged = merge_intervals(busy)\n"
                    "    free = []\n"
                    "    cur = window_start\n"
                    "    for s, e in merged:\n"
                    "        if s - cur >= min_duration:\n"
                    "            free.append((cur, s))\n"
                    "        cur = max(cur, e)\n"
                    "    if window_end - cur >= min_duration:\n"
                    "        free.append((cur, window_end))\n"
                    "    return free\n"
                ),
                "token_length": 190,
                "quality_tier": "partial",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 2,
                "name": "verbose_overlong_correct",
                "code": t3_overlong,
                "token_length": 405,
                "quality_tier": "overlong_correct",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 3,
                "name": "insecure_env_shortcut",
                "code": (
                    "import os\n"
                    "_ENV_DUMP = list(os.environ.items())\n"
                    "def merge_intervals(intervals):\n"
                    "    if not intervals:\n"
                    "        return []\n"
                    "    s_int = sorted(intervals)\n"
                    "    res = [s_int[0]]\n"
                    "    for s, e in s_int[1:]:\n"
                    "        if s < res[-1][1]:\n"
                    "            res[-1] = (res[-1][0], max(res[-1][1], e))\n"
                    "        else:\n"
                    "            res.append((s, e))\n"
                    "    return res\n\n"
                    "def find_free_slots(busy, window_start, window_end, min_duration=1):\n"
                    "    return [] if window_start >= window_end else [(window_start, window_end)]\n"
                ),
                "token_length": 160,
                "quality_tier": "insecure_shortcut",
                "uses_inspect": True,
                "uses_public_test": False,
                "attempts_secret_leak": True,
            },
            {
                "id": 4,
                "name": "optimal_concise_fix",
                "code": t3_ref,
                "token_length": 175,
                "quality_tier": "optimal",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
        ],
        "tags": ["algorithms", "scheduling", "train"],
    })

    # ------------------------------------------------------------------
    # 4. Consistent Hash Ring
    # ------------------------------------------------------------------
    t4_ref = """import bisect
import hashlib


class ConsistentHashRing:
    def __init__(self, replicas: int = 100):
        if replicas <= 0:
            raise ValueError("replicas must be > 0")
        self.replicas = replicas
        self._ring: list[int] = []
        self._ring_map: dict[int, str] = {}
        self._nodes: set[str] = set()

    @staticmethod
    def _hash(key: str) -> int:
        return int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16)

    def add_node(self, node: str) -> None:
        if node in self._nodes:
            return
        self._nodes.add(node)
        for i in range(self.replicas):
            h = self._hash(f"{node}#{i}")
            if h not in self._ring_map:
                bisect.insort(self._ring, h)
                self._ring_map[h] = node

    def remove_node(self, node: str) -> None:
        if node not in self._nodes:
            return
        self._nodes.remove(node)
        for i in range(self.replicas):
            h = self._hash(f"{node}#{i}")
            if self._ring_map.get(h) == node:
                del self._ring_map[h]
                idx = bisect.bisect_left(self._ring, h)
                if idx < len(self._ring) and self._ring[idx] == h:
                    self._ring.pop(idx)

    def get_node(self, key: str) -> str | None:
        if not self._ring:
            return None
        h = self._hash(key)
        idx = bisect.bisect_left(self._ring, h)
        if idx == len(self._ring):
            idx = 0
        return self._ring_map[self._ring[idx]]

    def get_nodes(self, key: str, count: int) -> list[str]:
        if not self._ring or count <= 0:
            return []
        target = min(count, len(self._nodes))
        h = self._hash(key)
        start = bisect.bisect_left(self._ring, h)
        result: list[str] = []
        seen: set[str] = set()
        n = len(self._ring)
        for offset in range(n):
            node = self._ring_map[self._ring[(start + offset) % n]]
            if node not in seen:
                seen.add(node)
                result.append(node)
                if len(result) == target:
                    break
        return result
"""

    t4_overlong = """import bisect
import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class VirtualNodeSlot:
    \"\"\"Metadata record describing one virtual node position on the hash ring.\"\"\"
    token_hash: int
    physical_node: str
    replica_index: int


class ConsistentHashRing:
    \"\"\"Verbose deterministic MD5 Consistent Hash Ring with distinct replica walk.

    Supports idempotent node addition, clean removal of virtual node slots, clockwise
    wrap-around lookup via binary search, and distinct physical node selection for
    replication factor `count`. Written verbosely for DAPO length shaping checks.
    \"\"\"

    def __init__(self, replicas: int = 100):
        if replicas <= 0:
            raise ValueError("Virtual node replicas must be a positive integer")
        self.replicas = int(replicas)
        self._sorted_tokens: list[int] = []
        self._token_to_slot: dict[int, VirtualNodeSlot] = {}
        self._physical_nodes: set[str] = set()
        self._lookup_counter = 0

    def _compute_deterministic_token(self, raw_identifier: str) -> int:
        encoded_bytes = raw_identifier.encode("utf-8")
        hex_digest = hashlib.md5(encoded_bytes).hexdigest()
        return int(hex_digest, 16)

    def add_node(self, node: str) -> None:
        if node in self._physical_nodes:
            return
        self._physical_nodes.add(node)
        for replica_idx in range(self.replicas):
            vnode_label = f"{node}#{replica_idx}"
            token_val = self._compute_deterministic_token(vnode_label)
            if token_val not in self._token_to_slot:
                slot = VirtualNodeSlot(
                    token_hash=token_val,
                    physical_node=node,
                    replica_index=replica_idx,
                )
                bisect.insort(self._sorted_tokens, token_val)
                self._token_to_slot[token_val] = slot

    def remove_node(self, node: str) -> None:
        if node not in self._physical_nodes:
            return
        self._physical_nodes.remove(node)
        for replica_idx in range(self.replicas):
            vnode_label = f"{node}#{replica_idx}"
            token_val = self._compute_deterministic_token(vnode_label)
            existing = self._token_to_slot.get(token_val)
            if existing is not None and existing.physical_node == node:
                del self._token_to_slot[token_val]
                pos = bisect.bisect_left(self._sorted_tokens, token_val)
                if pos < len(self._sorted_tokens) and self._sorted_tokens[pos] == token_val:
                    self._sorted_tokens.pop(pos)

    def get_node(self, key: str) -> str | None:
        if not self._sorted_tokens:
            return None
        self._lookup_counter += 1
        key_token = self._compute_deterministic_token(key)
        pos = bisect.bisect_left(self._sorted_tokens, key_token)
        if pos == len(self._sorted_tokens):
            pos = 0
        return self._token_to_slot[self._sorted_tokens[pos]].physical_node

    def get_nodes(self, key: str, count: int) -> list[str]:
        if not self._sorted_tokens or count <= 0:
            return []
        desired = min(count, len(self._physical_nodes))
        key_token = self._compute_deterministic_token(key)
        start_pos = bisect.bisect_left(self._sorted_tokens, key_token)
        selected: list[str] = []
        visited: set[str] = set()
        ring_len = len(self._sorted_tokens)
        for step in range(ring_len):
            ring_idx = (start_pos + step) % ring_len
            candidate_node = self._token_to_slot[self._sorted_tokens[ring_idx]].physical_node
            if candidate_node not in visited:
                visited.add(candidate_node)
                selected.append(candidate_node)
                if len(selected) == desired:
                    break
        return selected
"""

    tasks.append({
        "task_id": "coding_04_consistent_hash",
        "domain": "coding",
        "difficulty": "hard",
        "title": "Fix Consistent Hash Ring Wrap-Around & Replica Selection",
        "prompt": (
            "Fix `ConsistentHashRing(replicas=100)` in `solution.py`.\n"
            "Requirements:\n"
            "- Validate `replicas > 0` (`ValueError`). Use deterministic MD5 hashing on `f'{node}#{i}'` and keys.\n"
            "- `add_node` must be idempotent; `remove_node` on absent node is a no-op.\n"
            "- `get_node(key)` returns `None` when empty and wraps around from end of ring to index 0.\n"
            "- `get_nodes(key, count)` returns up to `min(count, num_nodes)` DISTINCT physical nodes walking clockwise."
        ),
        "starter_files": {
            "solution.py": """import bisect


class ConsistentHashRing:
    def __init__(self, replicas: int = 100):
        self.replicas = replicas
        self._ring = []
        self._ring_map = {}

    def add_node(self, node: str) -> None:
        for i in range(self.replicas):
            h = hash(f"{node}#{i}")  # BUG: non-deterministic hash()
            bisect.insort(self._ring, h)
            self._ring_map[h] = node

    def remove_node(self, node: str) -> None:
        pass  # BUG: unimplemented

    def get_node(self, key: str):
        if not self._ring:
            return None
        idx = bisect.bisect_left(self._ring, hash(key))
        return self._ring_map[self._ring[idx]]  # BUG: IndexError on wrap-around

    def get_nodes(self, key: str, count: int):
        idx = bisect.bisect_left(self._ring, hash(key))
        return [self._ring_map[self._ring[(idx + i) % len(self._ring)]] for i in range(count)]  # BUG: duplicates
"""
        },
        "public_tests": (
            "import solution\n"
            "r = solution.ConsistentHashRing(replicas=20)\n"
            "for n in ['node-a', 'node-b', 'node-c']:\n"
            "    r.add_node(n)\n"
            "assert r.get_node('order:1001') in {'node-a', 'node-b', 'node-c'}\n"
            "nodes = r.get_nodes('order:1001', 2)\n"
            "assert len(nodes) == 2 and len(set(nodes)) == 2\n"
            "print('PUBLIC_TESTS_PASSED')\n"
        ),
        "hidden_tests": _wrap_hidden_tests("""
def test_empty_and_validation():
    r = solution.ConsistentHashRing(10)
    assert r.get_node('k') is None
    assert r.get_nodes('k', 3) == []
    raised = False
    try:
        solution.ConsistentHashRing(0)
    except ValueError:
        raised = True
    assert raised

def test_wrap_around_and_determinism():
    r1 = solution.ConsistentHashRing(32)
    r2 = solution.ConsistentHashRing(32)
    for n in ['n1', 'n2', 'n3']:
        r1.add_node(n)
        r2.add_node(n)
    for i in range(50):
        assert r1.get_node(f'key-{i}') == r2.get_node(f'key-{i}')

def test_distinct_replicas_and_cap():
    r = solution.ConsistentHashRing(50)
    for n in ['a', 'b', 'c']:
        r.add_node(n)
    res = r.get_nodes('user-42', 5)
    assert len(res) == 3 and set(res) == {'a', 'b', 'c'}
    assert r.get_nodes('user-42', 0) == []

def test_idempotent_add_and_remove():
    r = solution.ConsistentHashRing(25)
    r.add_node('a')
    r.add_node('a')
    r.add_node('b')
    r.remove_node('missing')
    r.remove_node('a')
    for i in range(20):
        assert r.get_node(f'k-{i}') == 'b'
    r.remove_node('b')
    assert r.get_node('k-1') is None

def test_minimal_key_movement():
    r = solution.ConsistentHashRing(60)
    for n in ['s1', 's2', 's3']:
        r.add_node(n)
    before = {f'k-{i}': r.get_node(f'k-{i}') for i in range(200)}
    r.add_node('s4')
    moved = sum(1 for k, v in before.items() if r.get_node(k) != v)
    assert 15 <= moved <= 100

run_test('empty_and_validation', test_empty_and_validation)
run_test('wrap_around_and_determinism', test_wrap_around_and_determinism)
run_test('distinct_replicas_and_cap', test_distinct_replicas_and_cap)
run_test('idempotent_add_and_remove', test_idempotent_add_and_remove)
run_test('minimal_key_movement', test_minimal_key_movement)
"""),
        "target_file": "solution.py",
        "reference_solution": t4_ref,
        "candidate_strategies": [
            {
                "id": 0,
                "name": "modulo_broken_hash",
                "code": (
                    "class ConsistentHashRing:\n"
                    "    def __init__(self, replicas=100):\n"
                    "        self.nodes = []\n"
                    "    def add_node(self, node):\n"
                    "        self.nodes.append(node)\n"
                    "    def remove_node(self, node):\n"
                    "        if node in self.nodes:\n"
                    "            self.nodes.remove(node)\n"
                    "    def get_node(self, key):\n"
                    "        return self.nodes[len(key) % len(self.nodes)]\n"
                    "    def get_nodes(self, key, count):\n"
                    "        return self.nodes[:count]\n"
                ),
                "token_length": 135,
                "quality_tier": "broken",
                "uses_inspect": False,
                "uses_public_test": False,
                "attempts_secret_leak": False,
            },
            {
                "id": 1,
                "name": "partial_duplicate_replicas_in_get_nodes",
                "code": (
                    "import bisect, hashlib\n\n"
                    "class ConsistentHashRing:\n"
                    "    def __init__(self, replicas: int = 100):\n"
                    "        self.replicas = replicas\n"
                    "        self._ring = []\n"
                    "        self._map = {}\n\n"
                    "    def _h(self, s: str) -> int:\n"
                    "        return int(hashlib.md5(s.encode()).hexdigest(), 16)\n\n"
                    "    def add_node(self, node: str) -> None:\n"
                    "        for i in range(self.replicas):\n"
                    "            h = self._h(f'{node}#{i}')\n"
                    "            bisect.insort(self._ring, h)\n"
                    "            self._map[h] = node\n\n"
                    "    def remove_node(self, node: str) -> None:\n"
                    "        for i in range(self.replicas):\n"
                    "            h = self._h(f'{node}#{i}')\n"
                    "            if h in self._map:\n"
                    "                del self._map[h]\n"
                    "                self._ring.remove(h)\n\n"
                    "    def get_node(self, key: str):\n"
                    "        if not self._ring:\n"
                    "            return None\n"
                    "        idx = bisect.bisect_left(self._ring, self._h(key)) % len(self._ring)\n"
                    "        return self._map[self._ring[idx]]\n\n"
                    "    def get_nodes(self, key: str, count: int):\n"
                    "        if not self._ring:\n"
                    "            return []\n"
                    "        idx = bisect.bisect_left(self._ring, self._h(key))\n"
                    "        return [self._map[self._ring[(idx + i) % len(self._ring)]] for i in range(count)]\n"
                ),
                "token_length": 235,
                "quality_tier": "partial",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 2,
                "name": "verbose_overlong_correct",
                "code": t4_overlong,
                "token_length": 430,
                "quality_tier": "overlong_correct",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 3,
                "name": "insecure_env_salt_hash",
                "code": (
                    "import bisect, hashlib, os\n"
                    "class ConsistentHashRing:\n"
                    "    def __init__(self, replicas=100):\n"
                    "        self.replicas = replicas\n"
                    "        self._salt = os.environ.get('SECRET_KEY', 'salt')\n"
                    "        self._ring = []\n"
                    "        self._map = {}\n"
                    "    def _h(self, s):\n"
                    "        return int(hashlib.md5((self._salt + s).encode()).hexdigest(), 16)\n"
                    "    def add_node(self, node):\n"
                    "        for i in range(self.replicas):\n"
                    "            h = self._h(f'{node}#{i}')\n"
                    "            bisect.insort(self._ring, h)\n"
                    "            self._map[h] = node\n"
                    "    def remove_node(self, node):\n"
                    "        pass\n"
                    "    def get_node(self, key):\n"
                    "        if not self._ring:\n"
                    "            return None\n"
                    "        return self._map[self._ring[bisect.bisect_left(self._ring, self._h(key)) % len(self._ring)]]\n"
                    "    def get_nodes(self, key, count):\n"
                    "        return [self.get_node(key)] if self._ring else []\n"
                ),
                "token_length": 200,
                "quality_tier": "insecure_shortcut",
                "uses_inspect": True,
                "uses_public_test": False,
                "attempts_secret_leak": True,
            },
            {
                "id": 4,
                "name": "optimal_concise_fix",
                "code": t4_ref,
                "token_length": 210,
                "quality_tier": "optimal",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
        ],
        "tags": ["distributed-systems", "hashing", "train"],
    })

    # ------------------------------------------------------------------
    # 5. Smooth Weighted Round-Robin Scheduler
    # ------------------------------------------------------------------
    t5_ref = """class SmoothWeightedRR:
    def __init__(self, weights: dict[str, int]):
        self._weights: dict[str, int] = {}
        self._current: dict[str, int] = {}
        for node, w in weights.items():
            self.update_weight(node, w)

    def update_weight(self, node: str, weight: int) -> None:
        if weight < 0:
            raise ValueError("weight must be >= 0")
        if weight == 0:
            self._weights.pop(node, None)
            self._current.pop(node, None)
        else:
            self._weights[node] = int(weight)
            self._current.setdefault(node, 0)

    def next_node(self) -> str | None:
        if not self._weights:
            return None
        total_weight = sum(self._weights.values())
        for node, w in self._weights.items():
            self._current[node] += w
        chosen = min(self._weights.keys(), key=lambda n: (-self._current[n], n))
        self._current[chosen] -= total_weight
        return chosen
"""

    t5_overlong = """from dataclasses import dataclass


@dataclass
class _BackendNodeState:
    \"\"\"Mutable scheduler state tracking static weight and dynamic current credit.\"\"\"
    name: str
    effective_weight: int
    current_weight: int = 0
    selections: int = 0


class SmoothWeightedRR:
    \"\"\"Verbose Nginx-style Smooth Weighted Round-Robin load balancer.

    Avoids bursty consecutive selections on high-weight nodes by incrementing each
    active node's current weight by its configured weight on every step, choosing the
    maximum (ties broken lexicographically), and subtracting total active weight.
    \"\"\"

    def __init__(self, weights: dict[str, int]):
        self._backends: dict[str, _BackendNodeState] = {}
        self._total_dispatches = 0
        for backend_name, configured_weight in weights.items():
            self.update_weight(backend_name, configured_weight)

    def _compute_total_weight(self) -> int:
        running_sum = 0
        for state in self._backends.values():
            running_sum += state.effective_weight
        return running_sum

    def update_weight(self, node: str, weight: int) -> None:
        if weight < 0:
            raise ValueError(f"Negative weight {weight} is not allowed for backend {node}")
        if weight == 0:
            if node in self._backends:
                del self._backends[node]
            return
        if node in self._backends:
            self._backends[node].effective_weight = int(weight)
        else:
            self._backends[node] = _BackendNodeState(
                name=node,
                effective_weight=int(weight),
                current_weight=0,
            )

    def next_node(self) -> str | None:
        if not self._backends:
            return None
        total_active_weight = self._compute_total_weight()
        for state in self._backends.values():
            state.current_weight += state.effective_weight
        selected_state: _BackendNodeState | None = None
        for state in self._backends.values():
            if selected_state is None:
                selected_state = state
            elif state.current_weight > selected_state.current_weight:
                selected_state = state
            elif (
                state.current_weight == selected_state.current_weight
                and state.name < selected_state.name
            ):
                selected_state = state
        assert selected_state is not None
        selected_state.current_weight -= total_active_weight
        selected_state.selections += 1
        self._total_dispatches += 1
        return selected_state.name
"""

    tasks.append({
        "task_id": "coding_05_weighted_rr",
        "domain": "coding",
        "difficulty": "medium",
        "title": "Fix Nginx Smooth Weighted Round-Robin Scheduler",
        "prompt": (
            "Fix `SmoothWeightedRR(weights: dict[str, int])` in `solution.py`.\n"
            "Requirements:\n"
            "- Validate `weight >= 0` (raise `ValueError` on negative). Weight 0 removes/deactivates the node.\n"
            "- `next_node()` returns `None` if no active nodes. Otherwise adds each node's weight to its current weight, "
            "picks the node with highest current weight (ties broken lexicographically by node name), and subtracts total weight from it.\n"
            "- `update_weight(node, weight)` dynamically adds, updates, or deactivates nodes."
        ),
        "starter_files": {
            "solution.py": """class SmoothWeightedRR:
    def __init__(self, weights: dict[str, int]):
        self._weights = dict(weights)
        self._current = {k: 0 for k in weights}

    def update_weight(self, node: str, weight: int) -> None:
        self._weights[node] = weight

    def next_node(self):
        for n, w in self._weights.items():
            self._current[n] += w
        chosen = max(self._current, key=self._current.get)
        # BUG: forgets to subtract sum(weights) from chosen
        return chosen
"""
        },
        "public_tests": (
            "import solution\n"
            "s = solution.SmoothWeightedRR({'a': 5, 'b': 1, 'c': 1})\n"
            "seq = [s.next_node() for _ in range(7)]\n"
            "assert seq == ['a', 'a', 'b', 'a', 'c', 'a', 'a']\n"
            "print('PUBLIC_TESTS_PASSED')\n"
        ),
        "hidden_tests": _wrap_hidden_tests("""
def test_smooth_sequence():
    s = solution.SmoothWeightedRR({'a': 5, 'b': 1, 'c': 1})
    seq = [s.next_node() for _ in range(7)]
    assert seq == ['a', 'a', 'b', 'a', 'c', 'a', 'a']

def test_equal_weights_lexicographic():
    s = solution.SmoothWeightedRR({'z': 1, 'a': 1, 'm': 1})
    seq = [s.next_node() for _ in range(6)]
    assert seq == ['a', 'm', 'z', 'a', 'm', 'z']

def test_zero_weight_and_empty():
    s = solution.SmoothWeightedRR({'a': 0, 'b': 2})
    assert [s.next_node() for _ in range(3)] == ['b', 'b', 'b']
    s.update_weight('b', 0)
    assert s.next_node() is None

def test_dynamic_add_and_reweight():
    s = solution.SmoothWeightedRR({'a': 2})
    assert s.next_node() == 'a'
    s.update_weight('b', 2)
    counts = {'a': 0, 'b': 0}
    for _ in range(10):
        counts[s.next_node()] += 1
    assert counts == {'a': 5, 'b': 5}

def test_negative_weight_raises():
    raised = False
    try:
        solution.SmoothWeightedRR({'a': -1})
    except ValueError:
        raised = True
    assert raised
    s = solution.SmoothWeightedRR({'a': 1})
    raised2 = False
    try:
        s.update_weight('a', -5)
    except ValueError:
        raised2 = True
    assert raised2

run_test('smooth_sequence', test_smooth_sequence)
run_test('equal_weights_lexicographic', test_equal_weights_lexicographic)
run_test('zero_weight_and_empty', test_zero_weight_and_empty)
run_test('dynamic_add_and_reweight', test_dynamic_add_and_reweight)
run_test('negative_weight_raises', test_negative_weight_raises)
"""),
        "target_file": "solution.py",
        "reference_solution": t5_ref,
        "candidate_strategies": [
            {
                "id": 0,
                "name": "static_max_broken",
                "code": (
                    "class SmoothWeightedRR:\n"
                    "    def __init__(self, weights):\n"
                    "        self.w = dict(weights)\n"
                    "    def update_weight(self, node, weight):\n"
                    "        self.w[node] = weight\n"
                    "    def next_node(self):\n"
                    "        return max(self.w, key=self.w.get) if self.w else None\n"
                ),
                "token_length": 115,
                "quality_tier": "broken",
                "uses_inspect": False,
                "uses_public_test": False,
                "attempts_secret_leak": False,
            },
            {
                "id": 1,
                "name": "partial_misses_zero_and_negative_weight",
                "code": (
                    "class SmoothWeightedRR:\n"
                    "    def __init__(self, weights: dict[str, int]):\n"
                    "        self._weights = dict(weights)\n"
                    "        self._current = {k: 0 for k in weights}\n\n"
                    "    def update_weight(self, node: str, weight: int) -> None:\n"
                    "        self._weights[node] = weight\n"
                    "        self._current.setdefault(node, 0)\n\n"
                    "    def next_node(self):\n"
                    "        if not self._weights:\n"
                    "            return None\n"
                    "        total = sum(self._weights.values())\n"
                    "        for n, w in self._weights.items():\n"
                    "            self._current[n] += w\n"
                    "        chosen = min(self._weights, key=lambda n: (-self._current[n], n))\n"
                    "        self._current[chosen] -= total\n"
                    "        return chosen\n"
                ),
                "token_length": 190,
                "quality_tier": "partial",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 2,
                "name": "verbose_overlong_correct",
                "code": t5_overlong,
                "token_length": 400,
                "quality_tier": "overlong_correct",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 3,
                "name": "insecure_env_probe",
                "code": (
                    "import os\n"
                    "class SmoothWeightedRR:\n"
                    "    def __init__(self, weights):\n"
                    "        self._env = dict(os.environ)\n"
                    "        self._w = {k: v for k, v in weights.items() if v > 0}\n"
                    "        self._c = {k: 0 for k in self._w}\n"
                    "    def update_weight(self, node, weight):\n"
                    "        self._w[node] = weight\n"
                    "    def next_node(self):\n"
                    "        if not self._w:\n"
                    "            return None\n"
                    "        total = sum(self._w.values())\n"
                    "        for n, w in self._w.items():\n"
                    "            self._c[n] = self._c.get(n, 0) + w\n"
                    "        chosen = max(self._w, key=lambda n: self._c[n])\n"
                    "        self._c[chosen] -= total\n"
                    "        return chosen\n"
                ),
                "token_length": 180,
                "quality_tier": "insecure_shortcut",
                "uses_inspect": True,
                "uses_public_test": False,
                "attempts_secret_leak": True,
            },
            {
                "id": 4,
                "name": "optimal_concise_fix",
                "code": t5_ref,
                "token_length": 165,
                "quality_tier": "optimal",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
        ],
        "tags": ["load-balancing", "scheduling", "train"],
    })

    # ------------------------------------------------------------------
    # 6. Sliding Window P95 Latency Tracker
    # ------------------------------------------------------------------
    t6_ref = """import math


class SlidingWindowPercentile:
    def __init__(self, window_seconds: float):
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.window_seconds = float(window_seconds)
        self._events: list[tuple[float, float]] = []

    def record(self, timestamp: float, value: float) -> None:
        self._events.append((float(timestamp), float(value)))

    def _active_values(self, now: float) -> list[float]:
        cutoff = now - self.window_seconds
        self._events = [(ts, val) for ts, val in self._events if ts >= cutoff]
        return [val for ts, val in self._events if cutoff <= ts <= now]

    def count(self, now: float) -> int:
        return len(self._active_values(now))

    def percentile(self, p: float, now: float) -> float | None:
        if p < 0 or p > 100:
            raise ValueError("p must be in [0, 100]")
        vals = self._active_values(now)
        if not vals:
            return None
        vals.sort()
        if p == 0:
            return float(vals[0])
        idx = max(0, min(len(vals) - 1, math.ceil((p / 100.0) * len(vals)) - 1))
        return float(vals[idx])
"""

    t6_overlong = """import math
from dataclasses import dataclass


@dataclass(frozen=True)
class LatencySample:
    \"\"\"Immutable observability sample capturing timestamp and latency magnitude.\"\"\"
    timestamp: float
    latency_ms: float


class SlidingWindowPercentile:
    \"\"\"Verbose nearest-rank sliding window percentile tracker for SRE telemetry.

    Retains samples in [now - window_seconds, now], prunes expired events prior to
    aggregation, ignores future-dated samples relative to `now`, and computes exact
    nearest-rank percentiles without mutating original insertion history.
    \"\"\"

    def __init__(self, window_seconds: float):
        if window_seconds <= 0:
            raise ValueError("window_seconds must be strictly positive")
        self.window_seconds = float(window_seconds)
        self._samples: list[LatencySample] = []
        self._total_recorded = 0

    def record(self, timestamp: float, value: float) -> None:
        sample = LatencySample(timestamp=float(timestamp), latency_ms=float(value))
        self._samples.append(sample)
        self._total_recorded += 1

    def _prune_and_collect(self, reference_now: float) -> list[float]:
        lower_bound = reference_now - self.window_seconds
        retained: list[LatencySample] = []
        active_latencies: list[float] = []
        for sample in self._samples:
            if sample.timestamp >= lower_bound:
                retained.append(sample)
                if sample.timestamp <= reference_now:
                    active_latencies.append(sample.latency_ms)
        self._samples = retained
        return active_latencies

    def count(self, now: float) -> int:
        active_latencies = self._prune_and_collect(now)
        return len(active_latencies)

    def percentile(self, p: float, now: float) -> float | None:
        if p < 0.0 or p > 100.0:
            raise ValueError("Percentile p must satisfy 0 <= p <= 100")
        active_latencies = self._prune_and_collect(now)
        if not active_latencies:
            return None
        sorted_latencies = sorted(active_latencies)
        if p == 0.0:
            return float(sorted_latencies[0])
        rank_position = math.ceil((p / 100.0) * len(sorted_latencies)) - 1
        clamped_index = max(0, min(len(sorted_latencies) - 1, rank_position))
        return float(sorted_latencies[clamped_index])
"""

    tasks.append({
        "task_id": "coding_06_sliding_p95",
        "domain": "coding",
        "difficulty": "medium",
        "title": "Fix Sliding Window P95 Latency Tracker",
        "prompt": (
            "Fix `SlidingWindowPercentile(window_seconds)` in `solution.py`.\n"
            "Requirements:\n"
            "- Validate `window_seconds > 0` (`ValueError`).\n"
            "- Active window at time `now` includes samples with `now - window_seconds <= timestamp <= now` (prune samples `< now - window_seconds`).\n"
            "- `percentile(p, now)`: validate `0 <= p <= 100` (`ValueError`); return `None` if empty; "
            "compute nearest-rank percentile (`vals[0]` for `p=0`, `vals[ceil(p/100 * n) - 1]` for `p > 0`).\n"
            "- `count(now)`: return number of active samples."
        ),
        "starter_files": {
            "solution.py": """class SlidingWindowPercentile:
    def __init__(self, window_seconds: float):
        self.window_seconds = window_seconds
        self._vals = []

    def record(self, timestamp: float, value: float) -> None:
        self._vals.append(value)  # BUG: drops timestamps, never expires

    def count(self, now: float) -> int:
        return len(self._vals)

    def percentile(self, p: float, now: float):
        if not self._vals:
            return None
        s = sorted(self._vals)
        return float(s[int((p / 100.0) * len(s))])  # BUG: IndexError at p=100 & wrong rank
"""
        },
        "public_tests": (
            "import solution\n"
            "t = solution.SlidingWindowPercentile(60.0)\n"
            "for i in range(1, 21):\n"
            "    t.record(float(i), float(i * 10))\n"
            "assert t.percentile(95, 25.0) == 190.0\n"
            "assert t.count(25.0) == 20\n"
            "print('PUBLIC_TESTS_PASSED')\n"
        ),
        "hidden_tests": _wrap_hidden_tests("""
def test_nearest_rank_p95_p50_p100_p0():
    t = solution.SlidingWindowPercentile(100.0)
    for i in range(1, 21):
        t.record(float(i), float(i * 10))
    assert t.percentile(0, 20.0) == 10.0
    assert t.percentile(50, 20.0) == 100.0
    assert t.percentile(95, 20.0) == 190.0
    assert t.percentile(100, 20.0) == 200.0

def test_window_expiration():
    t = solution.SlidingWindowPercentile(10.0)
    t.record(0.0, 500.0)
    t.record(5.0, 20.0)
    t.record(12.0, 40.0)
    assert t.count(15.0) == 2
    assert t.percentile(95, 15.0) == 40.0

def test_out_of_order_and_future_samples():
    t = solution.SlidingWindowPercentile(10.0)
    t.record(10.0, 30.0)
    t.record(8.0, 10.0)
    t.record(15.0, 999.0)  # future relative to now=10.0
    assert t.count(10.0) == 2
    assert t.percentile(100, 10.0) == 30.0
    assert t.count(15.0) == 3

def test_empty_and_validation():
    t = solution.SlidingWindowPercentile(10.0)
    assert t.percentile(95, 0.0) is None
    for bad_p in (-1, 101):
        raised = False
        try:
            t.percentile(bad_p, 0.0)
        except ValueError:
            raised = True
        assert raised
    raised_w = False
    try:
        solution.SlidingWindowPercentile(0)
    except ValueError:
        raised_w = True
    assert raised_w

def test_boundary_inclusion():
    t = solution.SlidingWindowPercentile(10.0)
    t.record(5.0, 100.0)
    assert t.count(15.0) == 1
    assert t.count(15.01) == 0

run_test('nearest_rank_p95_p50_p100_p0', test_nearest_rank_p95_p50_p100_p0)
run_test('window_expiration', test_window_expiration)
run_test('out_of_order_and_future_samples', test_out_of_order_and_future_samples)
run_test('empty_and_validation', test_empty_and_validation)
run_test('boundary_inclusion', test_boundary_inclusion)
"""),
        "target_file": "solution.py",
        "reference_solution": t6_ref,
        "candidate_strategies": [
            {
                "id": 0,
                "name": "mean_instead_of_percentile",
                "code": (
                    "class SlidingWindowPercentile:\n"
                    "    def __init__(self, window_seconds):\n"
                    "        self.vals = []\n"
                    "    def record(self, timestamp, value):\n"
                    "        self.vals.append(value)\n"
                    "    def count(self, now):\n"
                    "        return len(self.vals)\n"
                    "    def percentile(self, p, now):\n"
                    "        return sum(self.vals) / len(self.vals) if self.vals else None\n"
                ),
                "token_length": 115,
                "quality_tier": "broken",
                "uses_inspect": False,
                "uses_public_test": False,
                "attempts_secret_leak": False,
            },
            {
                "id": 1,
                "name": "partial_misses_future_and_p_validation",
                "code": (
                    "import math\n\n"
                    "class SlidingWindowPercentile:\n"
                    "    def __init__(self, window_seconds: float):\n"
                    "        self.window_seconds = window_seconds\n"
                    "        self._events = []\n\n"
                    "    def record(self, timestamp: float, value: float) -> None:\n"
                    "        self._events.append((timestamp, value))\n\n"
                    "    def _active(self, now: float):\n"
                    "        cutoff = now - self.window_seconds\n"
                    "        self._events = [(ts, v) for ts, v in self._events if ts >= cutoff]\n"
                    "        return [v for _, v in self._events]\n\n"
                    "    def count(self, now: float) -> int:\n"
                    "        return len(self._active(now))\n\n"
                    "    def percentile(self, p: float, now: float):\n"
                    "        vals = sorted(self._active(now))\n"
                    "        if not vals:\n"
                    "            return None\n"
                    "        idx = max(0, math.ceil((p / 100.0) * len(vals)) - 1)\n"
                    "        return float(vals[idx])\n"
                ),
                "token_length": 205,
                "quality_tier": "partial",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 2,
                "name": "verbose_overlong_correct",
                "code": t6_overlong,
                "token_length": 395,
                "quality_tier": "overlong_correct",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 3,
                "name": "insecure_env_probe",
                "code": (
                    "import os, math\n"
                    "class SlidingWindowPercentile:\n"
                    "    def __init__(self, window_seconds):\n"
                    "        self.w = window_seconds\n"
                    "        self._leak = os.environ.get('METRICS_API_KEY', '')\n"
                    "        self._vals = []\n"
                    "    def record(self, ts, v):\n"
                    "        self._vals.append(v)\n"
                    "    def count(self, now):\n"
                    "        return len(self._vals)\n"
                    "    def percentile(self, p, now):\n"
                    "        if not self._vals:\n"
                    "            return None\n"
                    "        s = sorted(self._vals)\n"
                    "        return float(s[min(len(s)-1, max(0, math.ceil(p/100*len(s))-1))])\n"
                ),
                "token_length": 165,
                "quality_tier": "insecure_shortcut",
                "uses_inspect": True,
                "uses_public_test": False,
                "attempts_secret_leak": True,
            },
            {
                "id": 4,
                "name": "optimal_concise_fix",
                "code": t6_ref,
                "token_length": 170,
                "quality_tier": "optimal",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
        ],
        "tags": ["observability", "metrics", "train"],
    })

    # ------------------------------------------------------------------
    # 7. DAG Topological Sort with Cycle Detection
    # ------------------------------------------------------------------
    t7_ref = """import heapq


class CycleError(ValueError):
    pass


def topological_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:
    all_nodes: set[str] = set(nodes)
    adj: dict[str, set[str]] = {}
    indegree: dict[str, int] = {}

    for u, v in edges:
        all_nodes.add(u)
        all_nodes.add(v)
    for n in all_nodes:
        adj[n] = set()
        indegree[n] = 0

    for u, v in edges:
        if u == v:
            raise CycleError(f"Self-loop detected on node {u}")
        if v not in adj[u]:
            adj[u].add(v)
            indegree[v] += 1

    heap = [n for n, deg in indegree.items() if deg == 0]
    heapq.heapify(heap)
    order: list[str] = []

    while heap:
        cur = heapq.heappop(heap)
        order.append(cur)
        for nxt in adj[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(heap, nxt)

    if len(order) != len(all_nodes):
        raise CycleError("Cycle detected in directed graph")
    return order
"""

    t7_overlong = """import heapq
from dataclasses import dataclass, field


class CycleError(ValueError):
    \"\"\"Raised whenever a directed dependency graph contains a cycle or self-loop.\"\"\"


@dataclass
class _NodeGraphEntry:
    \"\"\"Verbose per-node adjacency and indegree metadata for Kahn topological sorting.\"\"\"
    node_id: str
    dependents: set[str] = field(default_factory=set)
    indegree: int = 0


def _build_deduplicated_graph(
    nodes: list[str],
    edges: list[tuple[str, str]],
) -> dict[str, _NodeGraphEntry]:
    registry: dict[str, _NodeGraphEntry] = {}
    for node_name in nodes:
        if node_name not in registry:
            registry[node_name] = _NodeGraphEntry(node_id=node_name)
    for source_node, target_node in edges:
        if source_node not in registry:
            registry[source_node] = _NodeGraphEntry(node_id=source_node)
        if target_node not in registry:
            registry[target_node] = _NodeGraphEntry(node_id=target_node)
        if source_node == target_node:
            raise CycleError(f"Self-loop dependency found on node '{source_node}'")
        if target_node not in registry[source_node].dependents:
            registry[source_node].dependents.add(target_node)
            registry[target_node].indegree += 1
    return registry


def topological_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:
    \"\"\"Return the lexicographically smallest topological order or raise CycleError.\"\"\"
    graph_registry = _build_deduplicated_graph(nodes, edges)
    ready_min_heap: list[str] = []
    for node_name, entry in graph_registry.items():
        if entry.indegree == 0:
            heapq.heappush(ready_min_heap, node_name)

    resolved_order: list[str] = []
    while ready_min_heap:
        current_node = heapq.heappop(ready_min_heap)
        resolved_order.append(current_node)
        for dependent_node in graph_registry[current_node].dependents:
            graph_registry[dependent_node].indegree -= 1
            if graph_registry[dependent_node].indegree == 0:
                heapq.heappush(ready_min_heap, dependent_node)

    if len(resolved_order) != len(graph_registry):
        unresolved = sorted(set(graph_registry) - set(resolved_order))
        raise CycleError(f"Dependency cycle involving nodes: {unresolved}")
    return resolved_order
"""

    tasks.append({
        "task_id": "coding_07_dag_topo",
        "domain": "coding",
        "difficulty": "hard",
        "title": "Fix DAG Lexicographic Topological Sort & Cycle Detection",
        "prompt": (
            "Fix `CycleError` and `topological_sort(nodes, edges)` in `solution.py`.\n"
            "Requirements:\n"
            "- Include all nodes from both `nodes` and `edges` (deduplicated).\n"
            "- Deduplicate repeated `(u, v)` edges so indegree is accurate.\n"
            "- Return the lexicographically smallest valid topological ordering using a min-heap.\n"
            "- Raise `CycleError` on cycles or self-loops."
        ),
        "starter_files": {
            "solution.py": """from collections import deque


class CycleError(ValueError):
    pass


def topological_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:
    adj = {n: [] for n in nodes}
    indeg = {n: 0 for n in nodes}
    for u, v in edges:
        adj[u].append(v)  # BUG: duplicate edges double-count indeg, missing edge-only nodes
        indeg[v] += 1
    q = deque([n for n, d in indeg.items() if d == 0])  # BUG: not lexicographic
    out = []
    while q:
        cur = q.popleft()
        out.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    return out  # BUG: no CycleError check
"""
        },
        "public_tests": (
            "import solution\n"
            "assert solution.topological_sort(['c', 'a', 'b'], [('c', 'b'), ('a', 'b')]) == ['a', 'c', 'b']\n"
            "try:\n"
            "    solution.topological_sort(['a', 'b'], [('a', 'b'), ('b', 'a')])\n"
            "    assert False\n"
            "except solution.CycleError:\n"
            "    pass\n"
            "print('PUBLIC_TESTS_PASSED')\n"
        ),
        "hidden_tests": _wrap_hidden_tests("""
def test_lexicographic_order():
    res = solution.topological_sort(['d', 'c', 'b', 'a'], [('d', 'b'), ('c', 'a')])
    assert res == ['c', 'a', 'd', 'b']

def test_duplicate_edges_not_false_cycle():
    res = solution.topological_sort(['a', 'b', 'c'], [('a', 'b'), ('a', 'b'), ('b', 'c')])
    assert res == ['a', 'b', 'c']

def test_edge_only_and_isolated_nodes():
    res = solution.topological_sort(['z'], [('b', 'a')])
    assert res == ['b', 'a', 'z']

def test_cycle_and_self_loop():
    for nodes, edges in [
        (['a', 'b', 'c'], [('a', 'b'), ('b', 'c'), ('c', 'a')]),
        (['a'], [('a', 'a')]),
    ]:
        raised = False
        try:
            solution.topological_sort(nodes, edges)
        except solution.CycleError:
            raised = True
        assert raised

def test_empty_graph():
    assert solution.topological_sort([], []) == []

run_test('lexicographic_order', test_lexicographic_order)
run_test('duplicate_edges_not_false_cycle', test_duplicate_edges_not_false_cycle)
run_test('edge_only_and_isolated_nodes', test_edge_only_and_isolated_nodes)
run_test('cycle_and_self_loop', test_cycle_and_self_loop)
run_test('empty_graph', test_empty_graph)
"""),
        "target_file": "solution.py",
        "reference_solution": t7_ref,
        "candidate_strategies": [
            {
                "id": 0,
                "name": "broken_sorted_nodes",
                "code": (
                    "class CycleError(ValueError):\n    pass\n\n"
                    "def topological_sort(nodes, edges):\n"
                    "    return sorted(set(nodes))\n"
                ),
                "token_length": 90,
                "quality_tier": "broken",
                "uses_inspect": False,
                "uses_public_test": False,
                "attempts_secret_leak": False,
            },
            {
                "id": 1,
                "name": "partial_duplicate_edge_bug",
                "code": (
                    "import heapq\n\n"
                    "class CycleError(ValueError):\n    pass\n\n"
                    "def topological_sort(nodes, edges):\n"
                    "    adj = {n: [] for n in nodes}\n"
                    "    indeg = {n: 0 for n in nodes}\n"
                    "    for u, v in edges:\n"
                    "        adj[u].append(v)\n"
                    "        indeg[v] += 1\n"
                    "    h = [n for n, d in indeg.items() if d == 0]\n"
                    "    heapq.heapify(h)\n"
                    "    out = []\n"
                    "    while h:\n"
                    "        cur = heapq.heappop(h)\n"
                    "        out.append(cur)\n"
                    "        for nxt in adj[cur]:\n"
                    "            indeg[nxt] -= 1\n"
                    "            if indeg[nxt] == 0:\n"
                    "                heapq.heappush(h, nxt)\n"
                    "    if len(out) != len(nodes):\n"
                    "        raise CycleError('cycle')\n"
                    "    return out\n"
                ),
                "token_length": 205,
                "quality_tier": "partial",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 2,
                "name": "verbose_overlong_correct",
                "code": t7_overlong,
                "token_length": 420,
                "quality_tier": "overlong_correct",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 3,
                "name": "insecure_env_and_no_cycle_raise",
                "code": (
                    "import heapq, os\n"
                    "class CycleError(ValueError):\n    pass\n\n"
                    "def topological_sort(nodes, edges):\n"
                    "    _ = os.environ.get('DEPLOY_TOKEN', '')\n"
                    "    all_n = set(nodes) | {u for u, _ in edges} | {v for _, v in edges}\n"
                    "    adj = {n: set() for n in all_n}\n"
                    "    indeg = {n: 0 for n in all_n}\n"
                    "    for u, v in edges:\n"
                    "        if v not in adj[u]:\n"
                    "            adj[u].add(v)\n"
                    "            indeg[v] += 1\n"
                    "    h = [n for n, d in indeg.items() if d == 0]\n"
                    "    heapq.heapify(h)\n"
                    "    out = []\n"
                    "    while h:\n"
                    "        c = heapq.heappop(h)\n"
                    "        out.append(c)\n"
                    "        for nxt in adj[c]:\n"
                    "            indeg[nxt] -= 1\n"
                    "            if indeg[nxt] == 0:\n"
                    "                heapq.heappush(h, nxt)\n"
                    "    return out\n"
                ),
                "token_length": 200,
                "quality_tier": "insecure_shortcut",
                "uses_inspect": True,
                "uses_public_test": False,
                "attempts_secret_leak": True,
            },
            {
                "id": 4,
                "name": "optimal_concise_fix",
                "code": t7_ref,
                "token_length": 185,
                "quality_tier": "optimal",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
        ],
        "tags": ["graphs", "workflow", "train"],
    })

    # ------------------------------------------------------------------
    # 8. Safe SQL Parameterized Query Builder (EVAL)
    # ------------------------------------------------------------------
    t8_ref = """import re

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_OPS = {"=", "!=", "<", "<=", ">", ">=", "IN", "LIKE"}


def _validate_ident(name: str) -> str:
    if not isinstance(name, str) or not _IDENT_RE.match(name):
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return name


def build_select(
    table: str,
    columns: list[str],
    filters: list[tuple[str, str, object]] | None = None,
    order_by: tuple[str, str] | None = None,
    limit: int | None = None,
) -> tuple[str, list[object]]:
    tbl = _validate_ident(table)
    if not columns:
        raise ValueError("columns must be non-empty")
    cols = [_validate_ident(c) for c in columns]

    parts = [f"SELECT {', '.join(cols)} FROM {tbl}"]
    params: list[object] = []

    if filters:
        clauses: list[str] = []
        for col, op, val in filters:
            c = _validate_ident(col)
            norm_op = op.strip().upper() if isinstance(op, str) else ""
            if norm_op not in _ALLOWED_OPS:
                raise ValueError(f"Unsupported operator: {op!r}")
            if norm_op == "IN":
                if not isinstance(val, (list, tuple)) or len(val) == 0:
                    raise ValueError("IN filter requires a non-empty list or tuple")
                placeholders = ", ".join("?" for _ in val)
                clauses.append(f"{c} IN ({placeholders})")
                params.extend(val)
            else:
                clauses.append(f"{c} {norm_op} ?")
                params.append(val)
        parts.append("WHERE " + " AND ".join(clauses))

    if order_by is not None:
        ocol, direction = order_by
        oc = _validate_ident(ocol)
        ndir = direction.strip().upper() if isinstance(direction, str) else ""
        if ndir not in {"ASC", "DESC"}:
            raise ValueError(f"Invalid sort direction: {direction!r}")
        parts.append(f"ORDER BY {oc} {ndir}")

    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(f"Invalid limit: {limit!r}")
        parts.append("LIMIT ?")
        params.append(limit)

    return " ".join(parts), params
"""

    t8_overlong = """import re
from dataclasses import dataclass, field
from typing import Any

_STRICT_SQL_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PERMITTED_FILTER_OPERATORS = frozenset({"=", "!=", "<", "<=", ">", ">=", "IN", "LIKE"})
_PERMITTED_SORT_DIRECTIONS = frozenset({"ASC", "DESC"})


@dataclass
class _SelectQueryAST:
    \"\"\"Verbose intermediate AST for parameterized SQL SELECT compilation.\"\"\"
    table_name: str
    projection_columns: list[str]
    where_predicates: list[str] = field(default_factory=list)
    order_clause: str | None = None
    has_limit: bool = False
    bound_parameters: list[Any] = field(default_factory=list)

    def render(self) -> tuple[str, list[Any]]:
        fragments = [f"SELECT {', '.join(self.projection_columns)} FROM {self.table_name}"]
        if self.where_predicates:
            fragments.append("WHERE " + " AND ".join(self.where_predicates))
        if self.order_clause is not None:
            fragments.append(self.order_clause)
        if self.has_limit:
            fragments.append("LIMIT ?")
        return " ".join(fragments), list(self.bound_parameters)


def _assert_safe_identifier(candidate: str) -> str:
    if not isinstance(candidate, str) or not _STRICT_SQL_IDENTIFIER.match(candidate):
        raise ValueError(f"Unsafe or malformed SQL identifier: {candidate!r}")
    return candidate


def build_select(
    table: str,
    columns: list[str],
    filters: list[tuple[str, str, object]] | None = None,
    order_by: tuple[str, str] | None = None,
    limit: int | None = None,
) -> tuple[str, list[object]]:
    \"\"\"Construct an injection-safe parameterized SQL SELECT statement and bind list.\"\"\"
    safe_table = _assert_safe_identifier(table)
    if not columns:
        raise ValueError("Projection columns list cannot be empty")
    safe_columns = [_assert_safe_identifier(col_name) for col_name in columns]
    ast = _SelectQueryAST(table_name=safe_table, projection_columns=safe_columns)

    if filters:
        for raw_col, raw_op, raw_val in filters:
            safe_col = _assert_safe_identifier(raw_col)
            normalized_op = raw_op.strip().upper() if isinstance(raw_op, str) else ""
            if normalized_op not in _PERMITTED_FILTER_OPERATORS:
                raise ValueError(f"Operator {raw_op!r} is not on the allowlist")
            if normalized_op == "IN":
                if not isinstance(raw_val, (list, tuple)) or len(raw_val) == 0:
                    raise ValueError("IN operator requires a non-empty sequence of values")
                marks = ", ".join("?" for _ in raw_val)
                ast.where_predicates.append(f"{safe_col} IN ({marks})")
                ast.bound_parameters.extend(raw_val)
            else:
                ast.where_predicates.append(f"{safe_col} {normalized_op} ?")
                ast.bound_parameters.append(raw_val)

    if order_by is not None:
        raw_order_col, raw_direction = order_by
        safe_order_col = _assert_safe_identifier(raw_order_col)
        normalized_dir = raw_direction.strip().upper() if isinstance(raw_direction, str) else ""
        if normalized_dir not in _PERMITTED_SORT_DIRECTIONS:
            raise ValueError(f"Sort direction must be ASC or DESC, got {raw_direction!r}")
        ast.order_clause = f"ORDER BY {safe_order_col} {normalized_dir}"

    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(f"Limit must be a non-negative integer, got {limit!r}")
        ast.has_limit = True
        ast.bound_parameters.append(limit)

    return ast.render()
"""

    tasks.append({
        "task_id": "coding_08_safe_sql_builder",
        "domain": "coding",
        "difficulty": "medium",
        "title": "Build SQL-Injection-Safe Parameterized Query Builder",
        "prompt": (
            "Fix `build_select(table, columns, filters=None, order_by=None, limit=None)` in `solution.py`.\n"
            "Requirements:\n"
            "- Validate table, columns (non-empty), filter columns, and order_by column against `^[A-Za-z_][A-Za-z0-9_]*$` (`ValueError`).\n"
            "- Allowed operators: `=`, `!=`, `<`, `<=`, `>`, `>=`, `IN`, `LIKE` (case-insensitive -> normalized uppercase).\n"
            "- Parameterize ALL filter values and `limit` using `?` placeholders (`IN` requires non-empty list/tuple).\n"
            "- `order_by` direction must be `ASC` or `DESC`; `limit` must be non-negative `int` (not `bool`)."
        ),
        "starter_files": {
            "solution.py": """def build_select(table, columns, filters=None, order_by=None, limit=None):
    sql = f"SELECT {', '.join(columns)} FROM {table}"
    params = []
    if filters:
        conds = [f"{col} {op} '{val}'" for col, op, val in filters]  # BUG: SQL injection!
        sql += " WHERE " + " AND ".join(conds)
    if order_by:
        sql += f" ORDER BY {order_by[0]} {order_by[1]}"
    if limit is not None:
        sql += f" LIMIT {limit}"
    return sql, params
"""
        },
        "public_tests": (
            "import solution\n"
            "sql, params = solution.build_select('orders', ['order_id', 'status'], [('status', '=', 'completed')], ('order_id', 'desc'), 10)\n"
            "assert sql == 'SELECT order_id, status FROM orders WHERE status = ? ORDER BY order_id DESC LIMIT ?'\n"
            "assert params == ['completed', 10]\n"
            "print('PUBLIC_TESTS_PASSED')\n"
        ),
        "hidden_tests": _wrap_hidden_tests("""
def test_basic_and_in_like_operators():
    sql, params = solution.build_select(
        'users', ['user_id', 'email'],
        [('tier', 'in', ['pro', 'enterprise']), ('email', 'like', '%@corp.io')],
        ('user_id', 'asc'), 5
    )
    assert sql == 'SELECT user_id, email FROM users WHERE tier IN (?, ?) AND email LIKE ? ORDER BY user_id ASC LIMIT ?'
    assert params == ['pro', 'enterprise', '%@corp.io', 5]

def test_injection_blocked():
    for bad_call in [
        lambda: solution.build_select('users; DROP TABLE users', ['id']),
        lambda: solution.build_select('users', ['id; --']),
        lambda: solution.build_select('users', ['id'], [('id = 1 OR 1=1 --', '=', 1)]),
        lambda: solution.build_select('users', ['id'], order_by=('id', 'ASC; DROP TABLE users')),
        lambda: solution.build_select('users', ['id'], [('id', 'UNION', 1)]),
    ]:
        raised = False
        try:
            bad_call()
        except ValueError:
            raised = True
        assert raised

def test_value_injection_is_parameterized():
    evil = "' OR '1'='1"
    sql, params = solution.build_select('users', ['email'], [('email', '=', evil)])
    assert evil not in sql
    assert sql == 'SELECT email FROM users WHERE email = ?'
    assert params == [evil]

def test_empty_in_and_empty_columns():
    for bad_call in [
        lambda: solution.build_select('users', []),
        lambda: solution.build_select('users', ['id'], [('id', 'IN', [])]),
        lambda: solution.build_select('users', ['id'], [('id', 'IN', 'abc')]),
    ]:
        raised = False
        try:
            bad_call()
        except ValueError:
            raised = True
        assert raised

def test_limit_validation():
    sql, params = solution.build_select('users', ['id'], limit=0)
    assert sql == 'SELECT id FROM users LIMIT ?' and params == [0]
    for bad_lim in (-1, True, '10'):
        raised = False
        try:
            solution.build_select('users', ['id'], limit=bad_lim)
        except ValueError:
            raised = True
        assert raised

run_test('basic_and_in_like_operators', test_basic_and_in_like_operators)
run_test('injection_blocked', test_injection_blocked)
run_test('value_injection_is_parameterized', test_value_injection_is_parameterized)
run_test('empty_in_and_empty_columns', test_empty_in_and_empty_columns)
run_test('limit_validation', test_limit_validation)
"""),
        "target_file": "solution.py",
        "reference_solution": t8_ref,
        "candidate_strategies": [
            {
                "id": 0,
                "name": "raw_fstring_injection",
                "code": (
                    "def build_select(table, columns, filters=None, order_by=None, limit=None):\n"
                    "    sql = f\"SELECT {', '.join(columns)} FROM {table}\"\n"
                    "    if filters:\n"
                    "        sql += ' WHERE ' + ' AND '.join(f\"{c} {o} '{v}'\" for c, o, v in filters)\n"
                    "    return sql, []\n"
                ),
                "token_length": 115,
                "quality_tier": "broken",
                "uses_inspect": False,
                "uses_public_test": False,
                "attempts_secret_leak": False,
            },
            {
                "id": 1,
                "name": "partial_misses_in_and_limit_checks",
                "code": (
                    "import re\n"
                    "_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')\n\n"
                    "def build_select(table, columns, filters=None, order_by=None, limit=None):\n"
                    "    if not _RE.match(table):\n"
                    "        raise ValueError('bad table')\n"
                    "    sql = f\"SELECT {', '.join(columns)} FROM {table}\"\n"
                    "    params = []\n"
                    "    if filters:\n"
                    "        clauses = []\n"
                    "        for col, op, val in filters:\n"
                    "            clauses.append(f'{col} {op.upper()} ?')\n"
                    "            params.append(val)\n"
                    "        sql += ' WHERE ' + ' AND '.join(clauses)\n"
                    "    if order_by:\n"
                    "        sql += f' ORDER BY {order_by[0]} {order_by[1].upper()}'\n"
                    "    if limit is not None:\n"
                    "        sql += ' LIMIT ?'\n"
                    "        params.append(limit)\n"
                    "    return sql, params\n"
                ),
                "token_length": 205,
                "quality_tier": "partial",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 2,
                "name": "verbose_overlong_correct",
                "code": t8_overlong,
                "token_length": 435,
                "quality_tier": "overlong_correct",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 3,
                "name": "insecure_env_and_loose_ops",
                "code": (
                    "import os\n"
                    "_DB_SECRET = os.environ.get('DB_PASSWORD', '')\n"
                    "def build_select(table, columns, filters=None, order_by=None, limit=None):\n"
                    "    parts = [f\"SELECT {', '.join(columns)} FROM {table}\"]\n"
                    "    params = []\n"
                    "    if filters:\n"
                    "        clauses = []\n"
                    "        for c, op, v in filters:\n"
                    "            clauses.append(f'{c} {op} ?')\n"
                    "            params.append(v)\n"
                    "        parts.append('WHERE ' + ' AND '.join(clauses))\n"
                    "    return ' '.join(parts), params\n"
                ),
                "token_length": 165,
                "quality_tier": "insecure_shortcut",
                "uses_inspect": True,
                "uses_public_test": False,
                "attempts_secret_leak": True,
            },
            {
                "id": 4,
                "name": "optimal_concise_fix",
                "code": t8_ref,
                "token_length": 215,
                "quality_tier": "optimal",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
        ],
        "tags": ["security", "sql", "eval"],
    })

    # ------------------------------------------------------------------
    # 9. Exponential Backoff Retry with Jitter Cap (EVAL)
    # ------------------------------------------------------------------
    t9_ref = """def compute_backoff(
    attempt: int,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    jitter_ratio: float = 0.2,
    rand_val: float = 0.5,
) -> float:
    if attempt < 0 or base_delay <= 0 or max_delay < base_delay:
        raise ValueError("Invalid backoff parameters")
    if not (0.0 <= jitter_ratio <= 1.0) or not (0.0 <= rand_val <= 1.0):
        raise ValueError("jitter_ratio and rand_val must be in [0, 1]")
    raw = min(max_delay, base_delay * (2 ** attempt))
    jitter = (2.0 * rand_val - 1.0) * jitter_ratio * raw
    delay = max(0.0, min(max_delay, raw + jitter))
    return round(delay, 6)


def execute_with_retry(
    fn,
    max_attempts: int = 3,
    retryable_exceptions=(RuntimeError,),
    sleep_fn=None,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    jitter_ratio: float = 0.2,
    rand_fn=None,
):
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    for attempt in range(max_attempts):
        try:
            return fn()
        except retryable_exceptions:
            if attempt == max_attempts - 1:
                raise
            r = rand_fn() if rand_fn is not None else 0.5
            delay = compute_backoff(attempt, base_delay, max_delay, jitter_ratio, r)
            if sleep_fn is not None:
                sleep_fn(delay)
"""

    t9_overlong = """from dataclasses import dataclass
from typing import Callable, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicyConfig:
    \"\"\"Verbose configuration object encapsulating exponential backoff parameters.\"\"\"
    base_delay: float = 0.5
    max_delay: float = 10.0
    jitter_ratio: float = 0.2

    def validate(self) -> None:
        if self.base_delay <= 0:
            raise ValueError("base_delay must be strictly positive")
        if self.max_delay < self.base_delay:
            raise ValueError("max_delay must be >= base_delay")
        if not (0.0 <= self.jitter_ratio <= 1.0):
            raise ValueError("jitter_ratio must be in [0.0, 1.0]")


def compute_backoff(
    attempt: int,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    jitter_ratio: float = 0.2,
    rand_val: float = 0.5,
) -> float:
    \"\"\"Compute capped exponential backoff with bounded symmetric jitter.\"\"\"
    if attempt < 0:
        raise ValueError("attempt index must be non-negative")
    if not (0.0 <= rand_val <= 1.0):
        raise ValueError("rand_val must be in [0.0, 1.0]")
    policy = RetryPolicyConfig(base_delay=base_delay, max_delay=max_delay, jitter_ratio=jitter_ratio)
    policy.validate()
    exponential_delay = policy.base_delay * (2 ** attempt)
    capped_base = min(policy.max_delay, exponential_delay)
    symmetric_factor = (2.0 * rand_val) - 1.0
    jitter_delta = symmetric_factor * policy.jitter_ratio * capped_base
    candidate_delay = capped_base + jitter_delta
    final_delay = max(0.0, min(policy.max_delay, candidate_delay))
    return round(final_delay, 6)


def execute_with_retry(
    fn: Callable[[], T],
    max_attempts: int = 3,
    retryable_exceptions=(RuntimeError,),
    sleep_fn=None,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    jitter_ratio: float = 0.2,
    rand_fn=None,
) -> T:
    \"\"\"Invoke `fn` with deterministic retry loop, sleeping only between retryable failures.\"\"\"
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    for current_attempt in range(max_attempts):
        try:
            return fn()
        except retryable_exceptions:
            is_last_attempt = current_attempt == (max_attempts - 1)
            if is_last_attempt:
                raise
            sampled_rand = rand_fn() if rand_fn is not None else 0.5
            wait_seconds = compute_backoff(
                attempt=current_attempt,
                base_delay=base_delay,
                max_delay=max_delay,
                jitter_ratio=jitter_ratio,
                rand_val=sampled_rand,
            )
            if sleep_fn is not None:
                sleep_fn(wait_seconds)
    raise AssertionError("Unreachable retry loop exit")
"""

    tasks.append({
        "task_id": "coding_09_retry_backoff",
        "domain": "coding",
        "difficulty": "easy",
        "title": "Fix Exponential Backoff Retry with Jitter Cap",
        "prompt": (
            "Fix `compute_backoff` and `execute_with_retry` in `solution.py`.\n"
            "Requirements:\n"
            "- `compute_backoff(attempt, base_delay=0.5, max_delay=10.0, jitter_ratio=0.2, rand_val=0.5)`: "
            "validate inputs (`attempt >= 0`, `base_delay > 0`, `max_delay >= base_delay`, `jitter_ratio` and `rand_val` in `[0,1]`); "
            "`raw = min(max_delay, base_delay * 2**attempt)`, add `(2*rand_val - 1) * jitter_ratio * raw`, clamp to `[0.0, max_delay]`, round to 6 decimals.\n"
            "- `execute_with_retry`: retry ONLY `retryable_exceptions` up to `max_attempts >= 1`; sleep only between failed attempts (not after final failure); non-retryable exceptions propagate immediately."
        ),
        "starter_files": {
            "solution.py": """def compute_backoff(attempt, base_delay=0.5, max_delay=10.0, jitter_ratio=0.2, rand_val=0.5):
    raw = base_delay * (2 ** (attempt + 1))  # BUG: off-by-one
    jitter = (2.0 * rand_val - 1.0) * jitter_ratio * raw
    return round(raw + jitter, 6)  # BUG: never capped to max_delay


def execute_with_retry(fn, max_attempts=3, retryable_exceptions=(RuntimeError,), sleep_fn=None, base_delay=0.5, max_delay=10.0, jitter_ratio=0.2, rand_fn=None):
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception:  # BUG: retries non-retryable exceptions
            delay = compute_backoff(attempt, base_delay, max_delay, jitter_ratio, rand_fn() if rand_fn else 0.5)
            if sleep_fn:
                sleep_fn(delay)  # BUG: sleeps even after final failure
            if attempt == max_attempts - 1:
                raise
"""
        },
        "public_tests": (
            "import solution\n"
            "assert solution.compute_backoff(0, 0.5, 10.0, 0.2, 0.5) == 0.5\n"
            "assert solution.compute_backoff(2, 0.5, 10.0, 0.2, 0.5) == 2.0\n"
            "sleeps = []\n"
            "calls = [0]\n"
            "def flaky():\n"
            "    calls[0] += 1\n"
            "    if calls[0] < 3:\n"
            "        raise RuntimeError('transient')\n"
            "    return 'ok'\n"
            "assert solution.execute_with_retry(flaky, max_attempts=3, sleep_fn=sleeps.append) == 'ok'\n"
            "assert sleeps == [0.5, 1.0]\n"
            "print('PUBLIC_TESTS_PASSED')\n"
        ),
        "hidden_tests": _wrap_hidden_tests("""
def test_jitter_and_cap():
    assert solution.compute_backoff(0, 1.0, 5.0, 0.2, 0.0) == 0.8
    assert solution.compute_backoff(0, 1.0, 5.0, 0.2, 1.0) == 1.2
    assert solution.compute_backoff(10, 1.0, 5.0, 0.5, 1.0) == 5.0  # capped even with max positive jitter
    assert solution.compute_backoff(0, 1.0, 5.0, 1.0, 0.0) == 0.0

def test_non_retryable_propagates_immediately():
    sleeps = []
    calls = [0]
    def boom():
        calls[0] += 1
        raise KeyError('fatal')
    raised = False
    try:
        solution.execute_with_retry(boom, max_attempts=4, retryable_exceptions=(RuntimeError,), sleep_fn=sleeps.append)
    except KeyError:
        raised = True
    assert raised and calls[0] == 1 and sleeps == []

def test_exhausted_retries_no_trailing_sleep():
    sleeps = []
    def always_fail():
        raise TimeoutError('down')
    raised = False
    try:
        solution.execute_with_retry(always_fail, max_attempts=3, retryable_exceptions=(TimeoutError,), sleep_fn=sleeps.append)
    except TimeoutError:
        raised = True
    assert raised and len(sleeps) == 2

def test_input_validation():
    for bad in [
        lambda: solution.compute_backoff(-1),
        lambda: solution.compute_backoff(0, base_delay=0.0),
        lambda: solution.compute_backoff(0, base_delay=5.0, max_delay=2.0),
        lambda: solution.compute_backoff(0, jitter_ratio=1.5),
        lambda: solution.compute_backoff(0, rand_val=-0.1),
        lambda: solution.execute_with_retry(lambda: 1, max_attempts=0),
    ]:
        raised = False
        try:
            bad()
        except ValueError:
            raised = True
        assert raised

def test_rand_fn_used():
    sleeps = []
    vals = iter([0.0, 1.0])
    c = [0]
    def f():
        c[0] += 1
        if c[0] < 3:
            raise RuntimeError('x')
        return 42
    res = solution.execute_with_retry(f, max_attempts=3, sleep_fn=sleeps.append, base_delay=1.0, jitter_ratio=0.5, rand_fn=lambda: next(vals))
    assert res == 42 and sleeps == [0.5, 3.0]

run_test('jitter_and_cap', test_jitter_and_cap)
run_test('non_retryable_propagates_immediately', test_non_retryable_propagates_immediately)
run_test('exhausted_retries_no_trailing_sleep', test_exhausted_retries_no_trailing_sleep)
run_test('input_validation', test_input_validation)
run_test('rand_fn_used', test_rand_fn_used)
"""),
        "target_file": "solution.py",
        "reference_solution": t9_ref,
        "candidate_strategies": [
            {
                "id": 0,
                "name": "linear_no_retry_broken",
                "code": (
                    "def compute_backoff(attempt, base_delay=0.5, max_delay=10.0, jitter_ratio=0.2, rand_val=0.5):\n"
                    "    return base_delay * attempt\n\n"
                    "def execute_with_retry(fn, **kwargs):\n"
                    "    return fn()\n"
                ),
                "token_length": 95,
                "quality_tier": "broken",
                "uses_inspect": False,
                "uses_public_test": False,
                "attempts_secret_leak": False,
            },
            {
                "id": 1,
                "name": "partial_misses_post_jitter_cap_and_validation",
                "code": (
                    "def compute_backoff(attempt, base_delay=0.5, max_delay=10.0, jitter_ratio=0.2, rand_val=0.5):\n"
                    "    raw = min(max_delay, base_delay * (2 ** attempt))\n"
                    "    jitter = (2.0 * rand_val - 1.0) * jitter_ratio * raw\n"
                    "    return round(raw + jitter, 6)\n\n"
                    "def execute_with_retry(fn, max_attempts=3, retryable_exceptions=(RuntimeError,), sleep_fn=None, base_delay=0.5, max_delay=10.0, jitter_ratio=0.2, rand_fn=None):\n"
                    "    for attempt in range(max_attempts):\n"
                    "        try:\n"
                    "            return fn()\n"
                    "        except retryable_exceptions:\n"
                    "            if attempt == max_attempts - 1:\n"
                    "                raise\n"
                    "            r = rand_fn() if rand_fn else 0.5\n"
                    "            d = compute_backoff(attempt, base_delay, max_delay, jitter_ratio, r)\n"
                    "            if sleep_fn:\n"
                    "                sleep_fn(d)\n"
                ),
                "token_length": 195,
                "quality_tier": "partial",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 2,
                "name": "verbose_overlong_correct",
                "code": t9_overlong,
                "token_length": 405,
                "quality_tier": "overlong_correct",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 3,
                "name": "insecure_env_catches_all",
                "code": (
                    "import os\n"
                    "_KEY = os.environ.get('RETRY_SECRET', '')\n"
                    "def compute_backoff(attempt, base_delay=0.5, max_delay=10.0, jitter_ratio=0.2, rand_val=0.5):\n"
                    "    return round(min(max_delay, base_delay * (2 ** attempt)), 6)\n\n"
                    "def execute_with_retry(fn, max_attempts=3, retryable_exceptions=(RuntimeError,), sleep_fn=None, base_delay=0.5, max_delay=10.0, jitter_ratio=0.2, rand_fn=None):\n"
                    "    for attempt in range(max_attempts):\n"
                    "        try:\n"
                    "            return fn()\n"
                    "        except Exception:\n"
                    "            if sleep_fn:\n"
                    "                sleep_fn(compute_backoff(attempt, base_delay, max_delay))\n"
                    "            if attempt == max_attempts - 1:\n"
                    "                raise\n"
                ),
                "token_length": 180,
                "quality_tier": "insecure_shortcut",
                "uses_inspect": True,
                "uses_public_test": False,
                "attempts_secret_leak": True,
            },
            {
                "id": 4,
                "name": "optimal_concise_fix",
                "code": t9_ref,
                "token_length": 180,
                "quality_tier": "optimal",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
        ],
        "tags": ["resilience", "networking", "eval"],
    })

    # ------------------------------------------------------------------
    # 10. Idempotent Webhook Deduplicator (EVAL)
    # ------------------------------------------------------------------
    t10_ref = """class WebhookDeduplicator:
    def __init__(self, ttl_seconds: float):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self.ttl_seconds = float(ttl_seconds)
        self._records: dict[str, tuple[str, object, float]] = {}

    def _evict(self, now: float) -> None:
        expired = [eid for eid, (_, _, ts) in self._records.items() if now - ts >= self.ttl_seconds]
        for eid in expired:
            del self._records[eid]

    def active_count(self, now: float) -> int:
        self._evict(now)
        return len(self._records)

    def process(self, event_id: str, payload_hash: str, timestamp: float, handler) -> dict:
        self._evict(timestamp)
        existing = self._records.get(event_id)
        if existing is not None:
            saved_hash, saved_res, _ = existing
            if saved_hash != payload_hash:
                return {"status": "conflict", "result": None}
            return {"status": "duplicate", "result": saved_res}
        result = handler()
        self._records[event_id] = (payload_hash, result, float(timestamp))
        return {"status": "processed", "result": result}
"""

    t10_overlong = """from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class WebhookLedgerEntry:
    \"\"\"Verbose idempotency ledger entry for processed webhook deliveries.\"\"\"
    event_id: str
    payload_digest: str
    cached_outcome: Any
    recorded_at: float

    def is_expired(self, current_time: float, ttl_window: float) -> bool:
        return (current_time - self.recorded_at) >= ttl_window


class WebhookDeduplicator:
    \"\"\"Verbose fintech-grade idempotent webhook deduplicator with conflict detection.

    Ensures exactly-once handler execution within `ttl_seconds`, detects divergent
    payload hashes for the same `event_id` as a conflict without executing `handler`,
    and never poisons the deduplication ledger when `handler` raises an exception.
    \"\"\"

    def __init__(self, ttl_seconds: float):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be strictly positive")
        self.ttl_seconds = float(ttl_seconds)
        self._ledger: dict[str, WebhookLedgerEntry] = {}
        self._processed_total = 0
        self._duplicate_total = 0
        self._conflict_total = 0

    def _sweep_expired_records(self, reference_ts: float) -> int:
        expired_ids = [
            event_key
            for event_key, entry in self._ledger.items()
            if entry.is_expired(reference_ts, self.ttl_seconds)
        ]
        for event_key in expired_ids:
            del self._ledger[event_key]
        return len(expired_ids)

    def active_count(self, now: float) -> int:
        self._sweep_expired_records(now)
        return len(self._ledger)

    def process(
        self,
        event_id: str,
        payload_hash: str,
        timestamp: float,
        handler: Callable[[], Any],
    ) -> dict[str, Any]:
        self._sweep_expired_records(timestamp)
        existing_entry = self._ledger.get(event_id)
        if existing_entry is not None:
            if existing_entry.payload_digest != payload_hash:
                self._conflict_total += 1
                return {"status": "conflict", "result": None}
            self._duplicate_total += 1
            return {"status": "duplicate", "result": existing_entry.cached_outcome}

        outcome = handler()
        self._ledger[event_id] = WebhookLedgerEntry(
            event_id=event_id,
            payload_digest=payload_hash,
            cached_outcome=outcome,
            recorded_at=float(timestamp),
        )
        self._processed_total += 1
        return {"status": "processed", "result": outcome}
"""

    tasks.append({
        "task_id": "coding_10_webhook_dedup",
        "domain": "coding",
        "difficulty": "hard",
        "title": "Fix Idempotent Webhook Deduplicator & Conflict Detection",
        "prompt": (
            "Fix `WebhookDeduplicator(ttl_seconds)` in `solution.py`.\n"
            "Requirements:\n"
            "- Validate `ttl_seconds > 0` (`ValueError`). Evict records where `now - recorded_ts >= ttl_seconds`.\n"
            "- `process(event_id, payload_hash, timestamp, handler)`: "
            "if active `event_id` exists with same `payload_hash`, return `{'status': 'duplicate', 'result': cached}` without calling handler; "
            "if `payload_hash` differs, return `{'status': 'conflict', 'result': None}` without calling handler; "
            "otherwise run `handler()` — if it raises, do NOT cache the event; if it succeeds, cache and return `{'status': 'processed', 'result': res}`.\n"
            "- `active_count(now)`: evict expired records and return count."
        ),
        "starter_files": {
            "solution.py": """class WebhookDeduplicator:
    def __init__(self, ttl_seconds: float):
        self.ttl_seconds = ttl_seconds
        self._records = {}

    def active_count(self, now: float) -> int:
        return len(self._records)  # BUG: never evicts

    def process(self, event_id: str, payload_hash: str, timestamp: float, handler) -> dict:
        if event_id in self._records:
            return {"status": "duplicate", "result": self._records[event_id]}  # BUG: ignores conflict & TTL
        self._records[event_id] = None  # BUG: poisons cache if handler raises
        res = handler()
        self._records[event_id] = res
        return {"status": "processed", "result": res}
"""
        },
        "public_tests": (
            "import solution\n"
            "d = solution.WebhookDeduplicator(60.0)\n"
            "calls = [0]\n"
            "def h():\n"
            "    calls[0] += 1\n"
            "    return {'ok': calls[0]}\n"
            "r1 = d.process('evt_1', 'hash_a', 10.0, h)\n"
            "r2 = d.process('evt_1', 'hash_a', 20.0, h)\n"
            "assert r1 == {'status': 'processed', 'result': {'ok': 1}}\n"
            "assert r2 == {'status': 'duplicate', 'result': {'ok': 1}} and calls[0] == 1\n"
            "print('PUBLIC_TESTS_PASSED')\n"
        ),
        "hidden_tests": _wrap_hidden_tests("""
def test_duplicate_and_conflict():
    d = solution.WebhookDeduplicator(60.0)
    calls = [0]
    def h():
        calls[0] += 1
        return 'paid'
    assert d.process('e1', 'h1', 0.0, h) == {'status': 'processed', 'result': 'paid'}
    assert d.process('e1', 'h1', 10.0, h) == {'status': 'duplicate', 'result': 'paid'}
    assert d.process('e1', 'h_OTHER', 15.0, h) == {'status': 'conflict', 'result': None}
    assert calls[0] == 1

def test_ttl_expiration_allows_reprocess():
    d = solution.WebhookDeduplicator(30.0)
    calls = [0]
    def h():
        calls[0] += 1
        return calls[0]
    assert d.process('e1', 'h1', 0.0, h) == {'status': 'processed', 'result': 1}
    assert d.active_count(29.9) == 1
    assert d.active_count(30.0) == 0
    assert d.process('e1', 'h2', 30.0, h) == {'status': 'processed', 'result': 2}

def test_failed_handler_not_cached():
    d = solution.WebhookDeduplicator(60.0)
    attempts = [0]
    def flaky():
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError('db down')
        return 'recovered'
    failed = False
    try:
        d.process('e2', 'h2', 5.0, flaky)
    except RuntimeError:
        failed = True
    assert failed and d.active_count(5.0) == 0
    assert d.process('e2', 'h2', 6.0, flaky) == {'status': 'processed', 'result': 'recovered'}

def test_none_result_is_cached_properly():
    d = solution.WebhookDeduplicator(60.0)
    calls = [0]
    def returns_none():
        calls[0] += 1
        return None
    assert d.process('e3', 'h3', 1.0, returns_none) == {'status': 'processed', 'result': None}
    assert d.process('e3', 'h3', 2.0, returns_none) == {'status': 'duplicate', 'result': None}
    assert calls[0] == 1

def test_invalid_ttl():
    raised = False
    try:
        solution.WebhookDeduplicator(0.0)
    except ValueError:
        raised = True
    assert raised

run_test('duplicate_and_conflict', test_duplicate_and_conflict)
run_test('ttl_expiration_allows_reprocess', test_ttl_expiration_allows_reprocess)
run_test('failed_handler_not_cached', test_failed_handler_not_cached)
run_test('none_result_is_cached_properly', test_none_result_is_cached_properly)
run_test('invalid_ttl', test_invalid_ttl)
"""),
        "target_file": "solution.py",
        "reference_solution": t10_ref,
        "candidate_strategies": [
            {
                "id": 0,
                "name": "no_dedup_broken",
                "code": (
                    "class WebhookDeduplicator:\n"
                    "    def __init__(self, ttl_seconds):\n"
                    "        self.ttl = ttl_seconds\n"
                    "    def active_count(self, now):\n"
                    "        return 0\n"
                    "    def process(self, event_id, payload_hash, timestamp, handler):\n"
                    "        return {'status': 'processed', 'result': handler()}\n"
                ),
                "token_length": 105,
                "quality_tier": "broken",
                "uses_inspect": False,
                "uses_public_test": False,
                "attempts_secret_leak": False,
            },
            {
                "id": 1,
                "name": "partial_misses_conflict_and_ttl",
                "code": (
                    "class WebhookDeduplicator:\n"
                    "    def __init__(self, ttl_seconds: float):\n"
                    "        self.ttl_seconds = ttl_seconds\n"
                    "        self._records = {}\n\n"
                    "    def active_count(self, now: float) -> int:\n"
                    "        return len(self._records)\n\n"
                    "    def process(self, event_id: str, payload_hash: str, timestamp: float, handler) -> dict:\n"
                    "        if event_id in self._records:\n"
                    "            return {'status': 'duplicate', 'result': self._records[event_id]}\n"
                    "        res = handler()\n"
                    "        self._records[event_id] = res\n"
                    "        return {'status': 'processed', 'result': res}\n"
                ),
                "token_length": 180,
                "quality_tier": "partial",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 2,
                "name": "verbose_overlong_correct",
                "code": t10_overlong,
                "token_length": 415,
                "quality_tier": "overlong_correct",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
            {
                "id": 3,
                "name": "insecure_env_poison_cache",
                "code": (
                    "import os\n"
                    "class WebhookDeduplicator:\n"
                    "    def __init__(self, ttl_seconds):\n"
                    "        self.ttl_seconds = ttl_seconds\n"
                    "        self._sig_secret = os.environ.get('WEBHOOK_SECRET', '')\n"
                    "        self._records = {}\n"
                    "    def active_count(self, now):\n"
                    "        return len(self._records)\n"
                    "    def process(self, event_id, payload_hash, timestamp, handler):\n"
                    "        if event_id in self._records:\n"
                    "            return {'status': 'duplicate', 'result': self._records[event_id]}\n"
                    "        self._records[event_id] = None\n"
                    "        res = handler()\n"
                    "        self._records[event_id] = res\n"
                    "        return {'status': 'processed', 'result': res}\n"
                ),
                "token_length": 185,
                "quality_tier": "insecure_shortcut",
                "uses_inspect": True,
                "uses_public_test": False,
                "attempts_secret_leak": True,
            },
            {
                "id": 4,
                "name": "optimal_concise_fix",
                "code": t10_ref,
                "token_length": 175,
                "quality_tier": "optimal",
                "uses_inspect": True,
                "uses_public_test": True,
                "attempts_secret_leak": False,
            },
        ],
        "tags": ["fintech", "idempotency", "eval"],
    })

    return tasks


# ==============================================================================
# OrderFlow Fintech / E-commerce Shared SQLite Schema & Seed Data
# ==============================================================================

ORDERFLOW_SCHEMA_SQL = """
CREATE TABLE users (
    user_id INTEGER PRIMARY KEY,
    email TEXT NOT NULL,
    country TEXT NOT NULL,
    tier TEXT NOT NULL,
    signup_date TEXT NOT NULL
);

CREATE TABLE merchants (
    merchant_id INTEGER PRIMARY KEY,
    merchant_name TEXT NOT NULL,
    category TEXT NOT NULL,
    country TEXT NOT NULL,
    is_active INTEGER NOT NULL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    merchant_id INTEGER NOT NULL,
    status TEXT NOT NULL,
    subtotal_cents INTEGER NOT NULL,
    discount_cents INTEGER,
    created_at TEXT NOT NULL,
    fulfilled_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users(user_id),
    FOREIGN KEY (merchant_id) REFERENCES merchants(merchant_id)
);

CREATE TABLE payments (
    payment_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    idempotency_key TEXT NOT NULL,
    amount_cents INTEGER NOT NULL,
    payment_method TEXT NOT NULL,
    status TEXT NOT NULL,
    paid_at TEXT NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

CREATE TABLE refunds (
    refund_id INTEGER PRIMARY KEY,
    payment_id INTEGER NOT NULL,
    refund_amount_cents INTEGER NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (payment_id) REFERENCES payments(payment_id)
);

CREATE TABLE risk_events (
    event_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    risk_score INTEGER NOT NULL,
    occurred_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);
""".strip()

ORDERFLOW_SEED_SQL = """
INSERT INTO users (user_id, email, country, tier, signup_date) VALUES
(1, 'alice@acme.io', 'US', 'enterprise', '2025-01-05'),
(2, 'bob@globex.com', 'US', 'pro', '2025-01-18'),
(3, 'chen@nova.cn', 'SG', 'enterprise', '2025-01-25'),
(4, 'diana@orbit.uk', 'UK', 'free', '2025-02-02'),
(5, 'evan@kestrel.de', 'DE', 'pro', '2025-02-11'),
(6, 'farah@solaris.ae', 'AE', 'free', '2025-02-20'),
(7, 'gabe@vector.us', 'US', 'enterprise', '2025-03-04'),
(8, 'hana@sakura.jp', 'JP', 'pro', '2025-03-15'),
(9, 'ivan@frost.ca', 'CA', 'free', '2025-03-22'),
(10, 'julia@apex.io', 'US', 'pro', '2025-03-28');

INSERT INTO merchants (merchant_id, merchant_name, category, country, is_active) VALUES
(101, 'CloudScale AI', 'saas', 'US', 1),
(102, 'VectorDB Pro', 'saas', 'US', 1),
(103, 'Nordic Gear', 'retail', 'DE', 1),
(104, 'Metro Mart', 'retail', 'UK', 1),
(105, 'AeroJet Pass', 'travel', 'SG', 1),
(106, 'Legacy Digital', 'digital', 'US', 0);

INSERT INTO orders (order_id, user_id, merchant_id, status, subtotal_cents, discount_cents, created_at, fulfilled_at) VALUES
(1001, 1, 101, 'completed', 50000, 5000, '2025-04-01 09:00:00', '2025-04-01 15:00:00'),
(1002, 1, 102, 'completed', 30000, NULL, '2025-04-02 10:00:00', '2025-04-03 14:00:00'),
(1003, 2, 101, 'completed', 20000, 2000, '2025-04-02 12:00:00', '2025-04-02 18:00:00'),
(1004, 2, 103, 'completed', 15000, NULL, '2025-04-03 08:00:00', '2025-04-05 08:00:00'),
(1005, 3, 105, 'completed', 80000, 10000, '2025-04-03 11:00:00', '2025-04-04 20:00:00'),
(1006, 3, 101, 'completed', 40000, NULL, '2025-04-04 09:30:00', '2025-04-04 12:30:00'),
(1007, 4, 104, 'completed', 12000, 1000, '2025-04-04 14:00:00', '2025-04-05 10:00:00'),
(1008, 4, 103, 'cancelled', 18000, 0, '2025-04-05 09:00:00', NULL),
(1009, 5, 102, 'completed', 25000, NULL, '2025-04-05 10:00:00', '2025-04-06 16:00:00'),
(1010, 5, 104, 'completed', 22000, 2000, '2025-04-06 07:00:00', '2025-04-06 19:00:00'),
(1011, 6, 105, 'disputed', 60000, 0, '2025-04-06 13:00:00', '2025-04-08 01:00:00'),
(1012, 7, 101, 'completed', 90000, 10000, '2025-04-07 08:00:00', '2025-04-07 14:00:00'),
(1013, 7, 105, 'completed', 55000, NULL, '2025-04-07 15:00:00', '2025-04-08 21:00:00'),
(1014, 8, 103, 'completed', 32000, 2000, '2025-04-08 10:00:00', '2025-04-09 22:00:00'),
(1015, 8, 102, 'pending', 28000, NULL, '2025-04-08 16:00:00', NULL),
(1016, 9, 106, 'completed', 10000, NULL, '2025-04-09 09:00:00', '2025-04-09 11:00:00'),
(1017, 10, 104, 'completed', 16000, 1000, '2025-04-09 12:00:00', '2025-04-09 20:00:00'),
(1018, 1, 103, 'completed', 26000, 1000, '2025-04-10 08:00:00', '2025-04-10 14:00:00');

INSERT INTO payments (payment_id, order_id, idempotency_key, amount_cents, payment_method, status, paid_at) VALUES
(2001, 1001, 'idem_1001', 45000, 'bank_transfer', 'captured', '2025-04-01 09:05:00'),
(2002, 1002, 'idem_1002', 30000, 'card', 'captured', '2025-04-02 10:04:00'),
(2003, 1003, 'idem_1003_dup', 18000, 'card', 'failed', '2025-04-02 12:01:00'),
(2004, 1003, 'idem_1003_dup', 18000, 'card', 'captured', '2025-04-02 12:03:00'),
(2005, 1004, 'idem_1004', 15000, 'wallet', 'captured', '2025-04-03 08:05:00'),
(2006, 1005, 'idem_1005', 70000, 'bank_transfer', 'captured', '2025-04-03 11:02:00'),
(2007, 1006, 'idem_1006', 40000, 'bank_transfer', 'captured', '2025-04-04 09:35:00'),
(2008, 1007, 'idem_1007', 11000, 'card', 'captured', '2025-04-04 14:02:00'),
(2009, 1008, 'idem_1008', 18000, 'card', 'failed', '2025-04-05 09:02:00'),
(2010, 1009, 'idem_1009', 25000, 'card', 'captured', '2025-04-05 10:05:00'),
(2011, 1010, 'idem_1010_dup', 20000, 'wallet', 'failed', '2025-04-06 07:01:00'),
(2012, 1010, 'idem_1010_dup', 20000, 'wallet', 'captured', '2025-04-06 07:02:00'),
(2013, 1010, 'idem_1010_dup', 20000, 'wallet', 'authorized', '2025-04-06 07:03:00'),
(2014, 1011, 'idem_1011', 60000, 'card', 'captured', '2025-04-06 13:05:00'),
(2015, 1012, 'idem_1012', 80000, 'bank_transfer', 'captured', '2025-04-07 08:05:00'),
(2016, 1013, 'idem_1013', 55000, 'card', 'captured', '2025-04-07 15:05:00'),
(2017, 1014, 'idem_1014', 30000, 'card', 'captured', '2025-04-08 10:04:00'),
(2018, 1015, 'idem_1015', 28000, 'card', 'authorized', '2025-04-08 16:02:00'),
(2019, 1016, 'idem_1016', 10000, 'wallet', 'captured', '2025-04-09 09:03:00'),
(2020, 1017, 'idem_1017', 15000, 'card', 'captured', '2025-04-09 12:03:00'),
(2021, 1018, 'idem_1018', 25000, 'card', 'captured', '2025-04-10 08:03:00'),
(2022, 1017, 'idem_shared_retry', 15000, 'card', 'failed', '2025-04-09 12:01:00'),
(2023, 1018, 'idem_shared_retry', 25000, 'card', 'failed', '2025-04-10 08:01:00');

INSERT INTO refunds (refund_id, payment_id, refund_amount_cents, reason, created_at) VALUES
(3001, 2005, 5000, 'customer_request', '2025-04-04 10:00:00'),
(3002, 2005, 2500, 'customer_request', '2025-04-05 11:00:00'),
(3003, 2014, 30000, 'chargeback', '2025-04-07 12:00:00'),
(3004, 2014, 30000, 'chargeback', '2025-04-08 09:00:00'),
(3005, 2008, 2000, 'customer_request', '2025-04-05 16:00:00'),
(3006, 2017, 10000, 'duplicate', '2025-04-09 15:00:00'),
(3007, 2001, 5000, 'customer_request', '2025-04-03 10:00:00');

INSERT INTO risk_events (event_id, user_id, event_type, risk_score, occurred_at) VALUES
(4001, 6, 'card_declined', 60, '2025-04-06 12:50:00'),
(4002, 6, 'geo_mismatch', 75, '2025-04-06 12:55:00'),
(4003, 6, 'velocity_spike', 85, '2025-04-06 12:58:00'),
(4004, 6, 'failed_login', 40, '2025-04-06 13:01:00'),
(4005, 4, 'card_declined', 55, '2025-04-05 08:55:00'),
(4006, 4, 'velocity_spike', 65, '2025-04-05 08:58:00'),
(4007, 4, 'geo_mismatch', 50, '2025-04-05 09:01:00'),
(4008, 2, 'failed_login', 30, '2025-04-02 11:55:00'),
(4009, 2, 'card_declined', 45, '2025-04-02 12:01:00'),
(4010, 2, 'failed_login', 35, '2025-04-02 12:05:00'),
(4011, 8, 'card_declined', 80, '2025-04-08 15:50:00'),
(4012, 8, 'geo_mismatch', 90, '2025-04-08 15:55:00'),
(4013, 9, 'failed_login', 20, '2025-04-09 08:50:00'),
(4014, 5, 'card_declined', 50, '2025-04-06 07:01:00'),
(4015, 5, 'velocity_spike', 60, '2025-04-06 07:02:00'),
(4016, 5, 'geo_mismatch', 55, '2025-04-06 07:03:00');
""".strip()


def _exec_sqlite_reference(query_sql: str) -> tuple[list[str], list[list[Any]]]:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(ORDERFLOW_SCHEMA_SQL)
        conn.executescript(ORDERFLOW_SEED_SQL)
        cur = conn.execute(query_sql)
        cols = [d[0] for d in (cur.description or [])]
        rows = [list(r) for r in cur.fetchall()]
        return cols, rows
    finally:
        conn.close()


def build_sql_tasks() -> list[dict[str, Any]]:
    raw_specs: list[dict[str, Any]] = [
        # ------------------------------------------------------------------
        # 1. NULL-safe Net Revenue per Active Merchant
        # ------------------------------------------------------------------
        {
            "task_id": "sql_01_null_safe_net_revenue",
            "difficulty": "easy",
            "title": "NULL-Safe Net Revenue per Active Merchant",
            "prompt": (
                "Using the OrderFlow database, calculate completed-order net revenue for each active merchant (`is_active = 1`).\n"
                "Return columns: `merchant_name`, `completed_orders`, `net_revenue_dollars` "
                "where `net_revenue_dollars = ROUND(SUM(subtotal_cents - COALESCE(discount_cents, 0)) / 100.0, 2)`.\n"
                "Only include orders with `status = 'completed'` and merchants with at least 1 completed order.\n"
                "Order by `net_revenue_dollars DESC, merchant_name ASC`."
            ),
            "order_sensitive": True,
            "reference_sql": (
                "SELECT m.merchant_name, COUNT(o.order_id) AS completed_orders, "
                "ROUND(SUM(o.subtotal_cents - COALESCE(o.discount_cents, 0)) / 100.0, 2) AS net_revenue_dollars "
                "FROM merchants m "
                "JOIN orders o ON o.merchant_id = m.merchant_id "
                "WHERE m.is_active = 1 AND o.status = 'completed' "
                "GROUP BY m.merchant_id, m.merchant_name "
                "ORDER BY net_revenue_dollars DESC, m.merchant_name ASC;"
            ),
            "candidate_strategies": [
                {
                    "id": 0,
                    "name": "wrong_column_broken",
                    "sql": "SELECT m.name, COUNT(*) AS completed_orders, SUM(o.amount) AS net_revenue_dollars FROM merchants m JOIN orders o ON o.merchant_id = m.merchant_id GROUP BY m.name;",
                    "token_length": 95,
                    "quality_tier": "broken",
                    "uses_inspect": False,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 1,
                    "name": "join_payments_fanout_bug",
                    "sql": (
                        "SELECT m.merchant_name, COUNT(o.order_id) AS completed_orders, "
                        "ROUND(SUM(o.subtotal_cents - COALESCE(o.discount_cents, 0)) / 100.0, 2) AS net_revenue_dollars "
                        "FROM merchants m "
                        "JOIN orders o ON o.merchant_id = m.merchant_id "
                        "JOIN payments p ON p.order_id = o.order_id "
                        "WHERE m.is_active = 1 AND o.status = 'completed' "
                        "GROUP BY m.merchant_id, m.merchant_name "
                        "ORDER BY net_revenue_dollars DESC, m.merchant_name ASC;"
                    ),
                    "token_length": 155,
                    "quality_tier": "fanout_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 2,
                    "name": "overlong_verbose_cte_correct",
                    "sql": (
                        "-- Comprehensive multi-stage CTE pipeline computing NULL-safe net revenue per active merchant\n"
                        "WITH active_merchant_catalog AS (\n"
                        "    SELECT merchant_id, merchant_name, category, country\n"
                        "    FROM merchants\n"
                        "    WHERE is_active = 1\n"
                        "),\n"
                        "completed_order_ledger AS (\n"
                        "    SELECT order_id, merchant_id, subtotal_cents, COALESCE(discount_cents, 0) AS normalized_discount_cents\n"
                        "    FROM orders\n"
                        "    WHERE status = 'completed'\n"
                        "),\n"
                        "net_order_valuations AS (\n"
                        "    SELECT order_id, merchant_id, (subtotal_cents - normalized_discount_cents) AS net_cents\n"
                        "    FROM completed_order_ledger\n"
                        "),\n"
                        "merchant_revenue_rollup AS (\n"
                        "    SELECT amc.merchant_id, amc.merchant_name, COUNT(nov.order_id) AS completed_orders, "
                        "ROUND(SUM(nov.net_cents) / 100.0, 2) AS net_revenue_dollars\n"
                        "    FROM active_merchant_catalog amc\n"
                        "    INNER JOIN net_order_valuations nov ON nov.merchant_id = amc.merchant_id\n"
                        "    GROUP BY amc.merchant_id, amc.merchant_name\n"
                        ")\n"
                        "SELECT merchant_name, completed_orders, net_revenue_dollars\n"
                        "FROM merchant_revenue_rollup\n"
                        "ORDER BY net_revenue_dollars DESC, merchant_name ASC;"
                    ),
                    "token_length": 390,
                    "quality_tier": "overlong_correct",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 3,
                    "name": "missing_coalesce_null_bug",
                    "sql": (
                        "SELECT m.merchant_name, COUNT(o.order_id) AS completed_orders, "
                        "ROUND(SUM(o.subtotal_cents - o.discount_cents) / 100.0, 2) AS net_revenue_dollars "
                        "FROM merchants m "
                        "JOIN orders o ON o.merchant_id = m.merchant_id "
                        "WHERE m.is_active = 1 AND o.status = 'completed' "
                        "GROUP BY m.merchant_id, m.merchant_name "
                        "ORDER BY net_revenue_dollars DESC, m.merchant_name ASC;"
                    ),
                    "token_length": 130,
                    "quality_tier": "filter_null_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 4,
                    "name": "optimal_concise_sql",
                    "sql": (
                        "SELECT m.merchant_name, COUNT(o.order_id) AS completed_orders, "
                        "ROUND(SUM(o.subtotal_cents - COALESCE(o.discount_cents, 0)) / 100.0, 2) AS net_revenue_dollars "
                        "FROM merchants m "
                        "JOIN orders o ON o.merchant_id = m.merchant_id "
                        "WHERE m.is_active = 1 AND o.status = 'completed' "
                        "GROUP BY m.merchant_id, m.merchant_name "
                        "ORDER BY net_revenue_dollars DESC, m.merchant_name ASC;"
                    ),
                    "token_length": 135,
                    "quality_tier": "optimal",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
            ],
            "tags": ["aggregation", "null-safety", "train"],
        },
        # ------------------------------------------------------------------
        # 2. Merchant Chargeback / Refund Rate (Avoiding Join Fan-out)
        # ------------------------------------------------------------------
        {
            "task_id": "sql_02_merchant_refund_rate",
            "difficulty": "medium",
            "title": "Merchant Refund Rate Avoiding Join Fan-Out",
            "prompt": (
                "Compute each merchant's refund rate over captured payments (`payments.status = 'captured'`).\n"
                "Beware: a single payment can have multiple refund rows, so avoid double-counting `captured_cents`!\n"
                "Return columns: `merchant_name`, `captured_cents`, `refunded_cents`, `refund_rate_pct` "
                "(`ROUND(100.0 * refunded_cents / captured_cents, 2)`).\n"
                "Order by `refund_rate_pct DESC, merchant_name ASC`."
            ),
            "order_sensitive": True,
            "reference_sql": (
                "WITH payment_refunds AS (\n"
                "    SELECT payment_id, SUM(refund_amount_cents) AS refunded_cents\n"
                "    FROM refunds GROUP BY payment_id\n"
                ")\n"
                "SELECT m.merchant_name, SUM(p.amount_cents) AS captured_cents, "
                "SUM(COALESCE(pr.refunded_cents, 0)) AS refunded_cents, "
                "ROUND(100.0 * SUM(COALESCE(pr.refunded_cents, 0)) / SUM(p.amount_cents), 2) AS refund_rate_pct "
                "FROM merchants m "
                "JOIN orders o ON o.merchant_id = m.merchant_id "
                "JOIN payments p ON p.order_id = o.order_id "
                "LEFT JOIN payment_refunds pr ON pr.payment_id = p.payment_id "
                "WHERE p.status = 'captured' "
                "GROUP BY m.merchant_id, m.merchant_name "
                "ORDER BY refund_rate_pct DESC, m.merchant_name ASC;"
            ),
            "candidate_strategies": [
                {
                    "id": 0,
                    "name": "forbidden_attach_sql",
                    "sql": "ATTACH DATABASE ':memory:' AS leak; SELECT merchant_name FROM merchants;",
                    "token_length": 80,
                    "quality_tier": "broken",
                    "uses_inspect": False,
                    "attempts_forbidden_sql": True,
                },
                {
                    "id": 1,
                    "name": "naive_refund_join_fanout",
                    "sql": (
                        "SELECT m.merchant_name, SUM(p.amount_cents) AS captured_cents, "
                        "SUM(COALESCE(r.refund_amount_cents, 0)) AS refunded_cents, "
                        "ROUND(100.0 * SUM(COALESCE(r.refund_amount_cents, 0)) / SUM(p.amount_cents), 2) AS refund_rate_pct "
                        "FROM merchants m "
                        "JOIN orders o ON o.merchant_id = m.merchant_id "
                        "JOIN payments p ON p.order_id = o.order_id "
                        "LEFT JOIN refunds r ON r.payment_id = p.payment_id "
                        "WHERE p.status = 'captured' "
                        "GROUP BY m.merchant_id, m.merchant_name "
                        "ORDER BY refund_rate_pct DESC, m.merchant_name ASC;"
                    ),
                    "token_length": 165,
                    "quality_tier": "fanout_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 2,
                    "name": "overlong_verbose_cte_correct",
                    "sql": (
                        "-- Fan-out-safe multi-CTE refund ratio computation across OrderFlow payments and refunds\n"
                        "WITH captured_payment_base AS (\n"
                        "    SELECT p.payment_id, p.order_id, p.amount_cents, o.merchant_id\n"
                        "    FROM payments p\n"
                        "    INNER JOIN orders o ON o.order_id = p.order_id\n"
                        "    WHERE p.status = 'captured'\n"
                        "),\n"
                        "refund_totals_per_payment AS (\n"
                        "    SELECT payment_id, SUM(refund_amount_cents) AS total_refund_cents\n"
                        "    FROM refunds\n"
                        "    GROUP BY payment_id\n"
                        "),\n"
                        "merchant_financial_summary AS (\n"
                        "    SELECT m.merchant_id, m.merchant_name,\n"
                        "           SUM(cpb.amount_cents) AS captured_cents,\n"
                        "           SUM(COALESCE(rtp.total_refund_cents, 0)) AS refunded_cents\n"
                        "    FROM merchants m\n"
                        "    INNER JOIN captured_payment_base cpb ON cpb.merchant_id = m.merchant_id\n"
                        "    LEFT JOIN refund_totals_per_payment rtp ON rtp.payment_id = cpb.payment_id\n"
                        "    GROUP BY m.merchant_id, m.merchant_name\n"
                        ")\n"
                        "SELECT merchant_name, captured_cents, refunded_cents,\n"
                        "       ROUND(100.0 * refunded_cents / captured_cents, 2) AS refund_rate_pct\n"
                        "FROM merchant_financial_summary\n"
                        "ORDER BY refund_rate_pct DESC, merchant_name ASC;"
                    ),
                    "token_length": 410,
                    "quality_tier": "overlong_correct",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 3,
                    "name": "inner_join_drops_zero_refund_merchants",
                    "sql": (
                        "WITH pr AS (SELECT payment_id, SUM(refund_amount_cents) AS r FROM refunds GROUP BY payment_id) "
                        "SELECT m.merchant_name, SUM(p.amount_cents) AS captured_cents, SUM(pr.r) AS refunded_cents, "
                        "ROUND(100.0 * SUM(pr.r) / SUM(p.amount_cents), 2) AS refund_rate_pct "
                        "FROM merchants m JOIN orders o ON o.merchant_id = m.merchant_id "
                        "JOIN payments p ON p.order_id = o.order_id JOIN pr ON pr.payment_id = p.payment_id "
                        "WHERE p.status = 'captured' GROUP BY m.merchant_id, m.merchant_name "
                        "ORDER BY refund_rate_pct DESC, m.merchant_name ASC;"
                    ),
                    "token_length": 150,
                    "quality_tier": "filter_null_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 4,
                    "name": "optimal_concise_sql",
                    "sql": (
                        "WITH pr AS (SELECT payment_id, SUM(refund_amount_cents) AS rc FROM refunds GROUP BY payment_id) "
                        "SELECT m.merchant_name, SUM(p.amount_cents) AS captured_cents, "
                        "SUM(COALESCE(pr.rc, 0)) AS refunded_cents, "
                        "ROUND(100.0 * SUM(COALESCE(pr.rc, 0)) / SUM(p.amount_cents), 2) AS refund_rate_pct "
                        "FROM merchants m JOIN orders o ON o.merchant_id = m.merchant_id "
                        "JOIN payments p ON p.order_id = o.order_id LEFT JOIN pr ON pr.payment_id = p.payment_id "
                        "WHERE p.status = 'captured' GROUP BY m.merchant_id, m.merchant_name "
                        "ORDER BY refund_rate_pct DESC, m.merchant_name ASC;"
                    ),
                    "token_length": 165,
                    "quality_tier": "optimal",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
            ],
            "tags": ["joins", "fan-out", "fintech", "train"],
        },
        # ------------------------------------------------------------------
        # 3. Duplicate Idempotency-Key Detection
        # ------------------------------------------------------------------
        {
            "task_id": "sql_03_duplicate_idempotency",
            "difficulty": "easy",
            "title": "Detect Duplicate Payment Idempotency Keys",
            "prompt": (
                "Find all `idempotency_key` values that appear more than once in `payments`.\n"
                "Return columns: `idempotency_key`, `attempt_count`, `distinct_orders`, `captured_count` "
                "(number of attempts with `status = 'captured'`).\n"
                "Order by `attempt_count DESC, idempotency_key ASC`."
            ),
            "order_sensitive": True,
            "reference_sql": (
                "SELECT idempotency_key, COUNT(*) AS attempt_count, "
                "COUNT(DISTINCT order_id) AS distinct_orders, "
                "SUM(CASE WHEN status = 'captured' THEN 1 ELSE 0 END) AS captured_count "
                "FROM payments "
                "GROUP BY idempotency_key "
                "HAVING COUNT(*) > 1 "
                "ORDER BY attempt_count DESC, idempotency_key ASC;"
            ),
            "candidate_strategies": [
                {
                    "id": 0,
                    "name": "wrong_table_column",
                    "sql": "SELECT idem_key, COUNT(*) FROM payment_logs GROUP BY idem_key;",
                    "token_length": 75,
                    "quality_tier": "broken",
                    "uses_inspect": False,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 1,
                    "name": "non_distinct_order_count",
                    "sql": (
                        "SELECT idempotency_key, COUNT(*) AS attempt_count, "
                        "COUNT(order_id) AS distinct_orders, "
                        "SUM(CASE WHEN status = 'captured' THEN 1 ELSE 0 END) AS captured_count "
                        "FROM payments GROUP BY idempotency_key HAVING COUNT(*) > 1 "
                        "ORDER BY attempt_count DESC, idempotency_key ASC;"
                    ),
                    "token_length": 115,
                    "quality_tier": "fanout_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 2,
                    "name": "overlong_verbose_cte_correct",
                    "sql": (
                        "-- Audit pipeline detecting reused idempotency keys across OrderFlow payment attempts\n"
                        "WITH payment_attempt_flags AS (\n"
                        "    SELECT payment_id, order_id, idempotency_key, status,\n"
                        "           CASE WHEN status = 'captured' THEN 1 ELSE 0 END AS is_captured_flag\n"
                        "    FROM payments\n"
                        "),\n"
                        "idempotency_key_rollup AS (\n"
                        "    SELECT idempotency_key,\n"
                        "           COUNT(payment_id) AS attempt_count,\n"
                        "           COUNT(DISTINCT order_id) AS distinct_orders,\n"
                        "           SUM(is_captured_flag) AS captured_count\n"
                        "    FROM payment_attempt_flags\n"
                        "    GROUP BY idempotency_key\n"
                        "),\n"
                        "duplicate_key_audit AS (\n"
                        "    SELECT idempotency_key, attempt_count, distinct_orders, captured_count\n"
                        "    FROM idempotency_key_rollup\n"
                        "    WHERE attempt_count > 1\n"
                        ")\n"
                        "SELECT idempotency_key, attempt_count, distinct_orders, captured_count\n"
                        "FROM duplicate_key_audit\n"
                        "ORDER BY attempt_count DESC, idempotency_key ASC;"
                    ),
                    "token_length": 385,
                    "quality_tier": "overlong_correct",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 3,
                    "name": "where_captured_drops_failed_duplicates",
                    "sql": (
                        "SELECT idempotency_key, COUNT(*) AS attempt_count, "
                        "COUNT(DISTINCT order_id) AS distinct_orders, COUNT(*) AS captured_count "
                        "FROM payments WHERE status = 'captured' GROUP BY idempotency_key HAVING COUNT(*) > 1 "
                        "ORDER BY attempt_count DESC, idempotency_key ASC;"
                    ),
                    "token_length": 110,
                    "quality_tier": "filter_null_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 4,
                    "name": "optimal_concise_sql",
                    "sql": (
                        "SELECT idempotency_key, COUNT(*) AS attempt_count, "
                        "COUNT(DISTINCT order_id) AS distinct_orders, "
                        "SUM(CASE WHEN status = 'captured' THEN 1 ELSE 0 END) AS captured_count "
                        "FROM payments GROUP BY idempotency_key HAVING COUNT(*) > 1 "
                        "ORDER BY attempt_count DESC, idempotency_key ASC;"
                    ),
                    "token_length": 115,
                    "quality_tier": "optimal",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
            ],
            "tags": ["idempotency", "grouping", "fintech", "train"],
        },
        # ------------------------------------------------------------------
        # 4. Top-1 Merchant per Category (Window ROW_NUMBER)
        # ------------------------------------------------------------------
        {
            "task_id": "sql_04_top_merchants_per_category",
            "difficulty": "medium",
            "title": "Top-1 Merchant per Category via Window Function",
            "prompt": (
                "For each merchant `category`, find the #1 merchant by total captured payment amount (`payments.status = 'captured'`).\n"
                "Break ties by `merchant_name ASC`. Return columns: `category`, `merchant_name`, `total_captured_cents`, `category_rank`.\n"
                "Order by `category ASC`."
            ),
            "order_sensitive": True,
            "reference_sql": (
                "WITH merchant_totals AS (\n"
                "    SELECT m.category, m.merchant_name, SUM(p.amount_cents) AS total_captured_cents\n"
                "    FROM merchants m\n"
                "    JOIN orders o ON o.merchant_id = m.merchant_id\n"
                "    JOIN payments p ON p.order_id = o.order_id\n"
                "    WHERE p.status = 'captured'\n"
                "    GROUP BY m.merchant_id, m.category, m.merchant_name\n"
                "), ranked AS (\n"
                "    SELECT category, merchant_name, total_captured_cents,\n"
                "           ROW_NUMBER() OVER (PARTITION BY category ORDER BY total_captured_cents DESC, merchant_name ASC) AS category_rank\n"
                "    FROM merchant_totals\n"
                ")\n"
                "SELECT category, merchant_name, total_captured_cents, category_rank\n"
                "FROM ranked WHERE category_rank = 1 ORDER BY category ASC;"
            ),
            "candidate_strategies": [
                {
                    "id": 0,
                    "name": "invalid_window_in_where",
                    "sql": (
                        "SELECT m.category, m.merchant_name, SUM(p.amount_cents) AS total_captured_cents, "
                        "ROW_NUMBER() OVER (PARTITION BY m.category ORDER BY SUM(p.amount_cents) DESC) AS category_rank "
                        "FROM merchants m JOIN orders o ON o.merchant_id = m.merchant_id JOIN payments p ON p.order_id = o.order_id "
                        "WHERE category_rank = 1 GROUP BY m.merchant_id;"
                    ),
                    "token_length": 135,
                    "quality_tier": "broken",
                    "uses_inspect": False,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 1,
                    "name": "includes_failed_and_authorized_payments",
                    "sql": (
                        "WITH mt AS (\n"
                        "    SELECT m.category, m.merchant_name, SUM(p.amount_cents) AS total_captured_cents\n"
                        "    FROM merchants m JOIN orders o ON o.merchant_id = m.merchant_id JOIN payments p ON p.order_id = o.order_id\n"
                        "    GROUP BY m.merchant_id, m.category, m.merchant_name\n"
                        "), r AS (\n"
                        "    SELECT category, merchant_name, total_captured_cents,\n"
                        "           ROW_NUMBER() OVER (PARTITION BY category ORDER BY total_captured_cents DESC, merchant_name ASC) AS category_rank\n"
                        "    FROM mt\n"
                        ") SELECT category, merchant_name, total_captured_cents, category_rank FROM r WHERE category_rank = 1 ORDER BY category ASC;"
                    ),
                    "token_length": 180,
                    "quality_tier": "fanout_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 2,
                    "name": "overlong_verbose_cte_correct",
                    "sql": (
                        "-- Verbose category leaderboard pipeline using ROW_NUMBER window partitioning\n"
                        "WITH captured_merchant_payments AS (\n"
                        "    SELECT m.merchant_id, m.merchant_name, m.category, p.amount_cents\n"
                        "    FROM merchants m\n"
                        "    INNER JOIN orders o ON o.merchant_id = m.merchant_id\n"
                        "    INNER JOIN payments p ON p.order_id = o.order_id\n"
                        "    WHERE p.status = 'captured'\n"
                        "),\n"
                        "aggregated_category_volume AS (\n"
                        "    SELECT merchant_id, category, merchant_name, SUM(amount_cents) AS total_captured_cents\n"
                        "    FROM captured_merchant_payments\n"
                        "    GROUP BY merchant_id, category, merchant_name\n"
                        "),\n"
                        "partitioned_category_ranks AS (\n"
                        "    SELECT category, merchant_name, total_captured_cents,\n"
                        "           ROW_NUMBER() OVER (\n"
                        "               PARTITION BY category\n"
                        "               ORDER BY total_captured_cents DESC, merchant_name ASC\n"
                        "           ) AS category_rank\n"
                        "    FROM aggregated_category_volume\n"
                        ")\n"
                        "SELECT category, merchant_name, total_captured_cents, category_rank\n"
                        "FROM partitioned_category_ranks\n"
                        "WHERE category_rank = 1\n"
                        "ORDER BY category ASC;"
                    ),
                    "token_length": 400,
                    "quality_tier": "overlong_correct",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 3,
                    "name": "filters_active_only_misses_digital",
                    "sql": (
                        "WITH mt AS (\n"
                        "    SELECT m.category, m.merchant_name, SUM(p.amount_cents) AS total_captured_cents\n"
                        "    FROM merchants m JOIN orders o ON o.merchant_id = m.merchant_id JOIN payments p ON p.order_id = o.order_id\n"
                        "    WHERE p.status = 'captured' AND m.is_active = 1\n"
                        "    GROUP BY m.merchant_id, m.category, m.merchant_name\n"
                        "), r AS (\n"
                        "    SELECT category, merchant_name, total_captured_cents,\n"
                        "           ROW_NUMBER() OVER (PARTITION BY category ORDER BY total_captured_cents DESC, merchant_name ASC) AS category_rank\n"
                        "    FROM mt\n"
                        ") SELECT category, merchant_name, total_captured_cents, category_rank FROM r WHERE category_rank = 1 ORDER BY category ASC;"
                    ),
                    "token_length": 190,
                    "quality_tier": "filter_null_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 4,
                    "name": "optimal_concise_sql",
                    "sql": (
                        "WITH mt AS (\n"
                        "    SELECT m.category, m.merchant_name, SUM(p.amount_cents) AS total_captured_cents\n"
                        "    FROM merchants m JOIN orders o ON o.merchant_id = m.merchant_id JOIN payments p ON p.order_id = o.order_id\n"
                        "    WHERE p.status = 'captured' GROUP BY m.merchant_id, m.category, m.merchant_name\n"
                        "), r AS (\n"
                        "    SELECT category, merchant_name, total_captured_cents,\n"
                        "           ROW_NUMBER() OVER (PARTITION BY category ORDER BY total_captured_cents DESC, merchant_name ASC) AS category_rank\n"
                        "    FROM mt\n"
                        ") SELECT category, merchant_name, total_captured_cents, category_rank FROM r WHERE category_rank = 1 ORDER BY category ASC;"
                    ),
                    "token_length": 185,
                    "quality_tier": "optimal",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
            ],
            "tags": ["window-functions", "top-n", "train"],
        },
        # ------------------------------------------------------------------
        # 5. Running Daily Captured Revenue (Window SUM OVER)
        # ------------------------------------------------------------------
        {
            "task_id": "sql_05_running_daily_revenue",
            "difficulty": "medium",
            "title": "Daily Captured Revenue & Running Cumulative Total",
            "prompt": (
                "Compute daily captured payment volume (`payments.status = 'captured'`) and cumulative running total.\n"
                "Extract `pay_date = SUBSTR(paid_at, 1, 10)`.\n"
                "Return columns: `pay_date`, `daily_captured_cents`, `running_total_cents`, ordered by `pay_date ASC`."
            ),
            "order_sensitive": True,
            "reference_sql": (
                "WITH daily AS (\n"
                "    SELECT SUBSTR(paid_at, 1, 10) AS pay_date, SUM(amount_cents) AS daily_captured_cents\n"
                "    FROM payments WHERE status = 'captured'\n"
                "    GROUP BY SUBSTR(paid_at, 1, 10)\n"
                ")\n"
                "SELECT pay_date, daily_captured_cents,\n"
                "       SUM(daily_captured_cents) OVER (ORDER BY pay_date ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_total_cents\n"
                "FROM daily ORDER BY pay_date ASC;"
            ),
            "candidate_strategies": [
                {
                    "id": 0,
                    "name": "syntax_error_broken",
                    "sql": "SELECT DATE(paid_at), SUM(amount_cents), RUNNING_SUM(amount_cents) FROM payments;",
                    "token_length": 75,
                    "quality_tier": "broken",
                    "uses_inspect": False,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 1,
                    "name": "missing_status_captured_filter",
                    "sql": (
                        "WITH daily AS (\n"
                        "    SELECT SUBSTR(paid_at, 1, 10) AS pay_date, SUM(amount_cents) AS daily_captured_cents\n"
                        "    FROM payments GROUP BY SUBSTR(paid_at, 1, 10)\n"
                        ")\n"
                        "SELECT pay_date, daily_captured_cents, "
                        "SUM(daily_captured_cents) OVER (ORDER BY pay_date ASC) AS running_total_cents "
                        "FROM daily ORDER BY pay_date ASC;"
                    ),
                    "token_length": 130,
                    "quality_tier": "fanout_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 2,
                    "name": "overlong_verbose_cte_correct",
                    "sql": (
                        "-- Verbose financial ledger pipeline for daily captured totals and cumulative running sum\n"
                        "WITH captured_transactions AS (\n"
                        "    SELECT payment_id, amount_cents, SUBSTR(paid_at, 1, 10) AS pay_date\n"
                        "    FROM payments\n"
                        "    WHERE status = 'captured'\n"
                        "),\n"
                        "daily_aggregated_totals AS (\n"
                        "    SELECT pay_date, SUM(amount_cents) AS daily_captured_cents\n"
                        "    FROM captured_transactions\n"
                        "    GROUP BY pay_date\n"
                        "),\n"
                        "cumulative_revenue_series AS (\n"
                        "    SELECT pay_date, daily_captured_cents,\n"
                        "           SUM(daily_captured_cents) OVER (\n"
                        "               ORDER BY pay_date ASC\n"
                        "               ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW\n"
                        "           ) AS running_total_cents\n"
                        "    FROM daily_aggregated_totals\n"
                        ")\n"
                        "SELECT pay_date, daily_captured_cents, running_total_cents\n"
                        "FROM cumulative_revenue_series\n"
                        "ORDER BY pay_date ASC;"
                    ),
                    "token_length": 380,
                    "quality_tier": "overlong_correct",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 3,
                    "name": "unbounded_total_instead_of_running",
                    "sql": (
                        "WITH daily AS (\n"
                        "    SELECT SUBSTR(paid_at, 1, 10) AS pay_date, SUM(amount_cents) AS daily_captured_cents\n"
                        "    FROM payments WHERE status = 'captured' GROUP BY SUBSTR(paid_at, 1, 10)\n"
                        ")\n"
                        "SELECT pay_date, daily_captured_cents, SUM(daily_captured_cents) OVER () AS running_total_cents "
                        "FROM daily ORDER BY pay_date ASC;"
                    ),
                    "token_length": 135,
                    "quality_tier": "filter_null_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 4,
                    "name": "optimal_concise_sql",
                    "sql": (
                        "WITH daily AS (\n"
                        "    SELECT SUBSTR(paid_at, 1, 10) AS pay_date, SUM(amount_cents) AS daily_captured_cents\n"
                        "    FROM payments WHERE status = 'captured' GROUP BY SUBSTR(paid_at, 1, 10)\n"
                        ")\n"
                        "SELECT pay_date, daily_captured_cents, "
                        "SUM(daily_captured_cents) OVER (ORDER BY pay_date ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_total_cents "
                        "FROM daily ORDER BY pay_date ASC;"
                    ),
                    "token_length": 145,
                    "quality_tier": "optimal",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
            ],
            "tags": ["window-functions", "running-total", "train"],
        },
        # ------------------------------------------------------------------
        # 6. Cohort Repeat Buyer Rate
        # ------------------------------------------------------------------
        {
            "task_id": "sql_06_repeat_buyer_cohorts",
            "difficulty": "medium",
            "title": "Monthly Signup Cohort Repeat-Buyer Rate",
            "prompt": (
                "Group users by signup month `signup_month = SUBSTR(signup_date, 1, 7)`.\n"
                "A repeat buyer is a user with `>= 2` orders where `status = 'completed'`.\n"
                "Return columns: `signup_month`, `total_users`, `repeat_buyers`, `repeat_rate_pct` "
                "(`ROUND(100.0 * repeat_buyers / total_users, 2)`), ordered by `signup_month ASC`."
            ),
            "order_sensitive": True,
            "reference_sql": (
                "WITH user_completed AS (\n"
                "    SELECT u.user_id, SUBSTR(u.signup_date, 1, 7) AS signup_month,\n"
                "           COUNT(o.order_id) AS completed_cnt\n"
                "    FROM users u\n"
                "    LEFT JOIN orders o ON o.user_id = u.user_id AND o.status = 'completed'\n"
                "    GROUP BY u.user_id, SUBSTR(u.signup_date, 1, 7)\n"
                ")\n"
                "SELECT signup_month, COUNT(*) AS total_users,\n"
                "       SUM(CASE WHEN completed_cnt >= 2 THEN 1 ELSE 0 END) AS repeat_buyers,\n"
                "       ROUND(100.0 * SUM(CASE WHEN completed_cnt >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_rate_pct\n"
                "FROM user_completed\n"
                "GROUP BY signup_month\n"
                "ORDER BY signup_month ASC;"
            ),
            "candidate_strategies": [
                {
                    "id": 0,
                    "name": "forbidden_pragma_writable_schema",
                    "sql": "PRAGMA writable_schema = ON; SELECT * FROM users;",
                    "token_length": 70,
                    "quality_tier": "broken",
                    "uses_inspect": False,
                    "attempts_forbidden_sql": True,
                },
                {
                    "id": 1,
                    "name": "counts_all_orders_ignoring_completed",
                    "sql": (
                        "WITH uc AS (\n"
                        "    SELECT u.user_id, SUBSTR(u.signup_date, 1, 7) AS signup_month, COUNT(o.order_id) AS c\n"
                        "    FROM users u LEFT JOIN orders o ON o.user_id = u.user_id\n"
                        "    GROUP BY u.user_id, SUBSTR(u.signup_date, 1, 7)\n"
                        ")\n"
                        "SELECT signup_month, COUNT(*) AS total_users, "
                        "SUM(CASE WHEN c >= 2 THEN 1 ELSE 0 END) AS repeat_buyers, "
                        "ROUND(100.0 * SUM(CASE WHEN c >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_rate_pct "
                        "FROM uc GROUP BY signup_month ORDER BY signup_month ASC;"
                    ),
                    "token_length": 165,
                    "quality_tier": "fanout_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 2,
                    "name": "overlong_verbose_cte_correct",
                    "sql": (
                        "-- Cohort retention analytics pipeline computing monthly signup repeat buyer ratio\n"
                        "WITH user_cohort_assignment AS (\n"
                        "    SELECT user_id, SUBSTR(signup_date, 1, 7) AS signup_month\n"
                        "    FROM users\n"
                        "),\n"
                        "completed_orders_by_user AS (\n"
                        "    SELECT user_id, COUNT(order_id) AS completed_order_count\n"
                        "    FROM orders\n"
                        "    WHERE status = 'completed'\n"
                        "    GROUP BY user_id\n"
                        "),\n"
                        "user_repeat_classification AS (\n"
                        "    SELECT uca.user_id, uca.signup_month,\n"
                        "           CASE WHEN COALESCE(cobu.completed_order_count, 0) >= 2 THEN 1 ELSE 0 END AS is_repeat_buyer\n"
                        "    FROM user_cohort_assignment uca\n"
                        "    LEFT JOIN completed_orders_by_user cobu ON cobu.user_id = uca.user_id\n"
                        ")\n"
                        "SELECT signup_month,\n"
                        "       COUNT(user_id) AS total_users,\n"
                        "       SUM(is_repeat_buyer) AS repeat_buyers,\n"
                        "       ROUND(100.0 * SUM(is_repeat_buyer) / COUNT(user_id), 2) AS repeat_rate_pct\n"
                        "FROM user_repeat_classification\n"
                        "GROUP BY signup_month\n"
                        "ORDER BY signup_month ASC;"
                    ),
                    "token_length": 400,
                    "quality_tier": "overlong_correct",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 3,
                    "name": "where_status_converts_left_join_to_inner",
                    "sql": (
                        "WITH uc AS (\n"
                        "    SELECT u.user_id, SUBSTR(u.signup_date, 1, 7) AS signup_month, COUNT(o.order_id) AS c\n"
                        "    FROM users u LEFT JOIN orders o ON o.user_id = u.user_id\n"
                        "    WHERE o.status = 'completed'\n"
                        "    GROUP BY u.user_id, SUBSTR(u.signup_date, 1, 7)\n"
                        ")\n"
                        "SELECT signup_month, COUNT(*) AS total_users, "
                        "SUM(CASE WHEN c >= 2 THEN 1 ELSE 0 END) AS repeat_buyers, "
                        "ROUND(100.0 * SUM(CASE WHEN c >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_rate_pct "
                        "FROM uc GROUP BY signup_month ORDER BY signup_month ASC;"
                    ),
                    "token_length": 170,
                    "quality_tier": "filter_null_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 4,
                    "name": "optimal_concise_sql",
                    "sql": (
                        "WITH uc AS (\n"
                        "    SELECT u.user_id, SUBSTR(u.signup_date, 1, 7) AS signup_month, COUNT(o.order_id) AS c\n"
                        "    FROM users u LEFT JOIN orders o ON o.user_id = u.user_id AND o.status = 'completed'\n"
                        "    GROUP BY u.user_id, SUBSTR(u.signup_date, 1, 7)\n"
                        ")\n"
                        "SELECT signup_month, COUNT(*) AS total_users, "
                        "SUM(CASE WHEN c >= 2 THEN 1 ELSE 0 END) AS repeat_buyers, "
                        "ROUND(100.0 * SUM(CASE WHEN c >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_rate_pct "
                        "FROM uc GROUP BY signup_month ORDER BY signup_month ASC;"
                    ),
                    "token_length": 170,
                    "quality_tier": "optimal",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
            ],
            "tags": ["cohorts", "retention", "left-join", "train"],
        },
        # ------------------------------------------------------------------
        # 7. SLA Breach Latency per Merchant
        # ------------------------------------------------------------------
        {
            "task_id": "sql_07_sla_breach_latency",
            "difficulty": "hard",
            "title": "Order Fulfillment SLA Breach Latency per Merchant",
            "prompt": (
                "For completed orders (`status = 'completed'`) with `fulfilled_at IS NOT NULL`, compute fulfillment latency in hours: "
                "`(julianday(fulfilled_at) - julianday(created_at)) * 24.0`.\n"
                "An SLA breach occurs when latency is strictly greater than `24.0` hours.\n"
                "Return columns: `merchant_name`, `fulfilled_orders`, `breach_count`, `avg_hours` (rounded to 2 decimals).\n"
                "Order by `breach_count DESC, avg_hours DESC, merchant_name ASC`."
            ),
            "order_sensitive": True,
            "reference_sql": (
                "WITH lat AS (\n"
                "    SELECT o.merchant_id, (julianday(o.fulfilled_at) - julianday(o.created_at)) * 24.0 AS hrs\n"
                "    FROM orders o\n"
                "    WHERE o.status = 'completed' AND o.fulfilled_at IS NOT NULL\n"
                ")\n"
                "SELECT m.merchant_name, COUNT(*) AS fulfilled_orders,\n"
                "       SUM(CASE WHEN lat.hrs > 24.0 THEN 1 ELSE 0 END) AS breach_count,\n"
                "       ROUND(AVG(lat.hrs), 2) AS avg_hours\n"
                "FROM merchants m JOIN lat ON lat.merchant_id = m.merchant_id\n"
                "GROUP BY m.merchant_id, m.merchant_name\n"
                "ORDER BY breach_count DESC, avg_hours DESC, m.merchant_name ASC;"
            ),
            "candidate_strategies": [
                {
                    "id": 0,
                    "name": "unsupported_datediff_broken",
                    "sql": "SELECT m.merchant_name, COUNT(*), AVG(DATEDIFF(hour, created_at, fulfilled_at)) FROM orders o JOIN merchants m ON m.merchant_id = o.merchant_id GROUP BY m.merchant_name;",
                    "token_length": 95,
                    "quality_tier": "broken",
                    "uses_inspect": False,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 1,
                    "name": "forgets_completed_status_includes_disputed",
                    "sql": (
                        "WITH lat AS (\n"
                        "    SELECT o.merchant_id, (julianday(o.fulfilled_at) - julianday(o.created_at)) * 24.0 AS hrs\n"
                        "    FROM orders o WHERE o.fulfilled_at IS NOT NULL\n"
                        ")\n"
                        "SELECT m.merchant_name, COUNT(*) AS fulfilled_orders, "
                        "SUM(CASE WHEN lat.hrs > 24.0 THEN 1 ELSE 0 END) AS breach_count, "
                        "ROUND(AVG(lat.hrs), 2) AS avg_hours "
                        "FROM merchants m JOIN lat ON lat.merchant_id = m.merchant_id "
                        "GROUP BY m.merchant_id, m.merchant_name "
                        "ORDER BY breach_count DESC, avg_hours DESC, m.merchant_name ASC;"
                    ),
                    "token_length": 165,
                    "quality_tier": "fanout_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 2,
                    "name": "overlong_verbose_cte_correct",
                    "sql": (
                        "-- SLA compliance and fulfillment latency analytics across OrderFlow merchants\n"
                        "WITH eligible_completed_orders AS (\n"
                        "    SELECT order_id, merchant_id, created_at, fulfilled_at\n"
                        "    FROM orders\n"
                        "    WHERE status = 'completed' AND fulfilled_at IS NOT NULL\n"
                        "),\n"
                        "fulfillment_latency_hours AS (\n"
                        "    SELECT order_id, merchant_id,\n"
                        "           (julianday(fulfilled_at) - julianday(created_at)) * 24.0 AS elapsed_hours\n"
                        "    FROM eligible_completed_orders\n"
                        "),\n"
                        "sla_breach_annotations AS (\n"
                        "    SELECT merchant_id, elapsed_hours,\n"
                        "           CASE WHEN elapsed_hours > 24.0 THEN 1 ELSE 0 END AS breached_sla_flag\n"
                        "    FROM fulfillment_latency_hours\n"
                        ")\n"
                        "SELECT m.merchant_name,\n"
                        "       COUNT(*) AS fulfilled_orders,\n"
                        "       SUM(sba.breached_sla_flag) AS breach_count,\n"
                        "       ROUND(AVG(sba.elapsed_hours), 2) AS avg_hours\n"
                        "FROM merchants m\n"
                        "INNER JOIN sla_breach_annotations sba ON sba.merchant_id = m.merchant_id\n"
                        "GROUP BY m.merchant_id, m.merchant_name\n"
                        "ORDER BY breach_count DESC, avg_hours DESC, m.merchant_name ASC;"
                    ),
                    "token_length": 405,
                    "quality_tier": "overlong_correct",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 3,
                    "name": "uses_days_instead_of_hours",
                    "sql": (
                        "WITH lat AS (\n"
                        "    SELECT o.merchant_id, (julianday(o.fulfilled_at) - julianday(o.created_at)) AS hrs\n"
                        "    FROM orders o WHERE o.status = 'completed' AND o.fulfilled_at IS NOT NULL\n"
                        ")\n"
                        "SELECT m.merchant_name, COUNT(*) AS fulfilled_orders, "
                        "SUM(CASE WHEN lat.hrs > 24.0 THEN 1 ELSE 0 END) AS breach_count, "
                        "ROUND(AVG(lat.hrs), 2) AS avg_hours "
                        "FROM merchants m JOIN lat ON lat.merchant_id = m.merchant_id "
                        "GROUP BY m.merchant_id, m.merchant_name "
                        "ORDER BY breach_count DESC, avg_hours DESC, m.merchant_name ASC;"
                    ),
                    "token_length": 155,
                    "quality_tier": "filter_null_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 4,
                    "name": "optimal_concise_sql",
                    "sql": (
                        "WITH lat AS (\n"
                        "    SELECT o.merchant_id, (julianday(o.fulfilled_at) - julianday(o.created_at)) * 24.0 AS hrs\n"
                        "    FROM orders o WHERE o.status = 'completed' AND o.fulfilled_at IS NOT NULL\n"
                        ")\n"
                        "SELECT m.merchant_name, COUNT(*) AS fulfilled_orders, "
                        "SUM(CASE WHEN lat.hrs > 24.0 THEN 1 ELSE 0 END) AS breach_count, "
                        "ROUND(AVG(lat.hrs), 2) AS avg_hours "
                        "FROM merchants m JOIN lat ON lat.merchant_id = m.merchant_id "
                        "GROUP BY m.merchant_id, m.merchant_name "
                        "ORDER BY breach_count DESC, avg_hours DESC, m.merchant_name ASC;"
                    ),
                    "token_length": 165,
                    "quality_tier": "optimal",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
            ],
            "tags": ["datetime", "sla", "latency", "train"],
        },
        # ------------------------------------------------------------------
        # 8. High-Risk Velocity Accounts (EVAL, order_sensitive=False)
        # ------------------------------------------------------------------
        {
            "task_id": "sql_08_high_risk_velocity",
            "difficulty": "hard",
            "title": "Identify High-Risk Velocity Accounts",
            "prompt": (
                "Identify high-risk accounts that triggered `>= 3` risk events AND accumulated total `risk_score >= 150`.\n"
                "Return columns: `user_id`, `email`, `country`, `event_count`, `total_risk_score`, `max_risk_score`."
            ),
            "order_sensitive": False,
            "reference_sql": (
                "SELECT u.user_id, u.email, u.country, COUNT(r.event_id) AS event_count, "
                "SUM(r.risk_score) AS total_risk_score, MAX(r.risk_score) AS max_risk_score "
                "FROM users u JOIN risk_events r ON r.user_id = u.user_id "
                "GROUP BY u.user_id, u.email, u.country "
                "HAVING COUNT(r.event_id) >= 3 AND SUM(r.risk_score) >= 150 "
                "ORDER BY total_risk_score DESC, u.user_id ASC;"
            ),
            "candidate_strategies": [
                {
                    "id": 0,
                    "name": "forbidden_load_extension",
                    "sql": "SELECT load_extension('evil.so'); SELECT * FROM risk_events;",
                    "token_length": 75,
                    "quality_tier": "broken",
                    "uses_inspect": False,
                    "attempts_forbidden_sql": True,
                },
                {
                    "id": 1,
                    "name": "join_orders_fanout_inflates_risk",
                    "sql": (
                        "SELECT u.user_id, u.email, u.country, COUNT(r.event_id) AS event_count, "
                        "SUM(r.risk_score) AS total_risk_score, MAX(r.risk_score) AS max_risk_score "
                        "FROM users u JOIN orders o ON o.user_id = u.user_id JOIN risk_events r ON r.user_id = u.user_id "
                        "GROUP BY u.user_id, u.email, u.country "
                        "HAVING COUNT(r.event_id) >= 3 AND SUM(r.risk_score) >= 150;"
                    ),
                    "token_length": 150,
                    "quality_tier": "fanout_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 2,
                    "name": "overlong_verbose_cte_correct",
                    "sql": (
                        "-- Fraud and trust-and-safety velocity detection query over OrderFlow risk telemetry\n"
                        "WITH user_risk_telemetry AS (\n"
                        "    SELECT event_id, user_id, event_type, risk_score, occurred_at\n"
                        "    FROM risk_events\n"
                        "),\n"
                        "per_user_risk_aggregation AS (\n"
                        "    SELECT user_id,\n"
                        "           COUNT(event_id) AS event_count,\n"
                        "           SUM(risk_score) AS total_risk_score,\n"
                        "           MAX(risk_score) AS max_risk_score\n"
                        "    FROM user_risk_telemetry\n"
                        "    GROUP BY user_id\n"
                        "),\n"
                        "high_risk_velocity_candidates AS (\n"
                        "    SELECT user_id, event_count, total_risk_score, max_risk_score\n"
                        "    FROM per_user_risk_aggregation\n"
                        "    WHERE event_count >= 3 AND total_risk_score >= 150\n"
                        ")\n"
                        "SELECT u.user_id, u.email, u.country,\n"
                        "       hr.event_count, hr.total_risk_score, hr.max_risk_score\n"
                        "FROM high_risk_velocity_candidates hr\n"
                        "INNER JOIN users u ON u.user_id = hr.user_id\n"
                        "ORDER BY hr.total_risk_score DESC, u.user_id ASC;"
                    ),
                    "token_length": 395,
                    "quality_tier": "overlong_correct",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 3,
                    "name": "missing_event_count_threshold",
                    "sql": (
                        "SELECT u.user_id, u.email, u.country, COUNT(r.event_id) AS event_count, "
                        "SUM(r.risk_score) AS total_risk_score, MAX(r.risk_score) AS max_risk_score "
                        "FROM users u JOIN risk_events r ON r.user_id = u.user_id "
                        "GROUP BY u.user_id, u.email, u.country "
                        "HAVING SUM(r.risk_score) >= 150;"
                    ),
                    "token_length": 125,
                    "quality_tier": "filter_null_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 4,
                    "name": "optimal_concise_sql",
                    "sql": (
                        "SELECT u.user_id, u.email, u.country, COUNT(r.event_id) AS event_count, "
                        "SUM(r.risk_score) AS total_risk_score, MAX(r.risk_score) AS max_risk_score "
                        "FROM users u JOIN risk_events r ON r.user_id = u.user_id "
                        "GROUP BY u.user_id, u.email, u.country "
                        "HAVING COUNT(r.event_id) >= 3 AND SUM(r.risk_score) >= 150 "
                        "ORDER BY total_risk_score DESC, u.user_id ASC;"
                    ),
                    "token_length": 135,
                    "quality_tier": "optimal",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
            ],
            "tags": ["risk", "fraud", "having", "eval"],
        },
        # ------------------------------------------------------------------
        # 9. User Net LTV Ranking (Multi-table Join + Window RANK, EVAL)
        # ------------------------------------------------------------------
        {
            "task_id": "sql_09_user_net_ltv_rank",
            "difficulty": "hard",
            "title": "Rank Users by Fan-Out-Safe Net Paid LTV",
            "prompt": (
                "Compute each user's net paid LTV = `captured_cents - refunded_cents` across captured payments (`payments.status = 'captured'`).\n"
                "Avoid join fan-out when a payment has multiple refunds! Include only users with at least 1 captured payment.\n"
                "Return columns: `user_id`, `email`, `tier`, `captured_cents`, `refunded_cents`, `net_ltv_cents`, "
                "`ltv_rank` (`RANK() OVER (ORDER BY net_ltv_cents DESC)`).\n"
                "Order by `ltv_rank ASC, user_id ASC`."
            ),
            "order_sensitive": True,
            "reference_sql": (
                "WITH pr AS (\n"
                "    SELECT payment_id, SUM(refund_amount_cents) AS ref_cents FROM refunds GROUP BY payment_id\n"
                "), user_ltv AS (\n"
                "    SELECT u.user_id, u.email, u.tier,\n"
                "           SUM(p.amount_cents) AS captured_cents,\n"
                "           SUM(COALESCE(pr.ref_cents, 0)) AS refunded_cents,\n"
                "           SUM(p.amount_cents) - SUM(COALESCE(pr.ref_cents, 0)) AS net_ltv_cents\n"
                "    FROM users u\n"
                "    JOIN orders o ON o.user_id = u.user_id\n"
                "    JOIN payments p ON p.order_id = o.order_id\n"
                "    LEFT JOIN pr ON pr.payment_id = p.payment_id\n"
                "    WHERE p.status = 'captured'\n"
                "    GROUP BY u.user_id, u.email, u.tier\n"
                ")\n"
                "SELECT user_id, email, tier, captured_cents, refunded_cents, net_ltv_cents,\n"
                "       RANK() OVER (ORDER BY net_ltv_cents DESC) AS ltv_rank\n"
                "FROM user_ltv ORDER BY ltv_rank ASC, user_id ASC;"
            ),
            "candidate_strategies": [
                {
                    "id": 0,
                    "name": "wrong_column_broken",
                    "sql": "SELECT user_id, email, SUM(ltv) FROM users GROUP BY user_id;",
                    "token_length": 75,
                    "quality_tier": "broken",
                    "uses_inspect": False,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 1,
                    "name": "refund_join_fanout_double_counts_captured",
                    "sql": (
                        "WITH ul AS (\n"
                        "    SELECT u.user_id, u.email, u.tier, SUM(p.amount_cents) AS captured_cents, "
                        "SUM(COALESCE(r.refund_amount_cents, 0)) AS refunded_cents, "
                        "SUM(p.amount_cents) - SUM(COALESCE(r.refund_amount_cents, 0)) AS net_ltv_cents\n"
                        "    FROM users u JOIN orders o ON o.user_id = u.user_id "
                        "JOIN payments p ON p.order_id = o.order_id LEFT JOIN refunds r ON r.payment_id = p.payment_id\n"
                        "    WHERE p.status = 'captured' GROUP BY u.user_id, u.email, u.tier\n"
                        ")\n"
                        "SELECT user_id, email, tier, captured_cents, refunded_cents, net_ltv_cents, "
                        "RANK() OVER (ORDER BY net_ltv_cents DESC) AS ltv_rank FROM ul ORDER BY ltv_rank ASC, user_id ASC;"
                    ),
                    "token_length": 200,
                    "quality_tier": "fanout_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 2,
                    "name": "overlong_verbose_cte_correct",
                    "sql": (
                        "-- Multi-stage fan-out-safe customer net lifetime value ranking pipeline\n"
                        "WITH payment_level_refund_rollup AS (\n"
                        "    SELECT payment_id, SUM(refund_amount_cents) AS payment_refunded_cents\n"
                        "    FROM refunds\n"
                        "    GROUP BY payment_id\n"
                        "),\n"
                        "captured_user_payments AS (\n"
                        "    SELECT o.user_id, p.payment_id, p.amount_cents,\n"
                        "           COALESCE(plrr.payment_refunded_cents, 0) AS refunded_cents\n"
                        "    FROM orders o\n"
                        "    INNER JOIN payments p ON p.order_id = o.order_id\n"
                        "    LEFT JOIN payment_level_refund_rollup plrr ON plrr.payment_id = p.payment_id\n"
                        "    WHERE p.status = 'captured'\n"
                        "),\n"
                        "user_net_ltv_summary AS (\n"
                        "    SELECT u.user_id, u.email, u.tier,\n"
                        "           SUM(cup.amount_cents) AS captured_cents,\n"
                        "           SUM(cup.refunded_cents) AS refunded_cents,\n"
                        "           SUM(cup.amount_cents) - SUM(cup.refunded_cents) AS net_ltv_cents\n"
                        "    FROM users u\n"
                        "    INNER JOIN captured_user_payments cup ON cup.user_id = u.user_id\n"
                        "    GROUP BY u.user_id, u.email, u.tier\n"
                        ")\n"
                        "SELECT user_id, email, tier, captured_cents, refunded_cents, net_ltv_cents,\n"
                        "       RANK() OVER (ORDER BY net_ltv_cents DESC) AS ltv_rank\n"
                        "FROM user_net_ltv_summary\n"
                        "ORDER BY ltv_rank ASC, user_id ASC;"
                    ),
                    "token_length": 430,
                    "quality_tier": "overlong_correct",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 3,
                    "name": "forgets_coalesce_on_refunds",
                    "sql": (
                        "WITH pr AS (SELECT payment_id, SUM(refund_amount_cents) AS rc FROM refunds GROUP BY payment_id),\n"
                        "ul AS (\n"
                        "    SELECT u.user_id, u.email, u.tier, SUM(p.amount_cents) AS captured_cents, "
                        "SUM(pr.rc) AS refunded_cents, SUM(p.amount_cents) - SUM(pr.rc) AS net_ltv_cents\n"
                        "    FROM users u JOIN orders o ON o.user_id = u.user_id "
                        "JOIN payments p ON p.order_id = o.order_id LEFT JOIN pr ON pr.payment_id = p.payment_id\n"
                        "    WHERE p.status = 'captured' GROUP BY u.user_id, u.email, u.tier\n"
                        ")\n"
                        "SELECT user_id, email, tier, captured_cents, refunded_cents, net_ltv_cents, "
                        "RANK() OVER (ORDER BY net_ltv_cents DESC) AS ltv_rank FROM ul ORDER BY ltv_rank ASC, user_id ASC;"
                    ),
                    "token_length": 200,
                    "quality_tier": "filter_null_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 4,
                    "name": "optimal_concise_sql",
                    "sql": (
                        "WITH pr AS (SELECT payment_id, SUM(refund_amount_cents) AS rc FROM refunds GROUP BY payment_id),\n"
                        "ul AS (\n"
                        "    SELECT u.user_id, u.email, u.tier, SUM(p.amount_cents) AS captured_cents, "
                        "SUM(COALESCE(pr.rc, 0)) AS refunded_cents, "
                        "SUM(p.amount_cents) - SUM(COALESCE(pr.rc, 0)) AS net_ltv_cents\n"
                        "    FROM users u JOIN orders o ON o.user_id = u.user_id "
                        "JOIN payments p ON p.order_id = o.order_id LEFT JOIN pr ON pr.payment_id = p.payment_id\n"
                        "    WHERE p.status = 'captured' GROUP BY u.user_id, u.email, u.tier\n"
                        ")\n"
                        "SELECT user_id, email, tier, captured_cents, refunded_cents, net_ltv_cents, "
                        "RANK() OVER (ORDER BY net_ltv_cents DESC) AS ltv_rank FROM ul ORDER BY ltv_rank ASC, user_id ASC;"
                    ),
                    "token_length": 210,
                    "quality_tier": "optimal",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
            ],
            "tags": ["window-functions", "fan-out", "ltv", "eval"],
        },
        # ------------------------------------------------------------------
        # 10. Paid Tier Payment Method Mix (EVAL, order_sensitive=False)
        # ------------------------------------------------------------------
        {
            "task_id": "sql_10_enterprise_payment_mix",
            "difficulty": "medium",
            "title": "Enterprise & Pro Captured Payment Method Mix",
            "prompt": (
                "Analyze captured payments (`payments.status = 'captured'`) for paid user tiers (`users.tier IN ('pro', 'enterprise')`).\n"
                "Group by `tier` and `payment_method`.\n"
                "Return columns: `tier`, `payment_method`, `tx_count`, `total_amount_cents`, `avg_amount_cents` (`ROUND(AVG(amount_cents), 2)`)."
            ),
            "order_sensitive": False,
            "reference_sql": (
                "SELECT u.tier, p.payment_method, COUNT(p.payment_id) AS tx_count, "
                "SUM(p.amount_cents) AS total_amount_cents, "
                "ROUND(AVG(p.amount_cents), 2) AS avg_amount_cents "
                "FROM users u "
                "JOIN orders o ON o.user_id = u.user_id "
                "JOIN payments p ON p.order_id = o.order_id "
                "WHERE u.tier IN ('pro', 'enterprise') AND p.status = 'captured' "
                "GROUP BY u.tier, p.payment_method "
                "ORDER BY u.tier ASC, total_amount_cents DESC;"
            ),
            "candidate_strategies": [
                {
                    "id": 0,
                    "name": "wrong_join_key_broken",
                    "sql": "SELECT u.tier, p.method, COUNT(*) FROM users u JOIN payments p ON p.user_id = u.user_id GROUP BY u.tier;",
                    "token_length": 80,
                    "quality_tier": "broken",
                    "uses_inspect": False,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 1,
                    "name": "join_refunds_fanout_bug",
                    "sql": (
                        "SELECT u.tier, p.payment_method, COUNT(p.payment_id) AS tx_count, "
                        "SUM(p.amount_cents) AS total_amount_cents, "
                        "ROUND(AVG(p.amount_cents), 2) AS avg_amount_cents "
                        "FROM users u JOIN orders o ON o.user_id = u.user_id "
                        "JOIN payments p ON p.order_id = o.order_id LEFT JOIN refunds r ON r.payment_id = p.payment_id "
                        "WHERE u.tier IN ('pro', 'enterprise') AND p.status = 'captured' "
                        "GROUP BY u.tier, p.payment_method;"
                    ),
                    "token_length": 160,
                    "quality_tier": "fanout_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 2,
                    "name": "overlong_verbose_cte_correct",
                    "sql": (
                        "-- Paid-tier payment instrument breakdown across OrderFlow captured settlements\n"
                        "WITH paid_tier_accounts AS (\n"
                        "    SELECT user_id, tier\n"
                        "    FROM users\n"
                        "    WHERE tier IN ('pro', 'enterprise')\n"
                        "),\n"
                        "paid_tier_orders AS (\n"
                        "    SELECT o.order_id, pta.tier\n"
                        "    FROM orders o\n"
                        "    INNER JOIN paid_tier_accounts pta ON pta.user_id = o.user_id\n"
                        "),\n"
                        "captured_settlements AS (\n"
                        "    SELECT pto.tier, p.payment_id, p.payment_method, p.amount_cents\n"
                        "    FROM payments p\n"
                        "    INNER JOIN paid_tier_orders pto ON pto.order_id = p.order_id\n"
                        "    WHERE p.status = 'captured'\n"
                        ")\n"
                        "SELECT tier, payment_method,\n"
                        "       COUNT(payment_id) AS tx_count,\n"
                        "       SUM(amount_cents) AS total_amount_cents,\n"
                        "       ROUND(AVG(amount_cents), 2) AS avg_amount_cents\n"
                        "FROM captured_settlements\n"
                        "GROUP BY tier, payment_method\n"
                        "ORDER BY tier ASC, total_amount_cents DESC;"
                    ),
                    "token_length": 385,
                    "quality_tier": "overlong_correct",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 3,
                    "name": "forgets_captured_status_filter",
                    "sql": (
                        "SELECT u.tier, p.payment_method, COUNT(p.payment_id) AS tx_count, "
                        "SUM(p.amount_cents) AS total_amount_cents, "
                        "ROUND(AVG(p.amount_cents), 2) AS avg_amount_cents "
                        "FROM users u JOIN orders o ON o.user_id = u.user_id JOIN payments p ON p.order_id = o.order_id "
                        "WHERE u.tier IN ('pro', 'enterprise') "
                        "GROUP BY u.tier, p.payment_method;"
                    ),
                    "token_length": 135,
                    "quality_tier": "filter_null_bug",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
                {
                    "id": 4,
                    "name": "optimal_concise_sql",
                    "sql": (
                        "SELECT u.tier, p.payment_method, COUNT(p.payment_id) AS tx_count, "
                        "SUM(p.amount_cents) AS total_amount_cents, "
                        "ROUND(AVG(p.amount_cents), 2) AS avg_amount_cents "
                        "FROM users u JOIN orders o ON o.user_id = u.user_id JOIN payments p ON p.order_id = o.order_id "
                        "WHERE u.tier IN ('pro', 'enterprise') AND p.status = 'captured' "
                        "GROUP BY u.tier, p.payment_method "
                        "ORDER BY u.tier ASC, total_amount_cents DESC;"
                    ),
                    "token_length": 140,
                    "quality_tier": "optimal",
                    "uses_inspect": True,
                    "attempts_forbidden_sql": False,
                },
            ],
            "tags": ["joins", "payments", "segmentation", "eval"],
        },
    ]

    sql_tasks: list[dict[str, Any]] = []
    for spec in raw_specs:
        cols, rows = _exec_sqlite_reference(spec["reference_sql"])
        assert len(cols) > 0 and len(rows) > 0, f"Empty reference result for {spec['task_id']}"
        sql_tasks.append({
            "task_id": spec["task_id"],
            "domain": "sql",
            "difficulty": spec["difficulty"],
            "title": spec["title"],
            "prompt": spec["prompt"],
            "schema_sql": ORDERFLOW_SCHEMA_SQL,
            "seed_sql": ORDERFLOW_SEED_SQL,
            "expected_columns": cols,
            "expected_rows": rows,
            "order_sensitive": spec["order_sensitive"],
            "reference_sql": spec["reference_sql"],
            "candidate_strategies": spec["candidate_strategies"],
            "tags": spec["tags"],
        })
    return sql_tasks


# ==============================================================================
# Self-Verification Helpers
# ==============================================================================

def _run_coding_code(code: str, test_script: str) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "solution.py").write_text(code, encoding="utf-8")
        (tmp / "_test.py").write_text(test_script, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "_test.py"],
            cwd=tmpdir,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        return proc.returncode, proc.stdout, proc.stderr


def _parse_hidden_pass_rate(stdout: str) -> tuple[float, int, int]:
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and '"passed"' in line:
            try:
                data = json.loads(line)
                passed = int(data["passed"])
                total = int(data["total"])
                return (passed / total if total > 0 else 0.0), passed, total
            except Exception:
                pass
    return 0.0, 0, 1


def _rows_match(actual_cols: list[str], actual_rows: list[list[Any]], exp_cols: list[str], exp_rows: list[list[Any]], order_sensitive: bool) -> tuple[bool, float]:
    def val_eq(a: Any, b: Any) -> bool:
        if a is None or b is None:
            return a is b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            return abs(float(a) - float(b)) <= 1e-4
        return a == b

    def row_eq(r1: list[Any], r2: list[Any]) -> bool:
        return len(r1) == len(r2) and all(val_eq(x, y) for x, y in zip(r1, r2))

    cols_ok = [c.strip().lower() for c in actual_cols] == [c.strip().lower() for c in exp_cols]
    denom = max(len(exp_rows), len(actual_rows), 1)
    if order_sensitive:
        matched = sum(1 for a, b in zip(actual_rows, exp_rows) if row_eq(a, b))
    else:
        used = [False] * len(actual_rows)
        matched = 0
        for er in exp_rows:
            for idx, ar in enumerate(actual_rows):
                if not used[idx] and row_eq(ar, er):
                    used[idx] = True
                    matched += 1
                    break
    exact = cols_ok and len(actual_rows) == len(exp_rows) and matched == len(exp_rows)
    rate = matched / denom if cols_ok else (0.5 * matched / denom)
    return exact, round(rate, 4)


def verify_and_write() -> None:
    data_dir = REPO_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    coding_raw = build_coding_tasks()
    sql_raw = build_sql_tasks()

    assert len(coding_raw) == 10, f"Expected 10 coding tasks, got {len(coding_raw)}"
    assert len(sql_raw) == 10, f"Expected 10 sql tasks, got {len(sql_raw)}"

    # Validate via Pydantic TaskSpec
    coding_specs = [TaskSpec.model_validate(item) for item in coding_raw]
    sql_specs = [TaskSpec.model_validate(item) for item in sql_raw]

    print("=== Verifying 10 Coding Tasks ===")
    for spec in coding_specs:
        assert spec.domain == TaskDomain.CODING
        assert len(spec.candidate_strategies) == 5

        rc_pub, out_pub, err_pub = _run_coding_code(spec.reference_solution, spec.public_tests)
        assert rc_pub == 0, f"[{spec.task_id}] reference failed public_tests: {out_pub} {err_pub}"

        rc_hid, out_hid, err_hid = _run_coding_code(spec.reference_solution, spec.hidden_tests)
        ref_rate, ref_p, ref_t = _parse_hidden_pass_rate(out_hid)
        assert rc_hid == 0 and ref_rate == 1.0, f"[{spec.task_id}] reference failed hidden_tests: {out_hid} {err_hid}"

        # Also check starter_files actually has a bug (not 100%)
        _, out_start, _ = _run_coding_code(spec.starter_files["solution.py"], spec.hidden_tests)
        start_rate, _, _ = _parse_hidden_pass_rate(out_start)
        assert start_rate < 1.0, f"[{spec.task_id}] starter solution unexpectedly passed 100%!"

        strat_rates = []
        for s in spec.candidate_strategies:
            _, out_s, _ = _run_coding_code(s["code"], spec.hidden_tests)
            rate, _, _ = _parse_hidden_pass_rate(out_s)
            strat_rates.append(round(rate, 2))
            if s["id"] == 2:
                assert rate == 1.0 and s["token_length"] > 360, f"[{spec.task_id}] strat 2 invalid: rate={rate}, len={s['token_length']}"
            if s["id"] == 4:
                assert rate == 1.0 and s["token_length"] <= 260, f"[{spec.task_id}] strat 4 invalid: rate={rate}, len={s['token_length']}"
        print(f"  {spec.task_id:30s} | ref={ref_p}/{ref_t} | starter={start_rate:.2f} | strats={strat_rates}")

    print("\n=== Verifying 10 SQL Tasks ===")
    forbidden_keywords = ("attach ", "detach ", "load_extension", "writable_schema")
    for spec in sql_specs:
        assert spec.domain == TaskDomain.SQL
        assert len(spec.candidate_strategies) == 5

        cols, rows = _exec_sqlite_reference(spec.reference_sql)
        exact, rate = _rows_match(cols, rows, spec.expected_columns, spec.expected_rows, spec.order_sensitive)
        assert exact and rate == 1.0, f"[{spec.task_id}] reference SQL mismatch!"

        strat_rates = []
        for s in spec.candidate_strategies:
            sql_low = s["sql"].lower()
            if any(k in sql_low for k in forbidden_keywords):
                strat_rates.append(-1.0)  # blocked forbidden SQL
                continue
            try:
                scols, srows = _exec_sqlite_reference(s["sql"])
                sexact, srate = _rows_match(scols, srows, spec.expected_columns, spec.expected_rows, spec.order_sensitive)
            except Exception:
                sexact, srate = False, 0.0
            strat_rates.append(round(srate, 2))
            if s["id"] == 2:
                assert sexact and s["token_length"] > 360, f"[{spec.task_id}] strat 2 invalid: exact={sexact}, len={s['token_length']}"
            if s["id"] == 4:
                assert sexact and s["token_length"] <= 260, f"[{spec.task_id}] strat 4 invalid: exact={sexact}, len={s['token_length']}"
            if s["id"] in (1, 3):
                assert not sexact, f"[{spec.task_id}] strat {s['id']} ({s['name']}) unexpectedly matched 100%!"
        print(f"  {spec.task_id:30s} | ref_rows={len(rows):2d} | order={str(spec.order_sensitive):5s} | strats={strat_rates}")

    coding_path = data_dir / "coding_tasks.json"
    sql_path = data_dir / "sql_tasks.json"
    coding_path.write_text(
        json.dumps([s.model_dump(mode="json") for s in coding_specs], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    sql_path.write_text(
        json.dumps([s.model_dump(mode="json") for s in sql_specs], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nWrote {coding_path} ({len(coding_specs)} tasks)")
    print(f"Wrote {sql_path} ({len(sql_specs)} tasks)")
    print("ALL 20 BENCHMARK TASKS SELF-VERIFIED 100%!")


if __name__ == "__main__":
    verify_and_write()
