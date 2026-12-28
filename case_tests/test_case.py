"""inference_delta.case.validate_case 的验收测试，只用 unittest 和标准库。

在仓库根目录运行::

    python -m unittest discover -s case_tests

基案是 cases/opt-1.3b-a100-b8-s512-g128/case.json。每个用例都从基案的全新副本出发，
只改要考察的那一处，再断言 validate_case 原样返回，或者抛出 CaseError。
这里只校验计划本身：不联网，不加载模型，不导入 torch 或 vLLM，不需要 GPU。
文件读取、重复键和命令行入口由同目录的 test_cli.py 覆盖。
"""

import json
import unittest
from pathlib import Path

from inference_delta.case import CaseError, validate_case

REPO_ROOT = Path(__file__).resolve().parent.parent
CASE_PATH = REPO_ROOT / "cases" / "opt-1.3b-a100-b8-s512-g128" / "case.json"

# 首轮约定：模型和 tokenizer 固定在同一个完整提交。
AGREED_REVISION = "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62"
# 两个格式合法、但不是约定值的提交号，只用来制造“两边不一致”。
OTHER_REVISION = "0123456789abcdef0123456789abcdef01234567"
NEAR_REVISION = AGREED_REVISION[:-1] + "3"

# 测试依赖的字段路径。接口改名时只需要改这里。
GPU_COUNT = ("hardware", "count")
MODEL_REVISION = ("model", "revision")
TOKENIZER_REVISION = ("tokenizer", "revision")
TENSOR_PARALLEL = ("engine", "tensor_parallel_size")
MAX_MODEL_LEN = ("engine", "max_model_len")
PREFIX_CACHING = ("engine", "enable_prefix_caching")
INPUT_TOKENS = ("workload", "input_tokens")
OUTPUT_TOKENS = ("workload", "output_tokens")
REPORT_SEPARATELY = ("measurement", "report_separately")
COLD_PHASE = ("measurement", "cold_first_request")
WARM_PHASE = ("measurement", "warm_steady_state")
COLD_WARMUP = COLD_PHASE + ("warmup_batches",)
WARM_WARMUP = WARM_PHASE + ("warmup_batches",)


def get_at(case, path):
    node = case
    for key in path:
        node = node[key]
    return node


def set_at(case, path, value):
    get_at(case, path[:-1])[path[-1]] = value


def del_at(case, path):
    del get_at(case, path[:-1])[path[-1]]


def walk(node, path=()):
    """先序遍历嵌套对象，产出 (路径, 值)。根的路径是空元组，数组按一个值处理。"""
    yield path, node
    if isinstance(node, dict):
        for key, child in node.items():
            yield from walk(child, path + (key,))


def dotted(path):
    return ".".join(path) if path else "<根>"


def wrong_typed(value):
    """返回几个与 value 的 JSON 类型不同的替换值。

    整数和布尔的替换值特意保持“相等”：1 == 1.0 == True，0 == False。
    只用 == 比较、或只用 isinstance(x, int) 判断的实现会被它们骗过。
    """
    if isinstance(value, bool):  # bool 是 int 的子类，必须先判断
        return [int(value), str(value).lower(), None]
    if isinstance(value, int):
        swaps = [float(value), str(value), None]
        if value in (0, 1):
            swaps.append(bool(value))
        return swaps
    if isinstance(value, float):
        return [str(value), None, [value]]
    if isinstance(value, str):
        return [None, 0, [value]]
    if value is None:
        return [False, 0, "", [], {}]
    if isinstance(value, dict):
        return [None, [], "", 0]
    if isinstance(value, list):
        return [None, {}, "", 0]
    raise TypeError(f"基案里出现了 JSON 之外的类型：{type(value).__name__}")


class CaseTestBase(unittest.TestCase):
    """提供基案的全新副本和两个断言。"""

    @classmethod
    def setUpClass(cls):
        cls.case_text = CASE_PATH.read_text(encoding="utf-8")

    def setUp(self):
        self.case = self.fresh()

    def fresh(self):
        return json.loads(self.case_text)

    def assert_valid(self, case):
        try:
            return validate_case(case)
        except CaseError as error:
            raise self.failureException(f"应当通过校验，却被拒绝：{error}") from None

    def assert_rejected(self, case):
        # 抛出 CaseError 以外的异常会直接报错，那同样不符合约定。
        with self.assertRaises(CaseError):
            validate_case(case)

    def accept_with(self, path, value):
        case = self.fresh()
        set_at(case, path, value)
        self.assert_valid(case)

    def reject_with(self, path, value):
        case = self.fresh()
        set_at(case, path, value)
        self.assert_rejected(case)


class BaseCaseTest(CaseTestBase):
    """仓库里的基案本身。"""

    def test_case_error_is_a_value_error(self):
        self.assertTrue(issubclass(CaseError, ValueError))

    def test_base_case_is_returned_as_is(self):
        self.assertIs(validate_case(self.case), self.case, "校验成功应原样返回传入的 dict")

    def test_base_case_is_not_changed_by_validation(self):
        before = json.dumps(self.case, sort_keys=True)
        validate_case(self.case)
        self.assertEqual(json.dumps(self.case, sort_keys=True), before)

    def test_base_case_keeps_the_first_round_agreement(self):
        """基案不能悄悄改数：单卡 TP1，每条 512 入 128 出，窗口不超过 2048。"""
        case = self.case
        self.assertEqual(get_at(case, GPU_COUNT), 1)
        self.assertEqual(get_at(case, TENSOR_PARALLEL), 1)
        self.assertEqual(get_at(case, INPUT_TOKENS), 512)
        self.assertEqual(get_at(case, OUTPUT_TOKENS), 128)
        self.assertLessEqual(get_at(case, MAX_MODEL_LEN), 2048)
        self.assertIs(get_at(case, PREFIX_CACHING), False)
        self.assertIs(get_at(case, REPORT_SEPARATELY), True)
        self.assertEqual(get_at(case, COLD_WARMUP), 0)


class UnknownAndMissingFieldTest(CaseTestBase):
    """每一层对象都不接受未知字段，也不允许缺字段。"""

    def test_unknown_field_is_rejected_in_every_object(self):
        objects = [path for path, node in walk(self.case) if isinstance(node, dict)]
        self.assertIn((), objects)
        for path in objects:
            for value in ("x", None):
                with self.subTest(inside=dotted(path), value=repr(value)):
                    case = self.fresh()
                    get_at(case, path)["unexpected_field"] = value
                    self.assert_rejected(case)

    def test_results_do_not_belong_in_a_planned_case(self):
        """案例只描述计划，性能数字写不进去。"""
        additions = (
            ((), "results", {"tokens_per_second": 1.0}),
            (("measurement",), "speedup", 1.0),
            (COLD_PHASE, "latency_ms", 1.0),
            (WARM_PHASE, "tokens_per_second", 1.0),
        )
        for path, key, value in additions:
            with self.subTest(inside=dotted(path), key=key):
                case = self.fresh()
                get_at(case, path)[key] = value
                self.assert_rejected(case)

    def test_every_field_of_the_base_case_is_required(self):
        fields = [path for path, _ in walk(self.case) if path]
        self.assertTrue(fields)
        for path in fields:
            with self.subTest(removed=dotted(path)):
                case = self.fresh()
                del_at(case, path)
                self.assert_rejected(case)

    def test_empty_case_is_rejected(self):
        self.assert_rejected({})


class StrictTypeTest(CaseTestBase):
    """类型必须精确，数值相等但类型不同的值也要拒绝。"""

    def test_case_must_be_an_object(self):
        for value in (None, [], "", 0, 1.5, True, [self.fresh()], self.case_text):
            with self.subTest(type=type(value).__name__):
                self.assert_rejected(value)

    def test_every_section_must_be_an_object(self):
        sections = [path for path, node in walk(self.case) if path and isinstance(node, dict)]
        self.assertTrue(sections)
        for path in sections:
            for value in wrong_typed({}):
                with self.subTest(section=dotted(path), value=repr(value)):
                    self.reject_with(path, value)

    def test_every_field_rejects_a_value_of_another_type(self):
        for path, value in walk(self.case):
            # 稳态预热批次数同时接受 null 和正整数，由 MeasurementBoundaryTest 单独覆盖。
            if isinstance(value, dict) or path == WARM_WARMUP:
                continue
            for swap in wrong_typed(value):
                with self.subTest(field=dotted(path), value=repr(swap)):
                    self.reject_with(path, swap)

    def test_bool_does_not_pass_for_an_integer(self):
        """True == 1、False == 0：两处同写 true 时数量依然“一致”，只有类型检查拦得住。"""
        changes = (
            {GPU_COUNT: True},
            {TENSOR_PARALLEL: True},
            {GPU_COUNT: True, TENSOR_PARALLEL: True},
            {COLD_WARMUP: False},
            {WARM_WARMUP: True},
        )
        for change in changes:
            with self.subTest(change={dotted(path): value for path, value in change.items()}):
                case = self.fresh()
                for path, value in change.items():
                    set_at(case, path, value)
                self.assert_rejected(case)

    def test_integer_does_not_pass_for_a_bool(self):
        for path, value in ((PREFIX_CACHING, 0), (REPORT_SEPARATELY, 1)):
            with self.subTest(field=dotted(path), value=value):
                self.reject_with(path, value)


class RevisionDriftTest(CaseTestBase):
    """模型和 tokenizer 都固定到同一个完整提交，防止 revision 漂移。"""

    # 会随时间移动的引用，或者不完整、不合法的提交号。
    UNPINNED = (
        "main",
        "master",
        "HEAD",
        "latest",
        "refs/heads/main",
        "v1.0",
        "",
        AGREED_REVISION[:7],
        AGREED_REVISION[:12],
        AGREED_REVISION[:39],
        AGREED_REVISION + "0",
        "g" * 40,
    )

    def test_base_case_pins_the_agreed_commit(self):
        self.assertEqual(get_at(self.case, MODEL_REVISION), AGREED_REVISION)
        self.assertEqual(get_at(self.case, TOKENIZER_REVISION), AGREED_REVISION)

    def test_unpinned_revision_is_rejected_even_when_both_sides_agree(self):
        """两边写成同一个分支名时彼此一致，但都会随上游移动。"""
        for revision in self.UNPINNED:
            with self.subTest(revision=revision):
                case = self.fresh()
                set_at(case, MODEL_REVISION, revision)
                set_at(case, TOKENIZER_REVISION, revision)
                self.assert_rejected(case)

    def test_each_revision_must_be_a_full_commit(self):
        for path in (MODEL_REVISION, TOKENIZER_REVISION):
            for revision in self.UNPINNED:
                with self.subTest(field=dotted(path), revision=revision):
                    self.reject_with(path, revision)

    def test_model_and_tokenizer_must_use_the_same_commit(self):
        """两边各自都是合法的完整提交，只是不相同。"""
        for path in (MODEL_REVISION, TOKENIZER_REVISION):
            for revision in (OTHER_REVISION, NEAR_REVISION):
                with self.subTest(changed=dotted(path), revision=revision):
                    self.reject_with(path, revision)


class EngineMatchesHardwareTest(CaseTestBase):
    """engine.tensor_parallel_size 与 hardware.count 一致，前缀缓存关闭。"""

    def test_tensor_parallel_size_must_equal_gpu_count(self):
        count = get_at(self.case, GPU_COUNT)
        for path in (TENSOR_PARALLEL, GPU_COUNT):
            with self.subTest(changed=dotted(path), value=count + 1):
                self.reject_with(path, count + 1)

    def test_prefix_caching_must_be_false(self):
        for value in (True, 1, 0, None, "false", "off"):
            with self.subTest(value=repr(value)):
                self.reject_with(PREFIX_CACHING, value)


class ContextBudgetTest(CaseTestBase):
    """workload.input_tokens + output_tokens 不得超过 engine.max_model_len。"""

    def setUp(self):
        super().setUp()
        self.input_tokens = get_at(self.case, INPUT_TOKENS)
        self.output_tokens = get_at(self.case, OUTPUT_TOKENS)
        self.limit = get_at(self.case, MAX_MODEL_LEN)
        self.used = self.input_tokens + self.output_tokens

    def test_request_may_fill_max_model_len_exactly(self):
        """恰好用满不算超过。"""
        self.accept_with(MAX_MODEL_LEN, self.used)

    def test_max_model_len_one_token_short_is_rejected(self):
        self.reject_with(MAX_MODEL_LEN, self.used - 1)

    def test_longer_input_or_output_is_rejected(self):
        """输入和输出各自都没到上限，合计多出 1 个 token。"""
        changes = (
            (INPUT_TOKENS, self.limit - self.output_tokens + 1),
            (OUTPUT_TOKENS, self.limit - self.input_tokens + 1),
        )
        for path, value in changes:
            with self.subTest(field=dotted(path), value=value):
                self.reject_with(path, value)

    def test_negative_tokens_cannot_offset_the_budget(self):
        """输出单独就超过上限时，不能靠负的输入把合计拉回上限以内。"""
        case = self.fresh()
        set_at(case, OUTPUT_TOKENS, self.limit + 1)
        set_at(case, INPUT_TOKENS, -1)
        self.assert_rejected(case)


class MeasurementBoundaryTest(CaseTestBase):
    """冷进程首次请求和预热后稳态分开测、分开报。"""

    def test_phases_must_be_reported_separately(self):
        for value in (False, 1, 0, None, "true"):
            with self.subTest(value=repr(value)):
                self.reject_with(REPORT_SEPARATELY, value)

    def test_cold_first_request_must_not_warm_up(self):
        for value in (1, 2, -1, None, False, 0.0, "0"):
            with self.subTest(value=repr(value)):
                self.reject_with(COLD_WARMUP, value)

    def test_warm_steady_state_warmup_may_be_undecided_or_a_positive_integer(self):
        for value in (None, 1, 2, 16):
            with self.subTest(value=repr(value)):
                self.accept_with(WARM_WARMUP, value)

    def test_warm_steady_state_warmup_rejects_anything_else(self):
        for value in (0, -1, 1.5, 2.0, "2", "", True, False, [], [2], {}):
            with self.subTest(value=repr(value)):
                self.reject_with(WARM_WARMUP, value)
