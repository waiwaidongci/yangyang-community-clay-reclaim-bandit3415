from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest

from service.application import Application
from service.domain.workflow import ACTIONS, REPLAY_ACTIONS, configure
from service.errors import ServiceError
from service.scenario import load_steps, play
from tests import FIXTURE_DIRECTORY


def bag_input(bag, carts, slips, max_overpay, avg_lookup_budget):
    return {"bag": bag,
            "carts": [{"cart": cart, "weight_g": weight} for cart, weight in carts],
            "slips": [{"slip": slip, "verdict": verdict, "carts": possible,
                       "lookup_fee": fee} for slip, verdict, possible, fee in slips],
            "max_overpay": max_overpay, "avg_lookup_budget": avg_lookup_budget}


class SettlementTestCase(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.app = Application(Path(self.directory.name) / "settlement.sqlite3",
                               configure, ACTIONS, REPLAY_ACTIONS)

    def dispatch(self, action, data, request_id=None):
        return self.app.dispatch(action, data, request_id)[0]

    def open_bag(self, *args, **kwargs):
        return self.dispatch("open-mud-bag", bag_input(*args, **kwargs))


class FairBuyoutPricing(SettlementTestCase):
    def test_single_qualified_blurred_slip_pays_333(self):
        # 100克、100克、800克三车，三张单车号都糊了，只有一张合格。
        result = self.open_bag("bag-blurred-1", [("c1", 100), ("c2", 100), ("c3", 800)],
                               [("s1", "qualified", ["c1", "c2", "c3"], 30),
                                ("s2", "rejected", ["c1", "c2", "c3"], 30),
                                ("s3", "rejected", ["c1", "c2", "c3"], 30)],
                               max_overpay=10000, avg_lookup_budget=0)
        self.assertEqual(result["matchings"], 6)
        self.assertEqual(result["next_move"], {"move": "settle", "pay": 333})
        self.assertEqual(result["worst_overpay"], 233)
        self.assertEqual(result["expected_lookup_fee"],
                         {"numerator": 0, "denominator": 1, "rounded_cents": 0})
        self.assertTrue(result["budgets"]["manager_kept"])
        self.assertTrue(result["budgets"]["accountant_kept"])

    def test_two_qualified_blurred_slips_pay_667(self):
        result = self.open_bag("bag-blurred-2", [("c1", 100), ("c2", 100), ("c3", 800)],
                               [("s1", "qualified", ["c1", "c2", "c3"], 30),
                                ("s2", "qualified", ["c1", "c2", "c3"], 30),
                                ("s3", "rejected", ["c1", "c2", "c3"], 30)],
                               max_overpay=10000, avg_lookup_budget=0)
        self.assertEqual(result["next_move"], {"move": "settle", "pay": 667})
        self.assertEqual(result["worst_overpay"], 467)

    def test_buyout_rounds_half_cent_up(self):
        result = self.open_bag("bag-half", [("c1", 100), ("c2", 201)],
                               [("s1", "qualified", ["c1", "c2"], 30),
                                ("s2", "rejected", ["c1", "c2"], 30)],
                               max_overpay=100, avg_lookup_budget=0)
        self.assertEqual(result["next_move"], {"move": "settle", "pay": 151})
        self.assertEqual(result["worst_overpay"], 51)

    def test_exact_identification_when_cheaper_than_risk(self):
        # 一张合格一张退回，可能车号都是100克和900克；认一张花30分。
        result = self.open_bag("bag-pair", [("c1", 100), ("c2", 900)],
                               [("s1", "qualified", ["c1", "c2"], 30),
                                ("s2", "rejected", ["c1", "c2"], 30)],
                               max_overpay=100, avg_lookup_budget=10)
        # 不查立刻付500分，最坏多付400分，守不住经理的100分；查一次花30分按实款走。
        self.assertEqual(result["next_move"], {"move": "lookup", "slip": "s1", "fee": 30})
        self.assertEqual(result["worst_overpay"], 0)
        self.assertEqual(result["expected_lookup_fee"],
                         {"numerator": 30, "denominator": 1, "rounded_cents": 30})
        self.assertTrue(result["budgets"]["manager_kept"])
        self.assertFalse(result["budgets"]["accountant_kept"])  # 30分超过会计的10分
        answers = result["plan"]["answers"]
        self.assertEqual(answers, {"c1": {"move": "settle", "pay": 100},
                                   "c2": {"move": "settle", "pay": 900}})


class ArchiveExample(SettlementTestCase):
    """档案室那袋：甲乙丙丁四车，头两张单合格，后两张退回。"""

    CARTS = [("甲", 100), ("乙", 200), ("丙", 450), ("丁", 900)]
    SLIPS = [("slip-1", "qualified", ["甲", "乙", "丙", "丁"], 30),
             ("slip-2", "qualified", ["甲", "乙"], 10),
             ("slip-3", "rejected", ["甲", "乙", "丙", "丁"], 17),
             ("slip-4", "rejected", ["甲", "乙", "丁"], 25)]

    def open_archive_bag(self):
        return self.open_bag("bag-archive", self.CARTS, self.SLIPS,
                             max_overpay=0, avg_lookup_budget=32)

    def test_plan_stays_within_both_budgets(self):
        result = self.open_archive_bag()
        self.assertEqual(result["matchings"], 8)
        self.assertEqual(result["worst_overpay"], 0)
        self.assertEqual(result["expected_lookup_fee"],
                         {"numerator": 32, "denominator": 1, "rounded_cents": 32})
        self.assertEqual(result["budgets"], {"max_overpay": 0, "avg_lookup_budget": 32,
                                             "manager_kept": True, "accountant_kept": True})
        self.assertEqual(result["next_move"], {"move": "lookup", "slip": "slip-3", "fee": 17})

    def test_plan_tree_is_deterministic_per_answer(self):
        plan = self.open_archive_bag()["plan"]
        self.assertEqual(plan["move"], "lookup")
        self.assertEqual(plan["slip"], "slip-3")
        self.assertEqual(plan["answers"]["甲"], {"move": "settle", "pay": 650})
        self.assertEqual(plan["answers"]["乙"], {"move": "settle", "pay": 550})
        third = plan["answers"]["丙"]
        self.assertEqual(third["move"], "lookup")
        self.assertEqual(third["slip"], "slip-4")
        self.assertEqual(third["fee"], 25)
        self.assertEqual(third["answers"], {"甲": {"move": "settle", "pay": 1100},
                                            "乙": {"move": "settle", "pay": 1000},
                                            "丁": {"move": "settle", "pay": 300}})
        fourth = plan["answers"]["丁"]
        self.assertEqual(fourth["move"], "lookup")
        self.assertEqual(fourth["slip"], "slip-2")
        self.assertEqual(fourth["fee"], 10)
        self.assertEqual(fourth["answers"], {"甲": {"move": "settle", "pay": 550},
                                             "乙": {"move": "settle", "pay": 650}})

    def test_full_counter_flow_records_money_once(self):
        self.open_archive_bag()
        with self.assertRaises(ServiceError) as premature:
            self.dispatch("settle-mud-bag", {"bag": "bag-archive"})
        self.assertEqual(premature.exception.status, 409)
        self.assertEqual(premature.exception.code, "lookup_pending")

        first = self.dispatch("report-slip-lookup",
                              {"bag": "bag-archive", "slip": "slip-3", "cart": "丙"})
        self.assertTrue(first["recorded"])
        self.assertEqual(first["lookup_fees"], 17)
        self.assertEqual(first["next_move"], {"move": "lookup", "slip": "slip-4", "fee": 25})

        # 同一趟查档重复上报，不重复收费。
        replay = self.dispatch("report-slip-lookup",
                               {"bag": "bag-archive", "slip": "slip-3", "cart": "丙"})
        self.assertFalse(replay["recorded"])
        self.assertEqual(replay["lookup_fees"], 17)

        second = self.dispatch("report-slip-lookup",
                               {"bag": "bag-archive", "slip": "slip-4", "cart": "丁"})
        self.assertEqual(second["lookup_fees"], 42)
        self.assertEqual(second["next_move"], {"move": "settle", "pay": 300})

        settled = self.dispatch("settle-mud-bag", {"bag": "bag-archive"})
        self.assertEqual(settled, {"bag": "bag-archive", "settled": True, "paid": 300,
                                   "lookup_fees": 42, "difference": None})
        again = self.dispatch("settle-mud-bag", {"bag": "bag-archive"})
        self.assertFalse(again["settled"])
        self.assertEqual(again["paid"], 300)

        manifest = self.dispatch("record-mud-manifest",
                                 {"bag": "bag-archive",
                                  "assignment": {"slip-1": "乙", "slip-2": "甲",
                                                 "slip-3": "丙", "slip-4": "丁"}})
        self.assertTrue(manifest["recorded"])
        self.assertEqual(manifest["due"], 300)
        self.assertEqual(manifest["difference"], 0)
        self.assertEqual(manifest["cart_verdicts"],
                         {"甲": "qualified", "乙": "qualified",
                          "丙": "rejected", "丁": "rejected"})

        view = self.dispatch("read-mud-settlement", {"bag": "bag-archive"})
        self.assertEqual(view["status"], "settled")
        self.assertEqual(view["settlement"]["paid"], 300)
        self.assertEqual(view["settlement"]["lookup_fees"], 42)
        self.assertEqual(view["progress"]["lookup_fees"], 42)
        self.assertIsNone(view["progress"]["next_move"])
        self.assertEqual(view["manifest"]["difference"], 0)

        # 化验员凭原车回执查认回的检验结果。
        result = self.dispatch("read-cart-result", {"cart": "丙"})
        self.assertEqual([row["verdict"] for row in result["results"]], ["rejected"])
        self.assertEqual(result["results"][0]["bag"], "bag-archive")

    def test_second_lookup_branch_through_second_slip(self):
        self.open_archive_bag()
        self.dispatch("report-slip-lookup",
                      {"bag": "bag-archive", "slip": "slip-3", "cart": "丁"})
        move = self.dispatch("report-slip-lookup",
                             {"bag": "bag-archive", "slip": "slip-2", "cart": "乙"})
        self.assertEqual(move["next_move"], {"move": "settle", "pay": 650})
        settled = self.dispatch("settle-mud-bag", {"bag": "bag-archive"})
        self.assertEqual(settled["paid"], 650)
        self.assertEqual(settled["lookup_fees"], 27)
        manifest = self.dispatch("record-mud-manifest",
                                 {"bag": "bag-archive",
                                  "assignment": {"slip-1": "丙", "slip-2": "乙",
                                                 "slip-3": "丁", "slip-4": "甲"}})
        self.assertEqual(manifest["due"], 650)
        self.assertEqual(manifest["difference"], 0)


class UnkeepableManagerBudget(SettlementTestCase):
    def test_two_lookups_cannot_always_keep_the_limit(self):
        # 六车三张合格单车号全糊，查两张也认不齐，经理的0分守不住也要说清。
        carts = [(f"cart-{i}", weight) for i, weight
                 in enumerate((100, 200, 300, 400, 500, 600))]
        all_carts = [cart for cart, _ in carts]
        slips = [(f"slip-{i}", "qualified" if i <= 3 else "rejected", all_carts, 1)
                 for i in range(1, 7)]
        result = self.open_bag("bag-heavy", carts, slips,
                               max_overpay=0, avg_lookup_budget=100)
        self.assertFalse(result["budgets"]["manager_kept"])
        self.assertEqual(result["worst_overpay"], 300)
        # 帕累托最优：查两张把最坏多付从直接买断的450分压到300分；
        # 首查认出100克或600克时直接买断已守住300分，平均查档费是准确分数5/3。
        self.assertEqual(result["plan"]["move"], "lookup")
        self.assertEqual(result["expected_lookup_fee"],
                         {"numerator": 5, "denominator": 3, "rounded_cents": 2})
        depth_zero = self.open_bag("bag-heavy-2", carts, slips,
                                   max_overpay=10**9, avg_lookup_budget=0)
        self.assertEqual(depth_zero["plan"], {"move": "settle", "pay": 1050})
        self.assertEqual(depth_zero["worst_overpay"], 450)
        self.assertLess(result["worst_overpay"], depth_zero["worst_overpay"])


class ValidationAndConflicts(SettlementTestCase):
    def test_unmatched_bag_returns_to_lab(self):
        with self.assertRaises(ServiceError) as caught:
            self.open_bag("bag-bad", [("c1", 100), ("c2", 200)],
                          [("s1", "qualified", ["c1"], 0),
                           ("s2", "rejected", ["c1"], 0)],
                          max_overpay=0, avg_lookup_budget=0)
        self.assertEqual(caught.exception.status, 409)
        self.assertEqual(caught.exception.code, "unmatched_bag")

    def test_invalid_inputs_are_rejected(self):
        base = bag_input("bag-v", [("c1", 100), ("c2", 200)],
                         [("s1", "qualified", ["c1", "c2"], 0),
                          ("s2", "rejected", ["c1", "c2"], 0)], 0, 0)
        bad_inputs = []
        bad_inputs.append({**base, "carts": [{"cart": "c1", "weight_g": 100}]})  # 车单不符
        bad_inputs.append({**base, "carts": [{"cart": "c1", "weight_g": 100},
                                             {"cart": "c1", "weight_g": 200}]})  # 重号
        bad_slip_verdict = bag_input("bag-v", [("c1", 100), ("c2", 200)],
                                     [("s1", "clean", ["c1", "c2"], 0),
                                      ("s2", "rejected", ["c1", "c2"], 0)], 0, 0)
        bad_inputs.append(bad_slip_verdict)
        bad_inputs.append(bag_input("bag-v", [("c1", 100), ("c2", 200)],
                                    [("s1", "qualified", ["c3"], 0),
                                     ("s2", "rejected", ["c1", "c2"], 0)], 0, 0))  # 未知车号
        bad_inputs.append(bag_input("bag-v", [("c1", 100), ("c2", 200)],
                                    [("s1", "qualified", ["c1", "c2"], -1),
                                     ("s2", "rejected", ["c1", "c2"], 0)], 0, 0))  # 负查档费
        bad_inputs.append(bag_input("bag-v", [(f"c{i}", 100) for i in range(7)],
                                    [(f"s{i}", "rejected", [f"c{i}"], 0) for i in range(7)],
                                    0, 0))  # 超过六车
        for data in bad_inputs:
            with self.assertRaises(ServiceError) as caught:
                self.dispatch("open-mud-bag", data)
            self.assertEqual(caught.exception.status, 422, data)

    def test_unknown_bag_is_404(self):
        for action, data in (("read-mud-settlement", {"bag": "none"}),
                             ("settle-mud-bag", {"bag": "none"}),
                             ("report-slip-lookup", {"bag": "none", "slip": "s", "cart": "c"}),
                             ("record-mud-manifest", {"bag": "none", "assignment": {}})):
            with self.assertRaises(ServiceError) as caught:
                self.dispatch(action, data)
            self.assertEqual(caught.exception.status, 404, action)
            self.assertEqual(caught.exception.code, "unknown_bag")

    def test_reopen_conflict_and_idempotent_replay(self):
        data = bag_input("bag-once", [("c1", 100), ("c2", 900)],
                         [("s1", "qualified", ["c1", "c2"], 30),
                          ("s2", "rejected", ["c1", "c2"], 30)], 100, 10)
        first = self.dispatch("open-mud-bag", data)
        self.assertTrue(first["opened"])
        reopened = self.dispatch("open-mud-bag", data)
        self.assertFalse(reopened["opened"])
        self.assertEqual(reopened["plan"], first["plan"])
        changed = bag_input("bag-once", [("c1", 100), ("c2", 901)],
                            [("s1", "qualified", ["c1", "c2"], 30),
                             ("s2", "rejected", ["c1", "c2"], 30)], 100, 10)
        with self.assertRaises(ServiceError) as caught:
            self.dispatch("open-mud-bag", changed)
        self.assertEqual(caught.exception.code, "bag_already_open")
        # 带 Idempotency-Key 的重试返回同一响应。
        _, first_try = self.app.dispatch("open-mud-bag", data, "req-open-1")
        _, replayed = self.app.dispatch("open-mud-bag", data, "req-open-1")
        self.assertFalse(first_try)
        self.assertTrue(replayed)

    def test_lookup_protocol_violations(self):
        self.open_bag("bag-proto", [("c1", 100), ("c2", 900)],
                      [("s1", "qualified", ["c1", "c2"], 30),
                       ("s2", "rejected", ["c1", "c2"], 30)], 100, 10)
        with self.assertRaises(ServiceError) as wrong_slip:
            self.dispatch("report-slip-lookup",
                          {"bag": "bag-proto", "slip": "s2", "cart": "c1"})
        self.assertEqual(wrong_slip.exception.code, "unexpected_slip")
        with self.assertRaises(ServiceError) as wrong_cart:
            self.dispatch("report-slip-lookup",
                          {"bag": "bag-proto", "slip": "s1", "cart": "c9"})
        self.assertEqual(wrong_cart.exception.code, "cart_not_possible")
        self.dispatch("report-slip-lookup", {"bag": "bag-proto", "slip": "s1", "cart": "c1"})
        with self.assertRaises(ServiceError) as clash:
            self.dispatch("report-slip-lookup",
                          {"bag": "bag-proto", "slip": "s1", "cart": "c2"})
        self.assertEqual(clash.exception.code, "lookup_clash")
        with self.assertRaises(ServiceError) as extra:
            self.dispatch("report-slip-lookup",
                          {"bag": "bag-proto", "slip": "s2", "cart": "c2"})
        self.assertEqual(extra.exception.code, "no_lookup_expected")

    def test_manifest_conflicts(self):
        self.open_bag("bag-mani", [("c1", 100), ("c2", 900)],
                      [("s1", "qualified", ["c1", "c2"], 30),
                       ("s2", "rejected", ["c1", "c2"], 30)], 100, 10)
        self.dispatch("report-slip-lookup", {"bag": "bag-mani", "slip": "s1", "cart": "c1"})
        with self.assertRaises(ServiceError) as contradicts:
            self.dispatch("record-mud-manifest",
                          {"bag": "bag-mani", "assignment": {"s1": "c2", "s2": "c1"}})
        self.assertEqual(contradicts.exception.code, "manifest_contradicts_lookup")
        self.dispatch("settle-mud-bag", {"bag": "bag-mani"})
        manifest = self.dispatch("record-mud-manifest",
                                 {"bag": "bag-mani", "assignment": {"s1": "c1", "s2": "c2"}})
        self.assertEqual(manifest["due"], 100)
        self.assertEqual(manifest["difference"], 0)
        replay = self.dispatch("record-mud-manifest",
                               {"bag": "bag-mani", "assignment": {"s1": "c1", "s2": "c2"}})
        self.assertFalse(replay["recorded"])
        with self.assertRaises(ServiceError) as changed:
            self.dispatch("record-mud-manifest",
                          {"bag": "bag-mani", "assignment": {"s1": "c2", "s2": "c1"}})
        self.assertEqual(changed.exception.code, "manifest_clash")

    def test_underpayment_is_listed_as_negative_difference(self):
        self.open_bag("bag-under", [("c1", 100), ("c2", 100), ("c3", 800)],
                      [("s1", "qualified", ["c1", "c2", "c3"], 30),
                       ("s2", "rejected", ["c1", "c2", "c3"], 30),
                       ("s3", "rejected", ["c1", "c2", "c3"], 30)], 10000, 0)
        settled = self.dispatch("settle-mud-bag", {"bag": "bag-under"})
        self.assertEqual(settled["paid"], 333)
        manifest = self.dispatch("record-mud-manifest",
                                 {"bag": "bag-under",
                                  "assignment": {"s1": "c3", "s2": "c1", "s3": "c2"}})
        self.assertEqual(manifest["due"], 800)
        self.assertEqual(manifest["difference"], -467)
        view = self.dispatch("read-mud-settlement", {"bag": "bag-under"})
        self.assertEqual(view["manifest"]["difference"], -467)
        self.assertEqual(view["settlement"]["paid"], 333)


class SettlementConcurrency(SettlementTestCase):
    def open_six_cart_bag(self):
        carts = [(f"cart-{i}", weight) for i, weight
                 in enumerate((100, 200, 300, 400, 500, 600))]
        all_carts = [cart for cart, _ in carts]
        slips = [("slip-1", "qualified", all_carts, 1),
                 ("slip-2", "qualified", all_carts, 1),
                 *[("slip-%d" % i, "rejected", all_carts, 50) for i in range(3, 7)]]
        result = self.open_bag("bag-six", carts, slips,
                               max_overpay=0, avg_lookup_budget=10)
        self.assertEqual(result["next_move"], {"move": "lookup", "slip": "slip-1", "fee": 1})
        self.assertEqual(result["worst_overpay"], 0)

    def assert_view_consistent(self, view):
        progress = view["progress"]
        self.assertEqual(progress["lookup_fees"],
                         sum(lookup["fee"] for lookup in progress["lookups"]))
        settlement = view["settlement"]
        manifest = view["manifest"]
        if settlement is None:
            self.assertEqual(view["status"], "open")
        else:
            self.assertEqual(view["status"], "settled")
            self.assertIsNone(progress["next_move"])
            self.assertEqual(settlement["lookup_fees"], progress["lookup_fees"])
        if manifest is not None:
            self.assertEqual(len(manifest["cart_verdicts"]), 6)
            self.assertEqual(set(manifest["assignment"].values()),
                             {f"cart-{i}" for i in range(6)})
            if settlement is not None:
                self.assertEqual(manifest["difference"],
                                 settlement["paid"] - manifest["due"])

    def test_concurrent_payment_manifest_and_rereads(self):
        self.open_six_cart_bag()
        self.dispatch("report-slip-lookup",
                      {"bag": "bag-six", "slip": "slip-1", "cart": "cart-2"})
        self.dispatch("report-slip-lookup",
                      {"bag": "bag-six", "slip": "slip-2", "cart": "cart-4"})
        assignment = {"slip-1": "cart-2", "slip-2": "cart-4", "slip-3": "cart-0",
                      "slip-4": "cart-1", "slip-5": "cart-3", "slip-6": "cart-5"}
        errors = []
        reads = []

        def settle():
            try:
                self.dispatch("settle-mud-bag", {"bag": "bag-six"})
            except Exception as exc:  # noqa: BLE001 - collected for assertion
                errors.append(exc)

        def manifest():
            try:
                self.dispatch("record-mud-manifest",
                              {"bag": "bag-six", "assignment": assignment})
            except Exception as exc:  # noqa: BLE001 - collected for assertion
                errors.append(exc)

        def accountant(tag):
            for round_ in range(20):
                started = time.perf_counter()
                try:
                    view = self.dispatch("read-mud-settlement", {"bag": "bag-six"})
                except Exception as exc:  # noqa: BLE001 - collected for assertion
                    errors.append(exc)
                    return
                reads.append((tag, round_, time.perf_counter() - started, view))

        threads = [Thread(target=settle), Thread(target=manifest),
                   Thread(target=accountant, args=("north",)),
                   Thread(target=accountant, args=("south",))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(reads), 40)
        # 两名会计各回读二十次：至多两趟等得久些，其余每趟不超过100毫秒。
        slow = [entry for entry in reads if entry[2] > 0.1]
        self.assertLessEqual(len(slow), 2, f"slow reads: {slow}")
        for _, _, _, view in reads:
            self.assert_view_consistent(view)
        for tag in ("north", "south"):
            statuses = [entry[3]["status"] for entry in reads if entry[0] == tag]
            if "settled" in statuses:  # 状态单向推进：见到 settled 后不会回到 open
                first = statuses.index("settled")
                self.assertTrue(all(status == "settled" for status in statuses[first:]))
        final = self.dispatch("read-mud-settlement", {"bag": "bag-six"})
        self.assertEqual(final["status"], "settled")
        self.assertEqual(final["settlement"]["paid"], 800)
        self.assertEqual(final["settlement"]["lookup_fees"], 2)
        self.assertEqual(final["manifest"]["due"], 800)
        self.assertEqual(final["manifest"]["difference"], 0)
        # 光查袋号不花钱，也不改变买断价：四十趟回读后账目不变。
        again = self.dispatch("read-mud-settlement", {"bag": "bag-six"})
        self.assertEqual(again, final)

    def test_parallel_identical_reports_apply_once(self):
        self.open_six_cart_bag()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(
                lambda _: self.app.dispatch(
                    "report-slip-lookup",
                    {"bag": "bag-six", "slip": "slip-1", "cart": "cart-2"}, "req-lookup-1"),
                range(8)))
        self.assertEqual(sum(not replayed for _, replayed in results), 1)
        view = self.dispatch("read-mud-settlement", {"bag": "bag-six"})
        self.assertEqual(view["progress"]["lookup_fees"], 1)
        self.assertEqual(len(view["progress"]["lookups"]), 1)


class SettlementScenario(SettlementTestCase):
    def test_documented_settlement_scenario(self):
        results = play(self.app, load_steps(FIXTURE_DIRECTORY / "settlement-demo.json"))
        self.assertGreaterEqual(results["passed"], 10)
